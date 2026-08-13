"""
The recording format.

An agent run is a sequence of non-deterministic effects — model calls and tool calls —
interleaved with deterministic glue code. A cassette stores the effects. Replaying means
running the same glue against the recorded effects instead of the real world.

The design constraint that shapes everything: replay must be able to tell
"the agent did the same thing" from "the agent did something different". That means each
effect is keyed by a *request signature* rather than by its position in the sequence.
Position-keyed replay silently returns step 4's answer to a step-4 request that is asking
something completely different, which is precisely the bug you were trying to find.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class UnstableSignatureError(TypeError):
    """A request payload cannot be hashed reproducibly.

    Raised rather than papered over, because the alternative is a signature that changes
    on every run and reports divergence for every single step — which reads as "the agent
    changed" when the truth is "the payload has no stable representation".
    """


# CPython's default repr, e.g. "<myapp.Client object at 0x104f3e2a0>". The address makes
# it different on every run, so anything matching this cannot be part of a stable hash.
_DEFAULT_REPR = re.compile(r"^<[\w.]+ object at 0x[0-9a-fA-F]+>$")


def _structural(obj: Any) -> Any:
    """Best-effort value-based representation of a non-JSON object.

    Returns the sentinel `NotImplemented` when there is nothing structural to work with.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {"__type__": type(obj).__name__, **asdict(obj)}
    # Pydantic and anything else offering a dict view of its own fields.
    for method in ("model_dump", "dict", "to_dict"):
        fn = getattr(obj, method, None)
        if callable(fn):
            try:
                dumped = fn()
            except Exception:  # noqa: BLE001 — a broken __dict__ view is not our problem
                continue
            if isinstance(dumped, dict):
                return {"__type__": type(obj).__name__, **dumped}
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", "replace")
    if hasattr(obj, "__dict__") and vars(obj):
        return {"__type__": type(obj).__name__, **vars(obj)}
    return NotImplemented


def _signature_default(obj: Any) -> Any:
    structural = _structural(obj)
    if structural is not NotImplemented:
        return structural
    text = str(obj)
    if _DEFAULT_REPR.match(text):
        raise UnstableSignatureError(
            f"{type(obj).__name__} has no stable representation — its repr embeds a memory "
            f"address, so its signature would differ on every run and every replay would "
            f"report a false divergence. Pass a JSON-friendly payload (a dict, a dataclass, "
            f"or anything with model_dump/to_dict), or give the type a value-based __str__."
        )
    return text


def _storage_default(obj: Any) -> Any:
    """Lenient counterpart for persistence: a cassette should still write."""
    structural = _structural(obj)
    return str(obj) if structural is NotImplemented else structural


def signature(kind: str, name: str, payload: Any) -> str:
    """Stable hash of a request.

    `sort_keys` matters more than it looks: dict ordering varies between runs in ways
    that have nothing to do with agent behaviour, and without canonicalisation every
    replay would report spurious divergence.

    Objects that JSON cannot encode are converted *structurally* — by their field values —
    rather than through `str()`. Falling back to `str()` silently hashes the default repr,
    which carries a memory address, so two equal-valued objects hash differently and every
    replay diverges. Anything with no stable representation raises rather than producing a
    hash that cannot be reproduced.

    :raises UnstableSignatureError: the payload cannot be hashed reproducibly
    """
    body = json.dumps(payload, sort_keys=True, default=_signature_default, separators=(",", ":"))
    digest = hashlib.sha256(f"{kind}|{name}|{body}".encode()).hexdigest()
    return digest[:16]


@dataclass
class Event:
    """One recorded effect."""

    index: int
    kind: str                      # "llm" | "tool"
    name: str                      # model id, or tool name
    signature: str
    request: Any
    response: Any
    duration_ms: float = 0.0
    error: str | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str = ""

    # The exception's identity, kept apart from its rendered message so replay can raise
    # the *same type* the recording raised. An agent that catches RateLimitError and falls
    # back has to take that branch under replay too, or replay is not a reproduction.
    # Optional so cassettes written before these fields still load.
    error_type: str | None = None
    error_module: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def summary(self) -> str:
        """One line for the timeline. Truncated hard — a 40 KB tool result is not a label."""
        text = self.request if isinstance(self.request, str) else json.dumps(self.request, default=str)
        text = " ".join(str(text).split())
        return text[:110] + ("…" if len(text) > 110 else "")


@dataclass
class Cassette:
    """An ordered recording of one agent run."""

    run_id: str
    label: str = "run"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    events: list[Event] = field(default_factory=list)
    final_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def append(self, event: Event) -> None:
        self.events.append(event)

    def find(self, sig: str, *, after: int = -1) -> Event | None:
        """First event with this signature occurring after `after`.

        Ordering is respected so an agent that legitimately makes the same call twice
        (a retry, a poll) replays both occurrences in sequence rather than pinning to
        the first forever.
        """
        return next((e for e in self.events if e.signature == sig and e.index > after), None)

    @property
    def total_tokens(self) -> int:
        return sum(e.tokens for e in self.events)

    @property
    def total_cost(self) -> float:
        return round(sum(e.cost_usd for e in self.events), 6)

    @property
    def total_duration_ms(self) -> float:
        return round(sum(e.duration_ms for e in self.events), 2)

    @property
    def error_count(self) -> int:
        return sum(1 for e in self.events if not e.ok)

    def counts_by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, default=_storage_default), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Cassette":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # Unknown keys are dropped rather than raising, so a cassette written by a newer
        # version still loads here; missing ones fall back to the field defaults, so one
        # written by an older version does too.
        fields = {f for f in Event.__dataclass_fields__}
        raw["events"] = [Event(**{k: v for k, v in e.items() if k in fields}) for e in raw["events"]]
        return cls(**raw)
