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
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def signature(kind: str, name: str, payload: Any) -> str:
    """Stable hash of a request.

    `sort_keys` matters more than it looks: dict ordering varies between runs in ways
    that have nothing to do with agent behaviour, and without canonicalisation every
    replay would report spurious divergence.
    """
    body = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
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
        p.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Cassette":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw["events"] = [Event(**e) for e in raw["events"]]
        return cls(**raw)
