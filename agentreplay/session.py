"""
Record, replay, and fork.

Three modes over one interface, so agent code is written once and never learns which
mode it is in:

  RECORD  — call the real world, store every effect.
  REPLAY  — serve effects from the cassette; never touch the network.
  FORK    — replay deterministically up to a chosen step, then go live from there.

FORK is the point of the whole library. "What if the search tool had returned something
useful at step 4?" is normally unanswerable, because re-running the agent re-rolls every
prior decision and you never reach the same state twice. Forking replays the prefix
exactly, applies one override, and lets the rest run for real — so the only thing that
changed is the thing you changed.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable
from uuid import uuid4

from .cassette import Cassette, Event, signature


class Mode(str, Enum):
    RECORD = "record"
    REPLAY = "replay"
    FORK = "fork"


class DivergenceError(Exception):
    """Replay hit a request that is not in the cassette.

    This is a finding, not a crash: it means the agent's behaviour changed, and the
    exception carries the exact step where the two runs stopped agreeing.
    """

    def __init__(self, step: int, kind: str, name: str, sig: str, detail: str = "") -> None:
        super().__init__(
            f"divergence at step {step}: {kind}:{name} (sig {sig}) not found in cassette. {detail}".strip()
        )
        self.step = step
        self.kind = kind
        self.name = name
        self.signature = sig


class ReplayedError(RuntimeError):
    """Fallback for a recorded failure whose original type cannot be reconstructed.

    Subclasses RuntimeError so the pre-existing behaviour still catches, and carries the
    original type name so the message does not lose information.
    """

    def __init__(self, step: int, error_type: str, message: str) -> None:
        super().__init__(f"replayed error at step {step}: {error_type}: {message}")
        self.step = step
        self.error_type = error_type


def _reconstruct_error(event: Event, step: int) -> BaseException:
    """Rebuild the exception a recording raised, so replay re-raises the same type.

    Resolution is restricted to `builtins` and to modules that are *already imported*.
    A cassette is data, and data must never cause an import: a tape naming an arbitrary
    module path would otherwise run that module's top-level code on load. In practice the
    restriction costs nothing — the code that raised the exception is the code being
    replayed, so its module is already in sys.modules.
    """
    detail = event.error or ""
    type_name = event.error_type
    message = detail
    if type_name is None:
        # Cassette written before the type was recorded separately: recover what we can
        # from the "TypeName: message" string, but do not guess at a class.
        type_name, _, parsed = detail.partition(": ")
        message = parsed or detail
        return ReplayedError(step, type_name or "Error", message)

    if event.error and event.error.startswith(f"{type_name}: "):
        message = event.error[len(type_name) + 2:]

    module = sys.modules.get(event.error_module or "builtins")
    cls = getattr(module, type_name, None) if module is not None else None
    if isinstance(cls, type) and issubclass(cls, BaseException):
        try:
            return cls(message)
        except Exception:  # noqa: BLE001 — exceptions needing richer constructors
            pass
    return ReplayedError(step, type_name, message)


@dataclass
class Divergence:
    """A recorded divergence, when the session is configured not to raise."""

    step: int
    kind: str
    name: str
    signature: str
    request_summary: str


@dataclass
class Session:
    """Wraps an agent's effectful calls.

    Usage is deliberately boring — one decorator-free method per effect type, so
    integrating means replacing `client.messages.create(...)` with
    `session.llm("claude-sonnet-5", prompt, fn)` and nothing else changes.
    """

    mode: Mode = Mode.RECORD
    cassette: Cassette | None = None
    label: str = "run"
    fork_at: int | None = None
    overrides: dict[int, Any] = field(default_factory=dict)
    strict: bool = True

    _cursor: int = field(default=-1, init=False)
    _step: int = field(default=0, init=False)
    _out: Cassette = field(init=False)
    divergences: list[Divergence] = field(default_factory=list, init=False)

    # Steps that were meant to be served from the cassette but ended up calling the real
    # world because the tape had no matching entry. Only reachable with strict=False, and
    # worth surfacing: a "replay" that quietly made live calls is not a replay, and a fork
    # whose prefix went live is not a controlled experiment.
    live_fallbacks: list[int] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = Mode(self.mode)
        if self.mode in (Mode.REPLAY, Mode.FORK) and self.cassette is None:
            raise ValueError(f"{self.mode.value} mode requires a cassette")
        self._out = Cassette(run_id=uuid4().hex[:12], label=self.label)

    # ── public effect wrappers ────────────────────────────────────────────────

    def llm(self, model: str, prompt: Any, fn: Callable[[], Any], *,
            tokens: int = 0, cost_usd: float = 0.0) -> Any:
        return self._effect("llm", model, prompt, fn, tokens=tokens, cost_usd=cost_usd)

    def tool(self, name: str, args: Any, fn: Callable[[], Any]) -> Any:
        return self._effect("tool", name, args, fn)

    # ── core ──────────────────────────────────────────────────────────────────

    def _effect(self, kind: str, name: str, request: Any, fn: Callable[[], Any],
                *, tokens: int = 0, cost_usd: float = 0.0) -> Any:
        step = self._step
        self._step += 1
        sig = signature(kind, name, request)

        if self._should_replay(step):
            replayed = self._replay_one(step, kind, name, sig, request)
            if replayed is not _MISS:
                return replayed
            # Falling through means a non-strict session is about to hit the network for a
            # step it was supposed to serve from tape. Legal, but never silent.
            self.live_fallbacks.append(step)

        return self._record_one(step, kind, name, sig, request, fn, tokens, cost_usd)

    def _should_replay(self, step: int) -> bool:
        if self.mode is Mode.REPLAY:
            return True
        if self.mode is Mode.FORK:
            # Replay the prefix; everything at or after the fork point runs live.
            return self.fork_at is not None and step < self.fork_at
        return False

    def _replay_one(self, step: int, kind: str, name: str, sig: str, request: Any) -> Any:
        # An override substitutes a response without touching the real world, which is
        # what makes counterfactuals ("what if the tool had found it?") cheap.
        if step in self.overrides:
            response = self.overrides[step]
            self._append(step, kind, name, sig, request, response, 0.0, None, 0, 0.0)
            return response

        match = self.cassette.find(sig, after=self._cursor)
        if match is None:
            summary = str(request)[:120]
            self.divergences.append(Divergence(step, kind, name, sig, summary))
            if self.strict:
                raise DivergenceError(step, kind, name, sig,
                                      "The agent asked something it did not ask when recorded.")
            return _MISS

        self._cursor = match.index
        self._append(step, kind, name, sig, request, match.response,
                     match.duration_ms, match.error, match.tokens, match.cost_usd,
                     error_type=match.error_type, error_module=match.error_module)
        if match.error:
            # Always re-raised, regardless of `strict`. `strict` governs what happens when
            # the agent asks something the tape does not contain; a recorded failure is not
            # that — it is the tape faithfully reporting what happened. Swallowing it and
            # handing back `None` made a forked run take a path the original never took.
            raise _reconstruct_error(match, step)
        return match.response

    def _record_one(self, step: int, kind: str, name: str, sig: str,
                    request: Any, fn: Callable[[], Any], tokens: int, cost_usd: float) -> Any:
        started = time.perf_counter()
        try:
            response = fn()
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000
            # Failures are recorded too — an agent run that died at step 7 is exactly
            # the run you most want to replay. The type is stored alongside the rendered
            # message so replay can raise the same class, not a stand-in.
            self._append(step, kind, name, sig, request, None, elapsed,
                         f"{type(exc).__name__}: {exc}", tokens, cost_usd,
                         error_type=type(exc).__name__,
                         error_module=type(exc).__module__)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self._append(step, kind, name, sig, request, response, elapsed, None, tokens, cost_usd)
        return response

    def _append(self, step: int, kind: str, name: str, sig: str, request: Any,
                response: Any, duration_ms: float, error: str | None,
                tokens: int, cost_usd: float, *,
                error_type: str | None = None, error_module: str | None = None) -> None:
        self._out.append(Event(
            index=step, kind=kind, name=name, signature=sig,
            request=request, response=response,
            duration_ms=round(duration_ms, 3), error=error,
            tokens=tokens, cost_usd=cost_usd,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            error_type=error_type, error_module=error_module,
        ))

    # ── results ───────────────────────────────────────────────────────────────

    def finish(self, final_output: str | None = None) -> Cassette:
        self._out.final_output = final_output
        self._out.metadata.update({
            "mode": self.mode.value,
            "fork_at": self.fork_at,
            "overrides": sorted(self.overrides),
            "divergences": len(self.divergences),
            "live_fallbacks": list(self.live_fallbacks),
        })
        return self._out

    @property
    def diverged(self) -> bool:
        return bool(self.divergences)

    @property
    def went_live_during_replay(self) -> bool:
        """True when a step meant to come off the tape hit the real world instead.

        Worth checking after any non-strict run: a fork is only a controlled experiment
        while its prefix is byte-identical, and this is how you find out that it wasn't.
        """
        return bool(self.live_fallbacks)


class _Miss:
    """Sentinel distinguishing 'no recorded response' from a recorded `None`."""
    def __repr__(self) -> str:
        return "<replay-miss>"


_MISS = _Miss()


class _NoOverride:
    """Sentinel distinguishing 'do not substitute' from 'substitute with None'.

    `override=None` used to mean the former, which made "what if the tool had returned
    null?" — an ordinary counterfactual — impossible to express.
    """
    def __repr__(self) -> str:
        return "<no-override>"


NO_OVERRIDE = _NoOverride()


def record(label: str = "run") -> Session:
    return Session(mode=Mode.RECORD, label=label)


def replay(cassette: Cassette, *, strict: bool = True, label: str = "replay") -> Session:
    return Session(mode=Mode.REPLAY, cassette=cassette, strict=strict, label=label)


def fork(cassette: Cassette, *, at: int, override: Any = NO_OVERRIDE,
         label: str | None = None, strict: bool = True) -> Session:
    """Replay up to `at`, optionally substitute that step's response, then run live.

    Pass `override=None` to substitute a null response; omit it entirely to fork without
    substituting anything.

    Strict by default. A fork is only worth running while its prefix is byte-identical to
    the recording — that is the entire claim it makes, that the one substituted response
    is the only thing that changed. If the prefix cannot be replayed, the experiment is
    invalid, and the previous default quietly issued live calls and returned a
    confident-looking result anyway. Pass `strict=False` to collect the divergences and
    continue, and check `went_live_during_replay` afterwards.
    """
    substituting = override is not NO_OVERRIDE
    return Session(
        mode=Mode.FORK,
        cassette=cassette,
        fork_at=at + 1 if substituting else at,
        overrides={at: override} if substituting else {},
        label=label or f"fork@{at}",
        strict=strict,
    )
