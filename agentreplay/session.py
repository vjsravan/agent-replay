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
                     match.duration_ms, match.error, match.tokens, match.cost_usd)
        if match.error and self.strict:
            raise RuntimeError(f"replayed error at step {step}: {match.error}")
        return match.response

    def _record_one(self, step: int, kind: str, name: str, sig: str,
                    request: Any, fn: Callable[[], Any], tokens: int, cost_usd: float) -> Any:
        started = time.perf_counter()
        try:
            response = fn()
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - started) * 1000
            # Failures are recorded too — an agent run that died at step 7 is exactly
            # the run you most want to replay.
            self._append(step, kind, name, sig, request, None, elapsed,
                         f"{type(exc).__name__}: {exc}", tokens, cost_usd)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self._append(step, kind, name, sig, request, response, elapsed, None, tokens, cost_usd)
        return response

    def _append(self, step: int, kind: str, name: str, sig: str, request: Any,
                response: Any, duration_ms: float, error: str | None,
                tokens: int, cost_usd: float) -> None:
        self._out.append(Event(
            index=step, kind=kind, name=name, signature=sig,
            request=request, response=response,
            duration_ms=round(duration_ms, 3), error=error,
            tokens=tokens, cost_usd=cost_usd,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        ))

    # ── results ───────────────────────────────────────────────────────────────

    def finish(self, final_output: str | None = None) -> Cassette:
        self._out.final_output = final_output
        self._out.metadata.update({
            "mode": self.mode.value,
            "fork_at": self.fork_at,
            "overrides": sorted(self.overrides),
            "divergences": len(self.divergences),
        })
        return self._out

    @property
    def diverged(self) -> bool:
        return bool(self.divergences)


class _Miss:
    """Sentinel distinguishing 'no recorded response' from a recorded `None`."""
    def __repr__(self) -> str:
        return "<replay-miss>"


_MISS = _Miss()


def record(label: str = "run") -> Session:
    return Session(mode=Mode.RECORD, label=label)


def replay(cassette: Cassette, *, strict: bool = True, label: str = "replay") -> Session:
    return Session(mode=Mode.REPLAY, cassette=cassette, strict=strict, label=label)


def fork(cassette: Cassette, *, at: int, override: Any = None, label: str | None = None) -> Session:
    """Replay up to `at`, optionally substitute that step's response, then run live."""
    overrides = {at: override} if override is not None else {}
    return Session(
        mode=Mode.FORK,
        cassette=cassette,
        fork_at=at if override is None else at + 1,
        overrides=overrides,
        label=label or f"fork@{at}",
        strict=False,
    )
