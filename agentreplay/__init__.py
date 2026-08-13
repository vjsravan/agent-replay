"""
agentreplay — deterministic record, replay, and fork for LLM agent runs.

    from agentreplay import record, replay, fork, timeline

    s = record("triage")
    plan = s.llm("claude-sonnet-5", prompt, lambda: call_model(prompt))
    data = s.tool("get_shipment", {"awb": awb}, lambda: api.lookup(awb))
    tape = s.finish(final_output=answer)
    tape.save("runs/triage.json")

    # Replay offline, deterministically, with no network.
    r = replay(tape); ...; r.finish()

    # Ask a counterfactual: what if the tool had found the record at step 1?
    f = fork(tape, at=1, override={"status": "CLEARED"}); ...
"""

from .cassette import Cassette, Event, UnstableSignatureError, signature
from .compare import RunComparison, StepDiff, compare
from .session import (
    NO_OVERRIDE,
    Divergence,
    DivergenceError,
    Mode,
    ReplayedError,
    Session,
    fork,
    record,
    replay,
)
from . import timeline

__version__ = "1.1.0"

__all__ = [
    "Cassette", "Event", "UnstableSignatureError", "signature",
    "RunComparison", "StepDiff", "compare",
    "NO_OVERRIDE", "Divergence", "DivergenceError", "Mode", "ReplayedError",
    "Session", "fork", "record", "replay",
    "timeline",
]
