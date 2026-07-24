"""
Tests for agentreplay.

The guarantees a replay tool has to keep, in priority order:

  1. Replay never touches the real world. Every "live" callable in these tests raises,
     so any leak fails loudly rather than quietly costing money or mutating state.
  2. Replay is deterministic — same tape, same answer, every time.
  3. Divergence is detected and located, not silently papered over with a wrong response.

A replay tool that fails any of these is worse than no tool, because it produces
confident, wrong conclusions about why something broke.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import mkdtemp

from agentreplay import (
    Cassette,
    DivergenceError,
    Mode,
    Session,
    compare,
    fork,
    record,
    replay,
    signature,
    timeline,
)


def boom(*_args, **_kwargs):
    """A live call that must never happen during replay."""
    raise AssertionError("live call escaped during replay")


class TestSignature(unittest.TestCase):
    def test_stable_across_calls(self):
        self.assertEqual(signature("llm", "m", {"a": 1}), signature("llm", "m", {"a": 1}))

    def test_insensitive_to_dict_ordering(self):
        """Key order varies run to run for reasons unrelated to agent behaviour."""
        self.assertEqual(signature("tool", "t", {"a": 1, "b": 2}),
                         signature("tool", "t", {"b": 2, "a": 1}))

    def test_distinguishes_payloads(self):
        self.assertNotEqual(signature("llm", "m", "one"), signature("llm", "m", "two"))

    def test_distinguishes_names_and_kinds(self):
        self.assertNotEqual(signature("llm", "a", "x"), signature("llm", "b", "x"))
        self.assertNotEqual(signature("llm", "a", "x"), signature("tool", "a", "x"))


class TestRecord(unittest.TestCase):
    def test_records_calls_in_order(self):
        s = record()
        s.llm("m", "p1", lambda: "r1")
        s.tool("t", {"k": 1}, lambda: "r2")
        tape = s.finish("done")
        self.assertEqual([e.kind for e in tape.events], ["llm", "tool"])
        self.assertEqual([e.index for e in tape.events], [0, 1])
        self.assertEqual(tape.final_output, "done")

    def test_returns_the_live_value(self):
        self.assertEqual(record().llm("m", "p", lambda: "live-value"), "live-value")

    def test_records_failures_and_reraises(self):
        """The run that died at step 2 is the one you most want to replay."""
        s = record()
        s.llm("m", "ok", lambda: "fine")
        with self.assertRaises(RuntimeError):
            s.tool("t", {}, lambda: (_ for _ in ()).throw(RuntimeError("upstream 500")))
        tape = s.finish()
        self.assertEqual(len(tape.events), 2)
        self.assertFalse(tape.events[1].ok)
        self.assertIn("upstream 500", tape.events[1].error)

    def test_accumulates_cost_and_tokens(self):
        s = record()
        s.llm("m", "a", lambda: "x", tokens=100, cost_usd=0.01)
        s.llm("m", "b", lambda: "y", tokens=50, cost_usd=0.005)
        tape = s.finish()
        self.assertEqual(tape.total_tokens, 150)
        self.assertAlmostEqual(tape.total_cost, 0.015)

    def test_counts_by_kind(self):
        s = record()
        s.llm("m", "a", lambda: "x")
        s.tool("t", {}, lambda: "y")
        s.tool("t", {"z": 1}, lambda: "y")
        self.assertEqual(s.finish().counts_by_kind(), {"llm": 1, "tool": 2})


class TestReplay(unittest.TestCase):
    def _tape(self) -> Cassette:
        s = record("original")
        s.llm("m", "step one", lambda: "a")
        s.tool("t", {"q": 1}, lambda: {"found": True})
        s.llm("m", "step two", lambda: "b")
        return s.finish("final")

    def test_replay_makes_no_live_calls(self):
        r = replay(self._tape())
        r.llm("m", "step one", boom)
        r.tool("t", {"q": 1}, boom)
        r.llm("m", "step two", boom)
        self.assertFalse(r.diverged)

    def test_replay_returns_recorded_values(self):
        r = replay(self._tape())
        self.assertEqual(r.llm("m", "step one", boom), "a")
        self.assertEqual(r.tool("t", {"q": 1}, boom), {"found": True})

    def test_replay_is_deterministic(self):
        tape = self._tape()
        outs = []
        for _ in range(3):
            r = replay(tape)
            outs.append((r.llm("m", "step one", boom), r.tool("t", {"q": 1}, boom)))
        self.assertEqual(len(set(map(str, outs))), 1)

    def test_divergence_raises_with_the_step_number(self):
        r = replay(self._tape())
        r.llm("m", "step one", boom)
        with self.assertRaises(DivergenceError) as ctx:
            r.tool("t", {"q": 999}, boom)          # different arguments
        self.assertEqual(ctx.exception.step, 1)

    def test_non_strict_replay_records_divergence_and_falls_through(self):
        r = replay(self._tape(), strict=False)
        r.llm("m", "step one", boom)
        result = r.tool("t", {"q": 999}, lambda: "live-fallback")
        self.assertEqual(result, "live-fallback")
        self.assertTrue(r.diverged)
        self.assertEqual(r.divergences[0].step, 1)

    def test_repeated_identical_calls_replay_in_sequence(self):
        """A polling agent makes the same call twice and must get both answers."""
        s = record()
        s.tool("poll", {"id": 1}, lambda: "pending")
        s.tool("poll", {"id": 1}, lambda: "complete")
        tape = s.finish()

        r = replay(tape)
        self.assertEqual(r.tool("poll", {"id": 1}, boom), "pending")
        self.assertEqual(r.tool("poll", {"id": 1}, boom), "complete")

    def test_replay_requires_a_cassette(self):
        with self.assertRaises(ValueError):
            Session(mode=Mode.REPLAY)

    def test_recorded_error_is_reraised_in_strict_replay(self):
        s = record()
        try:
            s.tool("t", {}, lambda: (_ for _ in ()).throw(RuntimeError("down")))
        except RuntimeError:
            pass
        tape = s.finish()
        with self.assertRaises(RuntimeError):
            replay(tape).tool("t", {}, boom)


class TestFork(unittest.TestCase):
    def _tape(self) -> Cassette:
        s = record("original")
        s.llm("m", "plan", lambda: "search")
        s.tool("search", {"q": "x"}, lambda: [])        # the failure being investigated
        s.llm("m", "no results", lambda: "ESCALATE")
        return s.finish("ESCALATE")

    def test_prefix_replays_without_live_calls(self):
        f = fork(self._tape(), at=1, override=["a useful document"])
        self.assertEqual(f.llm("m", "plan", boom), "search")

    def test_override_is_returned_at_the_fork_point(self):
        f = fork(self._tape(), at=1, override=["a useful document"])
        f.llm("m", "plan", boom)
        self.assertEqual(f.tool("search", {"q": "x"}, boom), ["a useful document"])

    def test_steps_after_the_fork_run_live(self):
        """The counterfactual: same prefix, one substitution, real behaviour after."""
        f = fork(self._tape(), at=1, override=["a useful document"])
        f.llm("m", "plan", boom)
        f.tool("search", {"q": "x"}, boom)
        answer = f.llm("m", "with results", lambda: "ANSWERED")
        self.assertEqual(answer, "ANSWERED")

    def test_fork_without_override_replays_prefix_then_goes_live(self):
        f = fork(self._tape(), at=2)
        f.llm("m", "plan", boom)
        f.tool("search", {"q": "x"}, boom)
        self.assertEqual(f.llm("m", "no results", lambda: "LIVE"), "LIVE")

    def test_fork_metadata_is_recorded(self):
        f = fork(self._tape(), at=1, override=["doc"])
        f.llm("m", "plan", boom)
        f.tool("search", {"q": "x"}, boom)
        meta = f.finish().metadata
        self.assertEqual(meta["mode"], "fork")
        self.assertEqual(meta["overrides"], [1])


class TestCompare(unittest.TestCase):
    def _tape(self, label="t"):
        s = record(label)
        s.llm("m", "one", lambda: "a")
        s.tool("t", {"k": 1}, lambda: "b")
        return s.finish()

    def test_identical_runs(self):
        c = compare(self._tape(), self._tape())
        self.assertTrue(c.identical)
        self.assertIsNone(c.first_divergence)
        self.assertIn("identical", c.summary())

    def test_locates_first_divergence(self):
        a = self._tape()
        s = record()
        s.llm("m", "one", lambda: "a")
        s.tool("t", {"k": 999}, lambda: "different")
        c = compare(a, s.finish())
        self.assertEqual(c.first_divergence, 1)
        self.assertFalse(c.identical)

    def test_handles_different_lengths(self):
        a = self._tape()
        s = record()
        s.llm("m", "one", lambda: "a")
        c = compare(a, s.finish())
        self.assertEqual(c.a_steps, 2)
        self.assertEqual(c.b_steps, 1)
        self.assertEqual(c.steps[-1].status, "only_a")


class TestPersistence(unittest.TestCase):
    def test_cassette_round_trips(self):
        s = record("persist")
        s.llm("m", {"nested": ["payload", 1]}, lambda: {"ok": True}, tokens=10, cost_usd=0.001)
        tape = s.finish("out")

        path = Path(mkdtemp()) / "runs" / "tape.json"
        tape.save(path)
        loaded = Cassette.load(path)

        self.assertEqual(loaded.run_id, tape.run_id)
        self.assertEqual(loaded.final_output, "out")
        self.assertEqual(loaded.events[0].signature, tape.events[0].signature)

    def test_loaded_cassette_replays(self):
        s = record()
        s.tool("t", {"a": 1}, lambda: "recorded")
        path = Path(mkdtemp()) / "tape.json"
        s.finish().save(path)

        self.assertEqual(replay(Cassette.load(path)).tool("t", {"a": 1}, boom), "recorded")


class TestTimeline(unittest.TestCase):
    def setUp(self):
        s = record("render me")
        s.llm("m", "prompt text", lambda: "response text", tokens=20, cost_usd=0.002)
        try:
            s.tool("broken", {}, lambda: (_ for _ in ()).throw(RuntimeError("nope")))
        except RuntimeError:
            pass
        self.tape = s.finish("final answer")

    def test_html_is_self_contained(self):
        html = timeline.render(self.tape)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("https://", html.split("<style>")[0])

    def test_html_escapes_content(self):
        s = record()
        s.llm("m", "<script>alert(1)</script>", lambda: "x")
        html = timeline.render(s.finish())
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_marks_the_divergence_step(self):
        html = timeline.render(self.tape, divergence_step=1)
        self.assertIn("diverged", html)

    def test_shows_errors_and_final_output(self):
        html = timeline.render(self.tape)
        self.assertIn("nope", html)
        self.assertIn("final answer", html)

    def test_write_creates_parent_directories(self):
        target = Path(mkdtemp()) / "a" / "b" / "run.html"
        self.assertTrue(timeline.write(self.tape, target).exists())


class TestEndToEnd(unittest.TestCase):
    def test_record_replay_fork_cycle(self):
        """The full loop the library exists for, in one test."""
        calls = {"live": 0}

        def agent(session, search_result_marker="none"):
            session.llm("m", "plan", lambda: (calls.__setitem__("live", calls["live"] + 1), "search")[1])
            docs = session.tool("search", {"q": "reason code"},
                                lambda: (calls.__setitem__("live", calls["live"] + 1), [])[1])
            verdict = "ANSWERED" if docs else "ESCALATED"
            session.llm("m", f"docs={bool(docs)}",
                        lambda: (calls.__setitem__("live", calls["live"] + 1), verdict)[1])
            return verdict

        s = record("original")
        self.assertEqual(agent(s), "ESCALATED")
        tape = s.finish("ESCALATED")
        live_after_record = calls["live"]
        self.assertEqual(live_after_record, 3)

        r = replay(tape)
        self.assertEqual(agent(r), "ESCALATED")
        self.assertEqual(calls["live"], live_after_record, "replay must make zero live calls")

        f = fork(tape, at=1, override=["the missing document"])
        self.assertEqual(agent(f), "ANSWERED", "the counterfactual should change the outcome")


if __name__ == "__main__":
    unittest.main(verbosity=2)
