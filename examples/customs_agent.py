"""
A customs triage agent that fails, replayed and then forked to find out why.

The scenario is the ordinary one. An agent looks up a shipment, searches a knowledge
base, and answers. On this run the knowledge-base search returns nothing useful, so the
agent escalates to a human instead of answering — a soft failure that costs money and
never raises an exception.

The question you actually want answered is: *would it have answered correctly if the
search had worked, or is the reasoning broken too?* Re-running the agent cannot tell you,
because a fresh run re-rolls every prior decision. Forking can: replay the prefix exactly,
substitute the one response, let the rest run live.

Everything here is deterministic and offline — the "model" is a rule-based stub — so the
demo produces the same artefacts on every machine and in CI.

Run:  python examples/customs_agent.py
"""

from __future__ import annotations

from pathlib import Path

from agentreplay import compare, fork, record, replay, timeline

AWB = "125-44821903"

SHIPMENT_RECORD = {
    "awb": AWB,
    "status": "HELD",
    "reason_code": "DOC_MISSING",
    "origin": "LHR",
    "held_since": "2026-07-22T09:14:22Z",
}

# The knowledge-base article the search *should* have found.
KB_DOC_MISSING = (
    "Reason code DOC_MISSING: customs has not received the required commercial invoice. "
    "The shipper must supply an invoice showing consignor, consignee, itemised goods, "
    "declared value and currency. The shipment stays held until the invoice is filed."
)


# ── the fake world ────────────────────────────────────────────────────────────

def lookup_shipment(awb: str) -> dict:
    return dict(SHIPMENT_RECORD)


def search_kb(query: str) -> list[str]:
    """Deliberately unhelpful: the index has drifted and this query matches nothing."""
    return []


def fake_model(prompt: str) -> str:
    """A rule-based stand-in with the same decision structure as a real agent.

    Substituting a real client changes this function and nothing else — the session
    wrapper does not care what produced the string.
    """
    p = prompt.lower()
    if "decide the next action" in p:
        return "TOOL: get_shipment"
    if "you now have the shipment record" in p:
        return "TOOL: search_kb"
    if "no reference material" in p:
        # The soft failure: no evidence, so it declines to answer.
        return "ESCALATE: insufficient reference material to explain the hold"
    if "reference material:" in p:
        return (
            f"Shipment {AWB} is on hold under reason code DOC_MISSING. Customs has not "
            "received the required commercial invoice. The shipper must supply an invoice "
            "showing consignor, consignee, itemised goods, declared value and currency."
        )
    return "ESCALATE: unrecognised state"


# ── the agent ─────────────────────────────────────────────────────────────────

def run_agent(session, *, awb: str = AWB) -> str:
    """Identical code under record, replay and fork. That is the whole design goal."""
    plan = session.llm("triage-model", f"Shipment {awb}. Decide the next action.",
                       lambda: fake_model(f"Shipment {awb}. Decide the next action."),
                       tokens=42, cost_usd=0.0021)

    record_ = session.tool("get_shipment", {"awb": awb}, lambda: lookup_shipment(awb))

    prompt2 = f"You now have the shipment record {record_}. Decide the next action."
    session.llm("triage-model", prompt2, lambda: fake_model(prompt2), tokens=68, cost_usd=0.0034)

    query = f"reason code {record_['reason_code']} explanation"
    docs = session.tool("search_kb", {"query": query}, lambda: search_kb(query))

    if docs:
        final_prompt = f"Reference material: {' '.join(docs)}\nExplain the hold for {awb}."
    else:
        final_prompt = f"No reference material was found. Explain the hold for {awb} if you can."

    answer = session.llm("triage-model", final_prompt, lambda: fake_model(final_prompt),
                         tokens=180, cost_usd=0.0090)
    return answer


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "docs"

    # 1. Record the failing run.
    s = record("original · kb search returned nothing")
    answer = run_agent(s)
    original = s.finish(final_output=answer)
    original.save(out / "original.json")

    # 2. Replay it. No network, no model, byte-identical.
    r = replay(original, label="replay of original")
    replayed_answer = run_agent(r)
    replayed = r.finish(final_output=replayed_answer)
    assert replayed_answer == answer, "replay must be deterministic"

    # 3. Fork at step 3 (the failed search) and substitute a working result.
    f = fork(original, at=3, override=[KB_DOC_MISSING], label="fork@3 · search returns the article")
    forked_answer = run_agent(f)
    forked = f.finish(final_output=forked_answer)
    forked.save(out / "forked.json")

    cmp_replay = compare(original, replayed)
    cmp_fork = compare(original, forked)

    timeline.write(forked, out / "index.html", comparison=cmp_fork,
                   title="Customs triage agent — forked at step 3")
    timeline.write(original, out / "original.html", comparison=cmp_replay,
                   title="Customs triage agent — original run")

    print(f"\n  original   {len(original.events)} steps · ${original.total_cost:.4f}")
    print(f"    → {answer[:76]}…" if len(answer) > 76 else f"    → {answer}")
    print(f"\n  replay     {cmp_replay.summary()}")
    print(f"\n  fork@3     {len(forked.events)} steps · ${forked.total_cost:.4f}")
    print(f"    → {forked_answer[:76]}…" if len(forked_answer) > 76 else f"    → {forked_answer}")
    print(f"    {cmp_fork.summary()}")
    print(f"\n  wrote {out / 'index.html'}\n")


if __name__ == "__main__":
    main()
