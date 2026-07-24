"""
Comparing two runs.

Once you can replay and fork, the useful question becomes "where exactly did these two
runs stop agreeing?" — which is a sequence-alignment problem, not a diff of final
outputs. Two runs can produce the same answer via completely different tool calls, and
they can produce different answers from an identical prefix. Both matter, and only the
step-level view tells them apart.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cassette import Cassette, Event


@dataclass(frozen=True)
class StepDiff:
    step: int
    status: str          # "same" | "changed" | "only_a" | "only_b"
    a: Event | None
    b: Event | None

    @property
    def label(self) -> str:
        ev = self.a or self.b
        return f"{ev.kind}:{ev.name}" if ev else "—"


@dataclass
class RunComparison:
    steps: tuple[StepDiff, ...]
    first_divergence: int | None
    same_count: int
    changed_count: int
    a_label: str
    b_label: str
    a_cost: float
    b_cost: float
    a_steps: int
    b_steps: int

    @property
    def identical(self) -> bool:
        return self.first_divergence is None and self.a_steps == self.b_steps

    def summary(self) -> str:
        if self.identical:
            return f"identical — {self.same_count} steps replayed exactly"
        where = f"diverged at step {self.first_divergence}" if self.first_divergence is not None else "same prefix"
        return (f"{where} · {self.same_count} shared, {self.changed_count} changed · "
                f"{self.a_steps}→{self.b_steps} steps")


def compare(a: Cassette, b: Cassette) -> RunComparison:
    """Align two runs step by step.

    Alignment is positional and stops being meaningful after the first divergence — once
    an agent takes a different branch, step 6 in one run and step 6 in the other are not
    the same decision. Reporting the first divergence point and then simply listing the
    remainder is more honest than pretending a fuzzy alignment past it means something.
    """
    steps: list[StepDiff] = []
    first_div: int | None = None
    same = changed = 0

    for i in range(max(len(a.events), len(b.events))):
        ea = a.events[i] if i < len(a.events) else None
        eb = b.events[i] if i < len(b.events) else None

        if ea and eb:
            if ea.signature == eb.signature:
                status = "same"
                same += 1
            else:
                status = "changed"
                changed += 1
                if first_div is None:
                    first_div = i
        elif ea:
            status = "only_a"
            if first_div is None:
                first_div = i
        else:
            status = "only_b"
            if first_div is None:
                first_div = i

        steps.append(StepDiff(step=i, status=status, a=ea, b=eb))

    return RunComparison(
        steps=tuple(steps),
        first_divergence=first_div,
        same_count=same,
        changed_count=changed,
        a_label=a.label,
        b_label=b.label,
        a_cost=a.total_cost,
        b_cost=b.total_cost,
        a_steps=len(a.events),
        b_steps=len(b.events),
    )
