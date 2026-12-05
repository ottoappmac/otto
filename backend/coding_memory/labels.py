"""Whether a coding run worked, from the signals Otto sees. Decides what a run may teach.

Sources, most trusted first:

- ``benchmark``: the benchmark's own score (SWE-bench resolved / unresolved). Snapshots only.
- ``user``: thumbs on the run, a whole-turn revert / Undo all (failure), a ``git_commit`` in the run (success).
- ``verified``: a test or typecheck command passed after the run's last edit.
- ``kept``: a later turn started with the run's changes still in place.
- The agent saying it is done is never a source.

A recipe needs a user success, or ``verified`` and ``kept`` together. Lessons come from admitted runs and from
user failures (a revert is the clearest failure signal Otto gets).
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCES = ("benchmark", "user", "verified", "kept")
VALUES = ("success", "failure")


@dataclass(frozen=True)
class Decision:
    status: str                 # pending | admitted | failure
    source: str | None

    @property
    def teaches_recipe(self) -> bool:
        return self.status == "admitted"

    @property
    def teaches_lessons(self) -> bool:
        return self.status in ("admitted", "failure")


def decide(labels: dict[str, str]) -> Decision:
    """``labels``: source → value, the newest per source."""
    bench = labels.get("benchmark")
    if bench in VALUES:
        return Decision("admitted" if bench == "success" else "failure", "benchmark")
    user = labels.get("user")
    if user == "success":
        return Decision("admitted", "user")
    if user == "failure":
        return Decision("failure", "user")
    if labels.get("verified") == "success" and labels.get("kept") == "success":
        return Decision("admitted", "verified")
    return Decision("pending", None)
