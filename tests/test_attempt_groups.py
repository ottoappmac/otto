"""backend/attempt_groups.py: grouping attempts at the same task and what separated the ones that worked."""

import asyncio
import random
import time

from backend import attempt_groups as ag
from backend.coding_memory.store import CodingMemoryStore


def att(i, outcome, feats, *, session="s", turn=0, weight=1.0, intent="", vec=(), key=None, steps=()):
    return ag.Attempt(id=f"a{i}", scope="p", session_id=session, turn=turn, outcome=outcome, weight=weight,
                      features=list(feats), steps=list(steps), task_key=key, intent=intent, vec=list(vec),
                      created_at=float(i))


def describe(f):
    return f


def test_task_key_needs_a_prompt_that_names_a_task():
    assert ag.task_key_for("try again") is None
    assert ag.task_key_for("Add a discount field to the Order model") == ag.task_key_for(
        "add a discount field, to the order MODEL")
    assert ag.text_key("try again") == ag.text_key("Try again!")


def test_advantage_is_relative_to_the_group():
    group = [att(1, "success", ["file:m.py", "dir:migrations", "check:pytest"]),
             att(2, "success", ["file:m.py", "dir:migrations"]),
             att(3, "failure", ["file:m.py", "nocheck"])]
    adv = {f.name: f.advantage for f in ag.advantages(group)}
    assert adv["file:m.py"] == 0                    # everyone did it: says nothing
    assert adv["dir:migrations"] == 1.0 and adv["nocheck"] == -1.0
    assert adv["check:pytest"] == 0.5
    assert ag.advantages([att(1, "success", ["x"]), att(2, "success", ["y"])]) == []   # all passed: no signal


def test_unknown_outcomes_and_weights():
    group = [att(1, "success", ["a"], weight=0.6), att(2, "failure", ["b"]), att(3, None, ["c"])]
    assert {f.name for f in ag.advantages(group)} == {"a", "b"}
    assert ag.strength(group) == 0.6


def test_retry_chains_follow_turns_and_need_a_link():
    s = [att(1, "failure", ["file:m.py"], turn=0), att(2, "failure", ["file:m.py"], turn=1),
         att(3, "success", ["file:m.py", "file:x.py"], turn=2), att(4, "success", ["file:m.py"], turn=3)]
    [chain] = ag.retry_chains(s)
    assert [a.id for a in chain] == ["a1", "a2", "a3"]                      # ends at the first that worked
    unrelated = [att(1, "failure", ["file:m.py"], turn=0), att(2, "success", ["file:README.md"], turn=1)]
    assert ag.retry_chains(unrelated) == []
    side_by_side = [att(1, "failure", ["file:m.py"], turn=0), att(2, "success", ["file:m.py"], turn=0)]
    assert ag.retry_chains(side_by_side) == []                              # benchmark runs, not retries


def test_divergence_and_a_contrast_with_no_feature_difference():
    assert ag.divergence(["open", "script", "read"], ["open", "click", "click"])[0] == 1
    group = [att(1, "success", ["f"], steps=["open", "script"], intent="format a column as currency in Numbers"),
             att(2, "failure", ["f"], steps=["open", "click"])]
    c = ag.derive("g", "p", "task", group, describe)
    assert c.do == [] and c.avoid == [] and "did script" in c.why
    assert ag.derive("g", "p", "task", [att(1, "success", ["f"]), att(2, "failure", ["f"])], describe) is None


def test_pick_leaves_out_its_own_task_thin_evidence_and_retired():
    vec = [1.0, 0.0]
    c = ag.Contrast(id="g", scope="p", kind="task", when_text="x", do=["d"], avoid=[], why="", text="t",
                    features=["file:m.py"], vec=vec, strength=1.0, n_pass=1, n_fail=1, sessions=["s1"],
                    task_keys=["task:t1"], latest_at=10.0)
    assert ag.pick([c], vec, floor=0.5) is c
    assert ag.pick([c], vec, floor=0.5, exclude_session="s1") is None
    assert ag.pick([c], vec, floor=0.5, exclude_task_key="task:t1") is None
    assert ag.pick([c], vec, floor=0.5, as_of=5.0) is None
    assert ag.pick([c], [0.0, 1.0], floor=0.5) is None
    thin = ag.Contrast(**{**c.__dict__, "strength": 0.3})
    assert ag.pick([thin], vec, floor=0.5) is None
    worn = ag.Contrast(**{**c.__dict__, "uses": 3, "use_failures": 2})
    assert ag.pick([worn], vec, floor=0.5) is None


def test_update_is_fast_at_a_realistic_store_size(tmp_path):
    """2,000 earlier attempts in one project, 384-dim vectors: recording one more and regrouping stays well under
    the time a user would notice (it runs after the turn, in the background)."""
    st = CodingMemoryStore(tmp_path / "m.db")
    rng = random.Random(0)

    def unit(n=384):
        v = [rng.gauss(0, 1) for _ in range(n)]
        norm = sum(x * x for x in v) ** 0.5
        return [x / norm for x in v]

    for i in range(2000):
        st.groups.upsert_attempt(att(i, rng.choice(["success", "failure", None]), [f"file:f{i % 50}.py"],
                                     session=f"s{i // 4}", turn=i % 4, vec=unit()))
    new = att(99999, "success", ["file:f1.py"], session="new", vec=unit(), intent="add a field")
    t = time.perf_counter()
    asyncio.run(ag.update(st.groups, new, describe=describe, embed=None))
    took = time.perf_counter() - t
    assert took < 2.0, took
