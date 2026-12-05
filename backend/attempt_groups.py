"""Attempt groups and contrasts: what separated attempts that worked from attempts that did not, at the same task.

Shared by coding memory (``backend/coding_memory``) and desktop procedural memory (``backend/procedural_memory``).
Each keeps its own tables in its own store; this module only knows attempts as features and outcomes. The domain
says what an attempt looked like (``Attempt``) and how to word a feature (``describe``).

The idea is group-relative scoring, as in GRPO, applied to memory instead of weights: attempts at the same task are
compared with each other, groups where every attempt passed or every attempt failed say nothing, and a feature's
advantage is how much more often the passing attempts had it than the failing ones.

Groups, most trusted first (all formed after a run, never while the user waits):

- ``retry``: in one session, a turn that failed (reverted, thumbs down, judged failed) and the turns after it that
  ask for the same thing again (they share a file or an app, or their prompts are similar). Position, not text, says
  "try again" is the same task.
- ``task``: the same task key: a benchmark task id, a scheduled task, or the same long prompt word for word.
- ``intent``: other sessions of the same scope whose intent is very similar *and* whose files or apps overlap. The
  second check stops "test for login" and "test for logout" from merging.

A contrast is written only for a mixed group. Its "do" and "avoid" lines are the features with a large advantage,
so every line is grounded in what the attempts did; a model may add one "why" sentence but never a step.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
import struct
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, scope TEXT NOT NULL, session_id TEXT NOT NULL, turn INTEGER NOT NULL DEFAULT 0,
    task_key TEXT, keys TEXT NOT NULL DEFAULT '[]', outcome TEXT, weight REAL NOT NULL DEFAULT 0,
    features TEXT NOT NULL DEFAULT '[]',
    steps TEXT NOT NULL DEFAULT '[]', intent TEXT NOT NULL DEFAULT '', vec BLOB, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_scope ON attempts(scope);
CREATE INDEX IF NOT EXISTS idx_attempts_session ON attempts(scope, session_id);
CREATE INDEX IF NOT EXISTS idx_attempts_task ON attempts(scope, task_key);
CREATE TABLE IF NOT EXISTS attempt_groups (
    id TEXT PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
    state TEXT NOT NULL, n_pass INTEGER NOT NULL, n_fail INTEGER NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS group_members (
    group_id TEXT NOT NULL REFERENCES attempt_groups(id) ON DELETE CASCADE,
    attempt_id TEXT NOT NULL REFERENCES attempts(id) ON DELETE CASCADE,
    PRIMARY KEY (group_id, attempt_id)
);
CREATE INDEX IF NOT EXISTS idx_members_attempt ON group_members(attempt_id);
CREATE TABLE IF NOT EXISTS contrasts (
    id TEXT PRIMARY KEY REFERENCES attempt_groups(id) ON DELETE CASCADE,
    scope TEXT NOT NULL, kind TEXT NOT NULL, when_text TEXT NOT NULL, body TEXT NOT NULL, text TEXT NOT NULL,
    features TEXT NOT NULL, vec BLOB, strength REAL NOT NULL, n_pass INTEGER NOT NULL, n_fail INTEGER NOT NULL,
    sessions TEXT NOT NULL, task_keys TEXT NOT NULL, latest_at REAL NOT NULL, hidden INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_contrasts_scope ON contrasts(scope);
CREATE TABLE IF NOT EXISTS contrast_usage (
    contrast_id TEXT NOT NULL, session_id TEXT NOT NULL, outcome TEXT, created_at REAL NOT NULL,
    PRIMARY KEY (contrast_id, session_id)
);
"""

# Weights of the labels an outcome comes from: how much one attempt counts as evidence.
WEIGHTS = {"benchmark": 1.0, "user": 1.0, "judge": 0.7, "verified": 0.6}
MIN_ADVANTAGE = 0.5          # a feature goes in "do" / "avoid" when the passing and failing shares differ this much
MIN_STRENGTH = 0.6           # served only with this much evidence on each side (one verified pass vs a user failure)
STRONG = 1.0                 # below this on either side, the contrast is shown as weak evidence
INTENT_COS = 0.9             # cross-session intent groups: very similar intent...
INTENT_OVERLAP = 0.5         # ...and at least this Jaccard overlap of files / apps
RETRY_COS = 0.6              # a later turn in the session is a retry if it shares a file / app, or is this similar
TASK_KEY_MIN_WORDS = 6       # a prompt is a task key only when it is long enough to name a task ("try again" is not)
MAX_DO, MAX_AVOID = 4, 3
RETIRE_MIN_USES, RETIRE_FAILURE_RATE = 3, 2 / 3


@dataclass
class Attempt:
    id: str
    scope: str                                  # coding: project id; desktop: agent family
    session_id: str
    turn: int                                   # order in the session
    outcome: str | None                         # success | failure | None (not known: not evidence)
    weight: float                               # WEIGHTS of the label behind the outcome
    features: list[str]                         # "file:app/models.py", "check:pytest <path>", "app:Notes", ...
    steps: list[str] = field(default_factory=list)   # what it did, in order (for the divergence point)
    task_key: str | None = None
    keys: list[str] = field(default_factory=list)   # more ids of its task, only to keep it from being served back
    intent: str = ""
    vec: list[float] = field(default_factory=list)
    created_at: float = 0.0

    @property
    def overlap_features(self) -> set[str]:
        """The features that say two attempts worked on the same thing: files, folders, apps."""
        return {f for f in self.features if f.split(":", 1)[0] in ("file", "dir", "app")}


@dataclass
class Contrast:
    id: str
    scope: str
    kind: str
    when_text: str
    do: list[str]
    avoid: list[str]
    why: str
    text: str
    features: list[str]
    vec: list[float]
    strength: float
    n_pass: int
    n_fail: int
    sessions: list[str]
    task_keys: list[str]
    latest_at: float
    uses: int = 0
    use_failures: int = 0


# ── pure functions ──────────────────────────────────────────────────────────────────────────────────────────

def _norm_text(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def text_key(text: str) -> str:
    """The prompt's own key, whatever its length (for leaving a task's own attempts out)."""
    return "text:" + hashlib.sha1(_norm_text(text).encode()).hexdigest()[:16]


def task_key_for(text: str) -> str | None:
    """A grouping key for a prompt that names a task by itself (long enough); None for "try again" and the like."""
    return text_key(text) if len(_norm_text(text).split()) >= TASK_KEY_MIN_WORDS else None


def cos(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def state_of(n_pass: int, n_fail: int) -> str:
    if n_pass and n_fail:
        return "mixed"
    if n_pass + n_fail <= 1:
        return "single"
    return "all_pass" if n_pass else "all_fail"


@dataclass
class Feature:
    name: str
    advantage: float                 # weighted share among passing attempts minus share among failing ones
    with_pass: int
    with_fail: int


def advantages(attempts: list[Attempt]) -> list[Feature]:
    """Each feature's group-relative advantage. Only attempts with a known outcome count."""
    passing = [a for a in attempts if a.outcome == "success"]
    failing = [a for a in attempts if a.outcome == "failure"]
    if not passing or not failing:
        return []
    wp = sum(a.weight for a in passing) or 1.0
    wf = sum(a.weight for a in failing) or 1.0
    names = sorted({f for a in passing + failing for f in a.features})
    out = []
    for f in names:
        sp = sum(a.weight for a in passing if f in a.features) / wp
        sf = sum(a.weight for a in failing if f in a.features) / wf
        out.append(Feature(f, round(sp - sf, 3), sum(1 for a in passing if f in a.features),
                           sum(1 for a in failing if f in a.features)))
    return sorted(out, key=lambda x: -abs(x.advantage))


def divergence(passing: list[str], failing: list[str], context: int = 3) -> tuple[int, list[str], list[str]] | None:
    """Where a passing and a failing attempt part ways: the index and a few steps of each from there."""
    sm = difflib.SequenceMatcher(a=passing, b=failing, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            return i1, passing[i1:i1 + context], failing[j1:j1 + context]
    return None


def strength(attempts: list[Attempt]) -> float:
    """The evidence on the weaker side: a contrast is only as sure as its thinnest side."""
    p = sum(a.weight for a in attempts if a.outcome == "success")
    f = sum(a.weight for a in attempts if a.outcome == "failure")
    return round(min(p, f), 3)


def derive(group_id: str, scope: str, kind: str, attempts: list[Attempt],
           describe: Callable[[str], str | None]) -> Contrast | None:
    """A contrast for a mixed group, or None when the passing and failing attempts did not differ in any feature the
    domain can put into words."""
    passing = [a for a in attempts if a.outcome == "success"]
    failing = [a for a in attempts if a.outcome == "failure"]
    if not passing or not failing:
        return None
    feats = advantages(attempts)
    do = [(f, d) for f in feats if f.advantage >= MIN_ADVANTAGE and (d := describe(f.name))][:MAX_DO]
    avoid = [(f, d) for f in feats if f.advantage <= -MIN_ADVANTAGE and (d := describe(f.name))][:MAX_AVOID]
    best = max(passing, key=lambda a: (a.weight, a.created_at))
    worst = max(failing, key=lambda a: (a.weight, a.created_at))
    why = ""
    div = divergence(best.steps, worst.steps)
    if div and div[1] and div[2] and not (do or avoid):
        why = f"From step {div[0] + 1}, the attempt that worked did {div[1][0]}; the one that failed did {div[2][0]}."
    if not (do or avoid or why):
        return None
    # What the task was: the first attempt whose prompt names it. A retry's own prompt is often "try again".
    named = [x.intent for x in sorted(attempts, key=lambda x: (x.turn, x.created_at))
             if len(_norm_text(x.intent).split()) >= TASK_KEY_MIN_WORDS]
    when = (named[0] if named else best.intent or "").strip()[:160]
    c = Contrast(id=group_id, scope=scope, kind=kind, when_text=when, do=[d for _, d in do],
                 avoid=[d for _, d in avoid], why=why, text="", features=[f.name for f, _ in do + avoid],
                 vec=[], strength=strength(attempts), n_pass=len(passing), n_fail=len(failing),
                 sessions=sorted({a.session_id for a in attempts}),
                 task_keys=sorted({a.task_key for a in attempts if a.task_key} | {k for a in attempts for k in a.keys}),
                 latest_at=max(a.created_at for a in attempts))
    c.text = render(c)
    return c


def render(c: Contrast) -> str:
    weak = "" if c.strength >= STRONG else "; little evidence, weigh it lightly"
    head = (f"Earlier attempts at {c.when_text or 'a similar task'} ({c.n_pass} worked, {c.n_fail} did not{weak}):")
    lines = [head]
    lines += [f"- worked: {d}" for d in c.do]
    lines += [f"- did not work: {d}" for d in c.avoid]
    if c.why:
        lines.append(f"- {c.why}")
    return "\n".join(lines)


def retired(c: Contrast) -> bool:
    return c.uses >= RETIRE_MIN_USES and c.use_failures / c.uses >= RETIRE_FAILURE_RATE


def pick(contrasts: list[Contrast], query_vec: list[float], *, features: set[str] = frozenset(), floor: float,
         exclude_session: str | None = None, exclude_task_key: str | None = None,
         as_of: float | None = None) -> Contrast | None:
    """The best contrast for a query, or None. Never one built from the asking session or task (a benchmark task must
    not read its own attempts), never one with too little evidence, never a retired one."""
    best, best_score = None, 0.0
    for c in contrasts:
        if c.strength < MIN_STRENGTH or retired(c):
            continue
        if exclude_session and exclude_session in c.sessions:
            continue
        if exclude_task_key and exclude_task_key in c.task_keys:
            continue
        if as_of is not None and c.latest_at >= as_of:
            continue
        dense = cos(query_vec, c.vec)
        if dense < floor:
            continue
        overlap = jaccard(features, {f for f in c.features if f.split(":", 1)[0] in ("file", "dir", "app")})
        score = (0.8 * dense + 0.2 * overlap) * (0.75 + 0.25 * min(c.strength, 2.0) / 2.0)
        if score > best_score:
            best, best_score = c, score
    return best


# ── grouping ────────────────────────────────────────────────────────────────────────────────────────────────

def retry_chains(attempts: list[Attempt]) -> list[list[Attempt]]:
    """In one session: a failed turn and the turns after it that go at the same thing again, up to the first that
    does not fail. A later turn joins only if it shares a file / app with the chain or its intent is similar."""
    chains, chain = [], None
    for a in sorted(attempts, key=lambda x: (x.turn, x.created_at)):
        if chain is not None:
            # A retry comes in a later turn; attempts in the same turn are side by side (benchmark runs), not retries.
            related = a.turn > chain[-1].turn and any(
                a.overlap_features & b.overlap_features or cos(a.vec, b.vec) >= RETRY_COS for b in chain)
            if not related:
                chains.append(chain)
                chain = None
            else:
                chain.append(a)
                if a.outcome != "failure":
                    chains.append(chain)
                    chain = None
                continue
        if a.outcome == "failure":
            chain = [a]
    if chain is not None:
        chains.append(chain)
    return [c for c in chains if len(c) > 1]


def group_id(scope: str, kind: str, key: str) -> str:
    return hashlib.sha1(f"{scope}|{kind}|{key}".encode()).hexdigest()[:16]


# ── storage ─────────────────────────────────────────────────────────────────────────────────────────────────

def _pack(vec: list[float]) -> bytes | None:
    return struct.pack(f"<{len(vec)}f", *vec) if vec else None


def _unpack(blob: bytes | None) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob)) if blob else []


def ensure_schema(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA)


class GroupStore:
    """The attempt / group / contrast tables inside a memory's own SQLite file. ``connect`` is that store's
    connection factory (one lock, foreign keys on). A read-only snapshot built before these tables existed reads as
    empty."""

    def __init__(self, connect: Callable[[], AbstractContextManager[sqlite3.Connection]], *, read_only: bool) -> None:
        self.connect = connect
        self.read_only = read_only
        with connect() as db:
            if not read_only:
                ensure_schema(db)
            self.available = bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='contrasts'").fetchone())

    # attempts

    def upsert_attempt(self, a: Attempt) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO attempts (id, scope, session_id, turn, task_key, keys, outcome, weight, features, steps, "
                "intent, vec, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "scope=excluded.scope, turn=excluded.turn, task_key=excluded.task_key, keys=excluded.keys, "
                "outcome=excluded.outcome, weight=excluded.weight, "
                "features=excluded.features, steps=excluded.steps, intent=excluded.intent, "
                "vec=COALESCE(excluded.vec, attempts.vec)",
                (a.id, a.scope, a.session_id, a.turn, a.task_key, json.dumps(a.keys), a.outcome, a.weight,
                 json.dumps(a.features),
                 json.dumps(a.steps), a.intent, _pack(a.vec), a.created_at or time.time()))

    def remove_attempt(self, attempt_id: str) -> list[str]:
        """The run is gone or excluded: it stops counting. Returns the groups it was in (to derive again)."""
        with self.connect() as db:
            gids = [r[0] for r in db.execute("SELECT group_id FROM group_members WHERE attempt_id=?", (attempt_id,))]
            db.execute("DELETE FROM attempts WHERE id=?", (attempt_id,))
        return gids

    def attempts(self, ids: list[str] | None = None, *, scope: str | None = None, session_id: str | None = None,
                 task_key: str | None = None, with_vec: bool = False) -> list[Attempt]:
        q, args = "SELECT * FROM attempts WHERE 1=1", []
        if ids is not None:
            if not ids:
                return []
            q += f" AND id IN ({','.join('?' * len(ids))})"
            args += ids
        for col, val in (("scope", scope), ("session_id", session_id), ("task_key", task_key)):
            if val is not None:
                q += f" AND {col}=?"
                args.append(val)
        if with_vec:
            q += " AND vec IS NOT NULL"
        with self.connect() as db:
            rows = db.execute(q, args).fetchall()
        return [Attempt(id=r["id"], scope=r["scope"], session_id=r["session_id"], turn=r["turn"], outcome=r["outcome"],
                        weight=r["weight"], features=json.loads(r["features"]), steps=json.loads(r["steps"]),
                        task_key=r["task_key"], keys=json.loads(r["keys"]), intent=r["intent"], vec=_unpack(r["vec"]), created_at=r["created_at"])
                for r in rows]

    # groups

    def set_group(self, scope: str, kind: str, key: str, member_ids: list[str]) -> str:
        gid = group_id(scope, kind, key)
        with self.connect() as db:
            db.execute("INSERT INTO attempt_groups (id, scope, kind, key, state, n_pass, n_fail, updated_at) "
                       "VALUES (?,?,?,?,'single',0,0,?) ON CONFLICT(id) DO NOTHING", (gid, scope, kind, key, time.time()))
            db.execute("DELETE FROM group_members WHERE group_id=?", (gid,))
            db.executemany("INSERT OR IGNORE INTO group_members (group_id, attempt_id) VALUES (?,?)",
                           [(gid, m) for m in member_ids])
        return gid

    def add_members(self, gid: str, member_ids: list[str]) -> None:
        with self.connect() as db:
            db.executemany("INSERT OR IGNORE INTO group_members (group_id, attempt_id) VALUES (?,?)",
                           [(gid, m) for m in member_ids])

    def drop_groups(self, gids: list[str]) -> None:
        with self.connect() as db:
            db.executemany("DELETE FROM attempt_groups WHERE id=?", [(g,) for g in gids])

    def groups_of(self, attempt_id: str, kind: str | None = None) -> list[dict]:
        q = ("SELECT g.* FROM attempt_groups g JOIN group_members m ON m.group_id=g.id WHERE m.attempt_id=?"
             + (" AND g.kind=?" if kind else ""))
        with self.connect() as db:
            return [dict(r) for r in db.execute(q, (attempt_id, kind) if kind else (attempt_id,))]

    def groups(self, scope: str | None = None, kind: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM attempt_groups WHERE 1=1", []
        if scope is not None:
            q += " AND scope=?"
            args.append(scope)
        if kind is not None:
            q += " AND kind=?"
            args.append(kind)
        with self.connect() as db:
            return [dict(r) for r in db.execute(q + " ORDER BY updated_at DESC", args)]

    def group(self, gid: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM attempt_groups WHERE id=?", (gid,)).fetchone()
            if row is None:
                return None
            members = [r[0] for r in db.execute("SELECT attempt_id FROM group_members WHERE group_id=?", (gid,))]
        return {**dict(row), "members": members}

    def set_state(self, gid: str, n_pass: int, n_fail: int) -> str:
        st = state_of(n_pass, n_fail)
        with self.connect() as db:
            db.execute("UPDATE attempt_groups SET state=?, n_pass=?, n_fail=?, updated_at=? WHERE id=?",
                       (st, n_pass, n_fail, time.time(), gid))
        return st

    # contrasts

    def put_contrast(self, c: Contrast) -> None:
        body = json.dumps({"do": c.do, "avoid": c.avoid, "why": c.why})
        with self.connect() as db:
            db.execute(
                "INSERT INTO contrasts (id, scope, kind, when_text, body, text, features, vec, strength, n_pass, n_fail, "
                "sessions, task_keys, latest_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO "
                "UPDATE SET when_text=excluded.when_text, body=excluded.body, text=excluded.text, "
                "features=excluded.features, vec=COALESCE(excluded.vec, contrasts.vec), strength=excluded.strength, "
                "n_pass=excluded.n_pass, n_fail=excluded.n_fail, sessions=excluded.sessions, "
                "task_keys=excluded.task_keys, latest_at=excluded.latest_at, updated_at=excluded.updated_at",
                (c.id, c.scope, c.kind, c.when_text, body, c.text, json.dumps(c.features), _pack(c.vec), c.strength,
                 c.n_pass, c.n_fail, json.dumps(c.sessions), json.dumps(c.task_keys), c.latest_at, time.time()))

    def drop_contrast(self, gid: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM contrasts WHERE id=?", (gid,))

    def hide_contrast(self, gid: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE contrasts SET hidden=1 WHERE id=?", (gid,))

    def contrasts(self, scope: str | None = None, *, include_hidden: bool = False) -> list[Contrast]:
        if not self.available:
            return []
        q, args = ("SELECT c.*, (SELECT COUNT(*) FROM contrast_usage u WHERE u.contrast_id=c.id AND u.outcome IS NOT "
                   "NULL) AS uses, (SELECT COUNT(*) FROM contrast_usage u WHERE u.contrast_id=c.id AND "
                   "u.outcome='failure') AS use_failures FROM contrasts c WHERE 1=1"), []
        if scope is not None:
            q += " AND c.scope=?"
            args.append(scope)
        if not include_hidden:
            q += " AND c.hidden=0"
        with self.connect() as db:
            rows = db.execute(q, args).fetchall()
        out = []
        for r in rows:
            body = json.loads(r["body"])
            out.append(Contrast(id=r["id"], scope=r["scope"], kind=r["kind"], when_text=r["when_text"], do=body["do"],
                                avoid=body["avoid"], why=body.get("why") or "", text=r["text"],
                                features=json.loads(r["features"]), vec=_unpack(r["vec"]), strength=r["strength"],
                                n_pass=r["n_pass"], n_fail=r["n_fail"], sessions=json.loads(r["sessions"]),
                                task_keys=json.loads(r["task_keys"]), latest_at=r["latest_at"], uses=r["uses"],
                                use_failures=r["use_failures"]))
        return out

    def record_usage(self, contrast_id: str, session_id: str) -> None:
        if self.read_only:
            return
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO contrast_usage (contrast_id, session_id, created_at) VALUES (?,?,?)",
                       (contrast_id, session_id, time.time()))

    def record_outcome(self, session_id: str, outcome: str) -> int:
        if self.read_only or not self.available:
            return 0
        with self.connect() as db:
            return db.execute("UPDATE contrast_usage SET outcome=? WHERE session_id=?", (outcome, session_id)).rowcount


# ── keeping groups and contrasts up to date ─────────────────────────────────────────────────────────────────

Describe = Callable[[str], "str | None"]
Embed = Callable[[list[str]], Any]          # async: texts -> vectors


async def update(gs: GroupStore, attempt: Attempt, *, describe: Describe, embed: Embed | None,
                 cross_session: bool = True) -> list[str]:
    """Record an attempt and bring every group it belongs to up to date: its session's retry chains, its task-key
    group, and (``cross_session``) the intent group of similar attempts from other sessions. Returns the ids of the
    contrasts now stored for those groups. Cheap: a few indexed queries and, for intent groups, one pass over the
    scope's attempt vectors."""
    gs.upsert_attempt(attempt)
    touched: set[str] = set()

    # retry: rebuilt from scratch for the session (a handful of turns), since a label can arrive after the retry
    session = gs.attempts(scope=attempt.scope, session_id=attempt.session_id)
    old = {g["id"] for a in session for g in gs.groups_of(a.id, "retry")}
    new = set()
    for chain in retry_chains(session):
        gid = gs.set_group(attempt.scope, "retry", f"{attempt.session_id}|{chain[0].turn}", [a.id for a in chain])
        new.add(gid)
    gone = old - new
    if gone:
        for gid in gone:
            gs.drop_contrast(gid)
        gs.drop_groups(sorted(gone))
    touched |= new

    if attempt.task_key:
        same = gs.attempts(scope=attempt.scope, task_key=attempt.task_key)
        if len(same) > 1:
            touched.add(gs.set_group(attempt.scope, "task", attempt.task_key, [a.id for a in same]))

    if cross_session and attempt.vec:
        mine = attempt.overlap_features
        near = [a for a in gs.attempts(scope=attempt.scope, with_vec=True)
                if a.session_id != attempt.session_id and cos(attempt.vec, a.vec) >= INTENT_COS
                and jaccard(mine, a.overlap_features) >= INTENT_OVERLAP]
        if near:
            existing = sorted({g["id"] for a in near + [attempt] for g in gs.groups_of(a.id, "intent")})
            gid = existing[0] if existing else gs.set_group(attempt.scope, "intent", attempt.id, [])
            gs.add_members(gid, [attempt.id] + [a.id for a in near])
            touched.add(gid)

    touched |= {g["id"] for g in gs.groups_of(attempt.id)}       # its outcome may have changed in an older group
    return [cid for gid in sorted(touched) if (cid := await rederive(gs, gid, describe=describe, embed=embed))]


async def rederive(gs: GroupStore, gid: str, *, describe: Describe, embed: Embed | None) -> str | None:
    """Count the group again and write (or drop) its contrast."""
    g = gs.group(gid)
    if g is None:
        return None
    members = gs.attempts(g["members"])
    n_pass = sum(1 for a in members if a.outcome == "success")
    n_fail = sum(1 for a in members if a.outcome == "failure")
    if gs.set_state(gid, n_pass, n_fail) != "mixed":
        gs.drop_contrast(gid)
        return None
    c = derive(gid, g["scope"], g["kind"], members, describe)
    if c is None:
        gs.drop_contrast(gid)
        return None
    if embed is not None:
        try:
            c.vec = (await embed([c.when_text or c.text]))[0]
        except Exception:  # noqa: BLE001 — stored without a vector; not served until embedded
            c.vec = []
    gs.put_contrast(c)
    return c.id
