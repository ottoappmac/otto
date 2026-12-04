"""SQLite store for coding memory.

- ``projects``: one row per project.
- ``items``: what is shown. ``command`` and ``fix`` items are backed by ``sightings`` (counts are derived from
  them, so saving the same session again after every turn changes nothing). ``recipe`` and ``lesson`` items belong
  to a labelled run and carry a vector.
- ``runs`` and ``run_labels``: one row per coding-agent turn, with its labels.
- ``usage``: which recipe / lesson items a session was given, and how that session's run ended.

Benchmarks serve a read-only snapshot. Every read takes ``as_of`` / ``exclude_session`` so a task never sees its
own run or runs from after it.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from backend import attempt_groups
from backend.coding_memory.extract import Fact
from backend.coding_memory.project import Project

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, root TEXT NOT NULL, remote TEXT, name TEXT NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, category TEXT NOT NULL, key TEXT NOT NULL,
    text TEXT NOT NULL, cwd TEXT NOT NULL, command TEXT NOT NULL,
    hidden INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL,
    UNIQUE (project_id, key)
);
CREATE TABLE IF NOT EXISTS sightings (
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL, call_id TEXT NOT NULL,
    ok INTEGER NOT NULL, seen_at REAL NOT NULL, ord INTEGER NOT NULL,
    PRIMARY KEY (item_id, session_id, call_id)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL, tag TEXT NOT NULL, user_index INTEGER,
    task_text TEXT NOT NULL, data TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', intent TEXT, taught_status TEXT,
    excluded INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS run_labels (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    source TEXT NOT NULL, value TEXT NOT NULL, note TEXT, created_at REAL NOT NULL,
    PRIMARY KEY (run_id, source)
);
CREATE TABLE IF NOT EXISTS usage (
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL, outcome TEXT, created_at REAL NOT NULL,
    PRIMARY KEY (item_id, session_id)
);
CREATE TABLE IF NOT EXISTS served (
    session_id TEXT NOT NULL, kind TEXT NOT NULL, item_ids TEXT NOT NULL, tokens INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_items_project ON items(project_id);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
"""
# Columns added after the first release of the table.
_MIGRATIONS = (
    ("items", "run_id", "TEXT REFERENCES runs(id) ON DELETE CASCADE"),
    ("items", "paths", "TEXT"),
    ("items", "vector", "BLOB"),
)
FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(item_id UNINDEXED, text)"


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


@dataclass
class Item:
    id: int
    project_id: str
    kind: str
    category: str
    key: str
    text: str
    cwd: str
    command: str
    successes: int = 0
    failures_since_ok: int = 0  # sightings that could not run, after the last one that worked
    last_ok: float | None = None
    last_seen: float = 0.0
    run_id: str | None = None
    paths: list[str] = field(default_factory=list)
    vector: list[float] = field(default_factory=list)
    uses: int = 0
    use_failures: int = 0


class CodingMemoryStore:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._lock = threading.Lock()
        self.has_fts = False
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            with self.connect() as db:
                self.has_fts = bool(db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='items_fts'").fetchone())
            self.groups = attempt_groups.GroupStore(self.connect, read_only=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            cols = {(t, r[1]) for t in ("items",) for r in db.execute(f"PRAGMA table_info({t})")}
            for table, col, decl in _MIGRATIONS:
                if (table, col) not in cols:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            try:
                db.execute(FTS_SCHEMA)
                self.has_fts = True
            except sqlite3.OperationalError:
                self.has_fts = False
        # Attempts at the same task, grouped, and what separated the ones that worked (backend/attempt_groups.py).
        self.groups = attempt_groups.GroupStore(self.connect, read_only=False)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self.read_only:
                db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
            else:
                db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            try:
                yield db
                if not self.read_only:
                    db.commit()
            finally:
                db.close()

    # ── meta ───────────────────────────────────────────────────────────────────────────────────────────────

    def get_meta(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO meta (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, value))

    def meta_keys(self, prefix: str) -> list[str]:
        with self.connect() as db:
            return [r[0] for r in db.execute("SELECT key FROM meta WHERE substr(key, 1, ?) = ? ORDER BY key",
                                             (len(prefix), prefix))]

    # ── projects ───────────────────────────────────────────────────────────────────────────────────────────

    def _upsert_project(self, db: sqlite3.Connection, project: Project, now: float) -> None:
        db.execute("INSERT INTO projects (id, root, remote, name, updated_at) VALUES (?,?,?,?,?) "
                   "ON CONFLICT(id) DO UPDATE SET root=excluded.root, remote=excluded.remote, "
                   "name=excluded.name, updated_at=excluded.updated_at",
                   (project.id, project.root, project.remote, project.name, now))

    def projects(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT p.*, "
                "(SELECT COUNT(*) FROM items i WHERE i.project_id=p.id AND i.hidden=0) AS items, "
                "(SELECT COUNT(*) FROM runs r WHERE r.project_id=p.id) AS runs "
                "FROM projects p ORDER BY p.updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def project(self, project_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        return dict(row) if row else None

    def forget_project(self, project_id: str) -> None:
        with self.connect() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM items WHERE project_id=?", (project_id,))]
            if self.has_fts:
                db.executemany("DELETE FROM items_fts WHERE item_id=?", [(str(i),) for i in ids])
            db.execute("DELETE FROM projects WHERE id=?", (project_id,))
            for table in ("contrasts", "attempt_groups", "attempts"):
                db.execute(f"DELETE FROM {table} WHERE scope=?", (project_id,))

    # ── facts (commands and fixes) ─────────────────────────────────────────────────────────────────────────

    def record(self, project: Project, session_id: str, facts: list[Fact], *, seen_at: float | None = None) -> int:
        """Store one session's facts. Returns how many sightings were new."""
        now = seen_at if seen_at is not None else time.time()
        new = 0
        with self.connect() as db:
            self._upsert_project(db, project, time.time())
            for ord_, f in enumerate(facts):
                db.execute("INSERT INTO items (project_id, kind, category, key, text, cwd, command, created_at) "
                           "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(project_id, key) DO NOTHING",
                           (project.id, f.kind, f.category, f.key, f.text, f.cwd, f.command, now))
                if f.ok:   # the newest working form is the one shown
                    db.execute("UPDATE items SET text=?, cwd=?, command=? WHERE project_id=? AND key=?",
                               (f.text, f.cwd, f.command, project.id, f.key))
                item_id = db.execute("SELECT id FROM items WHERE project_id=? AND key=?",
                                     (project.id, f.key)).fetchone()[0]
                cur = db.execute("INSERT OR IGNORE INTO sightings (item_id, session_id, call_id, ok, seen_at, ord) "
                                 "VALUES (?,?,?,?,?,?)", (item_id, session_id, f.call_id, int(f.ok), now, ord_))
                new += cur.rowcount
        return new

    def items(self, project_id: str, *, include_hidden: bool = False, as_of: float | None = None,
              exclude_session: str | None = None) -> list[Item]:
        """Command and fix items with counts from their sightings (recipes and lessons: ``learned``)."""
        cond, args = "", [project_id]
        if as_of is not None:
            cond += " AND s.seen_at < ?"
            args.append(as_of)
        if exclude_session:
            cond += " AND s.session_id != ?"
            args.append(exclude_session)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM items WHERE project_id=? AND kind IN ('command','fix')"
                              + ("" if include_hidden else " AND hidden=0"), (project_id,)).fetchall()
            sightings = db.execute(
                "SELECT s.item_id, s.ok, s.seen_at FROM sightings s JOIN items i ON i.id=s.item_id "
                "WHERE i.project_id=?" + cond + " ORDER BY s.seen_at, s.ord", args).fetchall()
        stats: dict[int, list] = {}
        for s in sightings:
            st = stats.setdefault(s["item_id"], [0, 0, None, 0.0])   # successes, fails since ok, last ok, last seen
            if s["ok"]:
                st[0] += 1
                st[1] = 0
                st[2] = s["seen_at"]
            else:
                st[1] += 1
            st[3] = s["seen_at"]
        out = []
        for r in rows:
            succ, fails, last_ok, last_seen = stats.get(r["id"], [0, 0, None, 0.0])
            out.append(Item(id=r["id"], project_id=r["project_id"], kind=r["kind"], category=r["category"],
                            key=r["key"], text=r["text"], cwd=r["cwd"], command=r["command"], successes=succ,
                            failures_since_ok=fails, last_ok=last_ok, last_seen=last_seen))
        return out

    def hide(self, item_id: int) -> None:
        """The user removed it. It stays hidden when it is seen again."""
        with self.connect() as db:
            db.execute("UPDATE items SET hidden=1 WHERE id=?", (item_id,))

    def prune(self, project_id: str, max_items: int) -> int:
        """Drop the least recently seen command / fix items over ``max_items``. Hidden ones count, so a removal
        sticks."""
        if max_items <= 0:
            return 0
        items = sorted(self.items(project_id, include_hidden=True), key=lambda it: it.last_seen, reverse=True)
        drop = [it.id for it in items[max_items:]]
        if drop:
            with self.connect() as db:
                db.executemany("DELETE FROM items WHERE id=?", [(i,) for i in drop])
        return len(drop)

    # ── runs and labels ────────────────────────────────────────────────────────────────────────────────────

    def upsert_run(self, project: Project, *, run_id: str, session_id: str, tag: str, user_index: int | None,
                   task_text: str, data: dict, created_at: float | None = None) -> None:
        now = created_at if created_at is not None else time.time()
        with self.connect() as db:
            self._upsert_project(db, project, time.time())
            db.execute("INSERT INTO runs (id, project_id, session_id, tag, user_index, task_text, data, created_at) "
                       "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data, "
                       "task_text=excluded.task_text",
                       (run_id, project.id, session_id, tag, user_index, task_text, json.dumps(data), now))

    def set_task_text(self, run_id: str, text: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE runs SET task_text=? WHERE id=?", (text, run_id))

    def run(self, run_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return _run_dict(row) if row else None

    def runs_for_session(self, session_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM runs WHERE session_id=? ORDER BY user_index, created_at",
                              (session_id,)).fetchall()
        return [_run_dict(r) for r in rows]

    def runs_for_project(self, project_id: str, limit: int = 200) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM runs WHERE project_id=? ORDER BY created_at DESC LIMIT ?",
                              (project_id, limit)).fetchall()
        return [_run_dict(r) for r in rows]

    def add_label(self, run_id: str, source: str, value: str, note: str | None = None) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO run_labels (run_id, source, value, note, created_at) VALUES (?,?,?,?,?) "
                       "ON CONFLICT(run_id, source) DO UPDATE SET value=excluded.value, note=excluded.note, "
                       "created_at=excluded.created_at", (run_id, source, value, note, time.time()))

    def labels(self, run_id: str) -> dict[str, str]:
        with self.connect() as db:
            return {r["source"]: r["value"] for r in db.execute(
                "SELECT source, value FROM run_labels WHERE run_id=?", (run_id,))}

    def set_run_status(self, run_id: str, status: str, *, intent: str | None = None,
                       taught_status: str | None = None) -> None:
        with self.connect() as db:
            db.execute("UPDATE runs SET status=?, intent=COALESCE(?, intent), taught_status=? WHERE id=?",
                       (status, intent, taught_status, run_id))

    def exclude_run(self, run_id: str) -> None:
        """"Don't learn from this run": its recipe and lessons go, and it is never relearned."""
        self.replace_learned(run_id, [])
        with self.connect() as db:
            db.execute("UPDATE runs SET excluded=1 WHERE id=?", (run_id,))
        for gid in self.groups.remove_attempt(run_id):      # it stops counting as evidence too
            self.groups.drop_contrast(gid)

    # ── recipes and lessons ────────────────────────────────────────────────────────────────────────────────

    def replace_learned(self, run_id: str, items: list[dict[str, Any]]) -> list[int]:
        """Replace a run's recipe / lesson items. ``items``: kind, text, paths, vector."""
        with self.connect() as db:
            run = db.execute("SELECT project_id, created_at FROM runs WHERE id=?", (run_id,)).fetchone()
            if run is None:
                return []
            old = [r[0] for r in db.execute("SELECT id FROM items WHERE run_id=?", (run_id,))]
            if self.has_fts and old:
                db.executemany("DELETE FROM items_fts WHERE item_id=?", [(str(i),) for i in old])
            db.execute("DELETE FROM items WHERE run_id=?", (run_id,))
            ids = []
            for n, it in enumerate(items):
                cur = db.execute(
                    "INSERT INTO items (project_id, kind, category, key, text, cwd, command, created_at, run_id, "
                    "paths, vector) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run["project_id"], it["kind"], it["kind"], f"{it['kind']}|{run_id}|{n}", it["text"], ".", "",
                     run["created_at"], run_id, json.dumps(it.get("paths") or []),
                     pack(it["vector"]) if it.get("vector") else None))
                ids.append(cur.lastrowid)
                if self.has_fts:
                    db.execute("INSERT INTO items_fts (item_id, text) VALUES (?,?)",
                               (str(cur.lastrowid), it.get("search_text") or it["text"]))
        return ids

    def learned(self, project_id: str, *, as_of: float | None = None, exclude_session: str | None = None,
                include_hidden: bool = False) -> list[Item]:
        """Recipe and lesson items of the project, with usage counts."""
        cond, args = "", [project_id]
        if as_of is not None:
            cond += " AND r.created_at < ?"
            args.append(as_of)
        if exclude_session:
            cond += " AND r.session_id != ?"
            args.append(exclude_session)
        with self.connect() as db:
            rows = db.execute(
                "SELECT i.*, r.status AS run_status, "
                "(SELECT COUNT(*) FROM usage u WHERE u.item_id=i.id AND u.outcome IS NOT NULL) AS uses, "
                "(SELECT COUNT(*) FROM usage u WHERE u.item_id=i.id AND u.outcome='failure') AS use_failures "
                "FROM items i JOIN runs r ON r.id=i.run_id WHERE i.project_id=? AND r.excluded=0"
                + ("" if include_hidden else " AND i.hidden=0") + cond, args).fetchall()
        return [Item(id=r["id"], project_id=r["project_id"], kind=r["kind"], category=r["category"], key=r["key"],
                     text=r["text"], cwd=r["cwd"], command=r["command"], run_id=r["run_id"],
                     paths=json.loads(r["paths"] or "[]"), vector=unpack(r["vector"]), uses=r["uses"],
                     use_failures=r["use_failures"], last_seen=r["created_at"]) for r in rows]

    def item(self, item_id: int) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT id, project_id, kind, text, run_id, paths FROM items WHERE id=?",
                             (item_id,)).fetchone()
        return dict(row) if row else None

    def bm25(self, project_id: str, query: str, limit: int = 40) -> dict[int, float]:
        """Lexical scores in [0, 1] for the project's recipe and lesson items."""
        if not self.has_fts:
            return {}
        words = [w for w in "".join(ch if ch.isalnum() else " " for ch in query.lower()).split() if len(w) > 2]
        if not words:
            return {}
        match = " OR ".join(f'"{w}"' for w in words[:24])
        with self.connect() as db:
            try:
                rows = db.execute(
                    "SELECT f.item_id, bm25(items_fts) AS s FROM items_fts f JOIN items i ON i.id=CAST(f.item_id AS "
                    "INTEGER) WHERE items_fts MATCH ? AND i.project_id=? ORDER BY s LIMIT ?",
                    (match, project_id, limit)).fetchall()
            except sqlite3.OperationalError:
                return {}
        if not rows:
            return {}
        best = min(r["s"] for r in rows)     # bm25 is negative; lower is better
        return {int(r["item_id"]): (r["s"] / best if best else 0.0) for r in rows}

    # ── usage ──────────────────────────────────────────────────────────────────────────────────────────────

    def record_usage(self, item_ids: list[int], session_id: str) -> None:
        if self.read_only or not item_ids:
            return
        with self.connect() as db:
            db.executemany("INSERT OR IGNORE INTO usage (item_id, session_id, created_at) VALUES (?,?,?)",
                           [(i, session_id, time.time()) for i in item_ids])

    def record_outcome(self, session_id: str, outcome: str) -> int:
        with self.connect() as db:
            return db.execute("UPDATE usage SET outcome=? WHERE session_id=?", (outcome, session_id)).rowcount

    def record_served(self, session_id: str, kind: str, item_ids: list[int], tokens: int) -> None:
        if self.read_only:
            return
        with self.connect() as db:
            db.execute("INSERT INTO served (session_id, kind, item_ids, tokens, created_at) VALUES (?,?,?,?,?)",
                       (session_id, kind, json.dumps(item_ids), tokens, time.time()))

    def served(self, session_id: str | None = None) -> list[dict]:
        with self.connect() as db:
            q = "SELECT * FROM served" + (" WHERE session_id=?" if session_id else "") + " ORDER BY created_at"
            return [dict(r) for r in db.execute(q, (session_id,) if session_id else ())]


def _run_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["data"] = json.loads(d.get("data") or "{}")
    return d
