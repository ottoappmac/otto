"""How often would contrasts (backend/attempt_groups.py) fire on real data? Read-only: every store is copied first.

Three sources:

- **Desktop store** (``procedures.db``): the real labelled runs, regrouped in a copy.
- **App sessions** (``sessions/*.messages.json``): coding-agent turns rebuilt into a scratch coding-memory store.
  Coding memory was off, so there are no revert or thumbs labels; the user's next message stands in for them
  (a proxy: "that didn't work / try again / still broken" = the turn failed, "works / thanks / perfect" = it worked).
- **MacArena run folders** (``out/<run>/memory/write.db`` + ``results.jsonl``): benchmark-labelled runs, several
  attempts per task when ``--runs`` > 1.

    .venv/bin/python scripts/codemem/contrast_survey.py [--sessions DIR] [--procedures DB] [--macarena RUN ...]
        [--embedder NAME | hash-256] [--out report.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import agent_trace, attempt_groups  # noqa: E402
from backend.coding_memory import service as cm  # noqa: E402
from backend.coding_memory.store import CodingMemoryStore  # noqa: E402
from backend.procedural_memory import service as pm  # noqa: E402
from backend.procedural_memory.store import ProcedureStore  # noqa: E402

APP = Path.home() / "Library/Application Support/Otto"
NEGATIVE = re.compile(r"\b(did ?n[o']?t work|does ?n[o']?t work|not working|still (?:broken|failing|wrong|not|the same)"
                      r"|try again|that broke|broke (?:it|the)|revert|undo (?:it|that)|is wrong|that'?s wrong"
                      r"|not what i|doesn'?t (?:run|build|compile|load)|same (?:error|issue|problem))\b", re.I)
POSITIVE = re.compile(r"\b(it works|that works|works now|worked|perfect|looks good|lgtm|great,? thanks|thank you"
                      r"|thanks)\b", re.I)


def copy_store(src: Path, dst_dir: Path) -> Path:
    dst = dst_dir / src.name
    for f in src.parent.glob(src.name + "*"):            # the db and its -wal / -shm, so nothing is lost
        shutil.copy2(f, dst_dir / f.name)
    return dst


def summarise(gs: attempt_groups.GroupStore, scopes: list[str] | None = None) -> dict:
    atts = gs.attempts()
    groups = gs.groups()
    cons = gs.contrasts()
    known = [a for a in atts if a.outcome]
    return {
        "attempts": len(atts),
        "attempts_with_outcome": {"success": sum(a.outcome == "success" for a in known),
                                  "failure": sum(a.outcome == "failure" for a in known)},
        "groups": {k: dict(Counter(g["state"] for g in groups if g["kind"] == k)) for k in ("retry", "task", "intent")},
        "contrasts": len(cons),
        "contrasts_servable": sum(1 for c in cons if c.strength >= attempt_groups.MIN_STRENGTH),
        "contrasts_strong": sum(1 for c in cons if c.strength >= attempt_groups.STRONG),
        "examples": [c.text[:400] for c in sorted(cons, key=lambda c: -c.strength)[:3]],
    }


async def desktop(db: Path, tmp: Path) -> dict:
    st = ProcedureStore(copy_store(db, tmp))
    eps = []
    with st.connect() as conn:
        eps = [r[0] for r in conn.execute("SELECT id FROM episodes ORDER BY created_at")]
    for eid in eps:
        await pm.sync_attempt(eid, st)
    return {"episodes": len(eps), **summarise(st.groups)}


def user_texts(rows: list[dict]) -> list[str]:
    return [agent_trace.row_text(r.get("content")) or "" for r in rows if r.get("type") == "user"]


async def app_sessions(sessions: Path, tmp: Path) -> dict:
    st = CodingMemoryStore(tmp / "coding_memory.db")
    rt = cm.Runtime("app", tmp / "coding_memory.db", cm.CODING_AGENTS, True, True, 250, 600, 0.45, False, 0)
    stats: Counter = Counter()
    agents: Counter = Counter()
    prompts: dict[str, set[str]] = defaultdict(set)
    for f in sorted(sessions.glob("*.messages.json")):
        sid = f.name[: -len(".messages.json")]
        if "." in sid:
            continue
        try:
            rows = agent_trace.load_rows(f.read_text())
            meta = json.loads((sessions / f"{sid}.json").read_text())
        except (OSError, ValueError):
            continue
        stats["sessions"] += 1
        agents[meta.get("agent_name") or "orchestrator"] += 1
        texts = user_texts(rows)
        for n, t in enumerate(texts):
            if n:
                stats["follow_up_messages"] += 1
                stats["follow_up_negative"] += bool(NEGATIVE.search(t))
                stats["follow_up_positive"] += bool(POSITIVE.search(t)) and not NEGATIVE.search(t)
            if (k := attempt_groups.task_key_for(t)):
                prompts[k].add(sid)
        host = cm._host_path(meta)
        if not host:
            continue
        stats["mapped_sessions"] += 1
        project = cm.project_from_key(host, host)
        res = cm.save_rows(rows, meta, session_id=sid, st=st, agents=cm.CODING_AGENTS, project=project)
        if not res["runs"]:
            continue
        stats["sessions_with_coding_changes"] += 1
        for rid in res["runs"]:
            stats["coding_turns_with_edits"] += 1
            run = st.run(rid)
            u = run.get("user_index")
            nxt = texts[u + 1] if u is not None and u + 1 < len(texts) else ""
            if nxt and NEGATIVE.search(nxt):
                st.add_label(rid, "user", "failure", note="proxy: next message")
                stats["turns_proxy_failure"] += 1
            elif nxt and POSITIVE.search(nxt):
                st.add_label(rid, "user", "success", note="proxy: next message")
                stats["turns_proxy_success"] += 1
            await cm.reconsider(rid, st=st, rt=rt)
    stats["prompts_repeated_across_sessions"] = sum(1 for s in prompts.values() if len(s) > 1)
    return {"counts": dict(stats), "agents": dict(agents.most_common(8)), **summarise(st.groups)}


async def macarena(run: Path, tmp: Path) -> dict:
    out: dict = {"run": run.name}
    res = run / "results.jsonl"
    if res.exists():
        by: dict[str, list[float]] = defaultdict(list)
        for line in res.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok" and r.get("score") is not None:
                    by[r["id"]].append(float(r["score"]))
        out["tasks"] = len(by)
        out["tasks_with_2plus_runs"] = sum(1 for v in by.values() if len(v) > 1)
        out["tasks_mixed_by_score"] = sum(1 for v in by.values() if len(v) > 1 and max(v) >= 1 and min(v) < 1)
    db = run / "memory" / "write.db"
    if db.exists():
        d = tmp / run.name
        d.mkdir()
        out.update(await desktop(db, d))
    return out


async def main_async(a: argparse.Namespace) -> dict:
    if a.embedder:
        from backend.procedural_memory.embed import default_embedder
        e = default_embedder(a.embedder)
        cm.set_embedder(e)
        pm.set_embedder(e)
    report: dict = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        if a.procedures and a.procedures.exists():
            d = tmp / "desktop"
            d.mkdir()
            report["desktop_store"] = await desktop(a.procedures, d)
        if a.sessions and a.sessions.exists():
            d = tmp / "app"
            d.mkdir()
            report["app_sessions"] = await app_sessions(a.sessions, d)
        report["macarena"] = []
        for r in a.macarena or []:
            d = tmp / "mac"
            d.mkdir(exist_ok=True)
            report["macarena"].append(await macarena(r, d))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, default=APP / "sessions")
    ap.add_argument("--procedures", type=Path, default=APP / "procedures.db")
    ap.add_argument("--macarena", type=Path, nargs="*", default=[])
    ap.add_argument("--embedder", help="embedding model (default: Otto's configured one); hash-256 for a quick run")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report = asyncio.run(main_async(a))
    text = json.dumps(report, indent=2)
    if a.out:
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
