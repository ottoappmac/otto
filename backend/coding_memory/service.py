"""Entry points for the rest of Otto. Nothing else in Otto imports the other coding_memory modules.

Modes:

- ``off``: ``coding_memory.enabled`` is false. Nothing is saved or served.
- ``app``: the app's own ``coding_memory.db``, learned from and served to ``coding-agent``.
- ``benchmark``, two kinds, set by the environment of the isolated benchmark backend:
  - snapshot: ``OTTO_CODING_MEMORY_SERVE_DB`` names a read-only snapshot, served to the SWE-bench agent too. Nothing
    is saved. Each task's folder is told its project key, its time and its own id (``set_benchmark_project``), so it
    sees only runs of the same repository from before it, never its own.
  - live: ``OTTO_CODING_MEMORY_MODE=live``. The run's own store (``set_write_path``, a file in the run folder) is
    read and written: after each task the runner calls ``ingest``, and the tasks that start after that see it. The
    file outlives the backend, so a stopped run picks up where it was. Labels are Otto's own (a test or typecheck
    passed after the last edit); the benchmark's hidden tests are never used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend import agent_trace, attempt_groups
from backend.coding_memory import enrich, extract, labels, retrieve, trace
from backend.coding_memory.project import Project, identify
from backend.coding_memory.store import CodingMemoryStore

logger = logging.getLogger(__name__)

# Agents whose runs are learned from and who get the brief. ``swebench-coding-agent`` only in benchmark mode: one
# instance must never carry anything into the next through the app's store.
CODING_AGENTS = frozenset({"coding-agent"})
BENCHMARK_AGENTS = frozenset({"coding-agent", "swebench-coding-agent"})
DB_NAME = "coding_memory.db"
ENV_SERVE = "OTTO_CODING_MEMORY_SERVE_DB"
ENV_FLOOR = "OTTO_CODING_MEMORY_FLOOR"
ENV_RECIPES = "OTTO_CODING_MEMORY_RECIPES"      # "0": brief only (an arm of the A/B)
ENV_MODE = "OTTO_CODING_MEMORY_MODE"            # "live": learn during the benchmark run itself

_stores: dict[tuple[str, bool], CodingMemoryStore] = {}
_bench_projects: dict[str, dict[str, Any]] = {}
_live: dict[str, Path] = {}
_embedder: Any = None


@dataclass(frozen=True)
class Runtime:
    mode: str                       # off | app | benchmark
    path: Path | None
    agents: frozenset[str]
    inject_brief: bool
    serve_recipes: bool
    max_brief_tokens: int
    max_recall_tokens: int
    floor: float
    enrich_with_llm: bool
    max_items: int
    live: bool = False              # benchmark: the run's own store, read and written


def config() -> Any:
    from backend.config import AppConfig, CodingMemoryConfig
    try:
        return AppConfig.load().coding_memory
    except Exception:  # noqa: BLE001
        return CodingMemoryConfig()


def live_mode() -> bool:
    return (os.environ.get(ENV_MODE) or "").strip().lower() == "live"


def is_benchmark() -> bool:
    return bool(os.environ.get(ENV_SERVE)) or live_mode()


def runtime() -> Runtime:
    cfg = config()
    serve = os.environ.get(ENV_SERVE)
    floor = os.environ.get(ENV_FLOOR)
    if live_mode():
        if serve:
            raise ValueError(f"{ENV_MODE}=live and {ENV_SERVE} are two different arms; set one")
        return Runtime("benchmark", _live.get("path"), BENCHMARK_AGENTS, True, os.environ.get(ENV_RECIPES, "1") != "0",
                       cfg.max_brief_tokens, cfg.max_recall_tokens, float(floor) if floor else cfg.similarity_floor,
                       False, 0, live=True)
    if serve:
        return Runtime("benchmark", Path(serve), BENCHMARK_AGENTS, True, os.environ.get(ENV_RECIPES, "1") != "0",
                       cfg.max_brief_tokens, cfg.max_recall_tokens, float(floor) if floor else cfg.similarity_floor,
                       False, 0)
    if not cfg.enabled:
        return Runtime("off", None, frozenset(), False, False, cfg.max_brief_tokens, cfg.max_recall_tokens,
                       cfg.similarity_floor, False, 0)
    from backend.config import get_app_data_dir
    return Runtime("app", get_app_data_dir() / DB_NAME, CODING_AGENTS, cfg.inject_brief, cfg.serve_recipes,
                   cfg.max_brief_tokens, cfg.max_recall_tokens, cfg.similarity_floor, cfg.enrich_with_llm,
                   cfg.max_items_per_project)


def get_store(path: Path | None = None, *, read_only: bool = False) -> CodingMemoryStore:
    """The app's store by default (created on first use, also when memory is off, so the UI can show and remove
    what was saved)."""
    if path is None:
        from backend.config import get_app_data_dir
        path = get_app_data_dir() / DB_NAME
    key = (str(path), read_only)
    if key not in _stores:
        _stores[key] = CodingMemoryStore(path, read_only=read_only)
    return _stores[key]


def serve_store(rt: Runtime) -> CodingMemoryStore | None:
    if rt.mode == "off" or rt.path is None:
        return None
    return get_store(rt.path, read_only=rt.mode == "benchmark" and not rt.live)


def get_embedder(st: CodingMemoryStore | None = None) -> Any:
    """The configured embedder, or the one a snapshot was built with (its vectors only compare with their own)."""
    global _embedder
    if _embedder is None:
        from backend.procedural_memory.embed import default_embedder
        _embedder = default_embedder((st.get_meta("embedder") if st is not None else None) or None)
    return _embedder


def set_embedder(e: Any) -> None:
    """Tests and benchmarks."""
    global _embedder
    _embedder = e


# ── project of a folder (benchmark overrides) ───────────────────────────────────────────────────────────────

def set_benchmark_project(host_path: str, project_key: str, *, as_of: float | None,
                          exclude_session: str | None) -> dict[str, Any]:
    """Benchmark only: the folder is ``project_key`` (e.g. ``django/django``); serve only what was learned before
    ``as_of`` and never from ``exclude_session`` (the task's own id)."""
    if not is_benchmark():
        raise PermissionError("only a benchmark backend takes project overrides")
    key = str(Path(host_path).expanduser().resolve())
    _bench_projects[key] = {"key": project_key, "as_of": as_of, "exclude": exclude_session}
    return {"project_id": project_from_key(project_key, key).id}


def project_from_key(project_key: str, root: str) -> Project:
    pid = hashlib.sha1(project_key.encode()).hexdigest()[:16]
    return Project(id=pid, root=root, remote=project_key, name=project_key.rsplit("/", 1)[-1])


def _resolve(host_path: str) -> tuple[Project, float | None, str | None]:
    key = str(Path(host_path).expanduser().resolve())
    o = _bench_projects.get(key)
    if o:
        return project_from_key(o["key"], key), o["as_of"], o["exclude"]
    return identify(host_path), None, None


# ── live benchmark memory ──────────────────────────────────────────────────────────────────────────────────

def set_write_path(path: str | Path) -> dict[str, Any]:
    """Live benchmark only: the run's store (``out/<run>/memory/coding.db``). An existing file is reopened as it is,
    so a stopped run resumes with everything its finished tasks taught."""
    if not live_mode():
        raise PermissionError(f"the write store can only be set in a live benchmark backend ({ENV_MODE}=live)")
    p = Path(path).expanduser().resolve()
    from backend.config import get_app_data_dir
    if str(p).startswith(str(get_app_data_dir().resolve())):
        raise PermissionError("a benchmark store must not live in Otto's data folder")
    p.parent.mkdir(parents=True, exist_ok=True)
    _live["path"] = p
    st = get_store(p)
    name = get_embedder(st).name                          # a resumed run keeps the embedder it started with
    if not st.get_meta("embedder"):
        st.set_meta("embedder", name)
    return {"path": str(p), "tasks": len(ingested_tasks(st)), "runs": sum(pr.get("runs", 0) for pr in st.projects())}


def ingested_tasks(st: CodingMemoryStore) -> list[str]:
    return [k.split(":", 1)[1] for k in st.meta_keys("ingested:")]


async def ingest(session_id: str, *, task_id: str, project_key: str, root: str, task_text: str | None = None,
                 st: CodingMemoryStore | None = None, rt: Runtime | None = None) -> dict[str, Any]:
    """Live benchmark: learn from a finished task, so the tasks that start after it can use it. Safe to call again
    (a resumed run catches up tasks that finished but were not saved). Stored under ``task_id``, the id the task is
    excluded by."""
    rt = rt or runtime()
    if st is None:
        if not rt.live or rt.path is None:
            raise PermissionError("ingest needs a live benchmark backend with a write store set")
        st = serve_store(rt)
    rows, meta = await asyncio.to_thread(_session_files, session_id)
    meta = {**meta, "agent_name": meta.get("agent_name") or "swebench-coding-agent"}
    project = project_from_key(project_key, root)
    res = await asyncio.to_thread(save_rows, rows, meta, session_id=task_id, st=st, agents=BENCHMARK_AGENTS,
                                  project=project)
    out = []
    for rid in res["runs"]:
        if task_text:
            st.set_task_text(rid, task_text)
        # The task is over and nothing undid the change: that is what "kept" means in the app.
        if st.labels(rid).get("user") != "failure":
            st.add_label(rid, "kept", "success")
        out.append({"run": rid, "status": await reconsider(rid, st=st, rt=rt)})
    st.set_meta(f"ingested:{task_id}", json.dumps({"session_id": session_id, "runs": out}))
    return {"task_id": task_id, "sightings": res["sightings"], "runs": out}


# ── saving ──────────────────────────────────────────────────────────────────────────────────────────────────

def _host_path(meta: dict) -> str | None:
    ws = meta.get("workspace")
    if not isinstance(ws, dict) or not ws.get("grant_id"):
        return None
    path = ws.get("host_path")
    return str(path) if path else None


def coding_runs(rows: list[dict], session_id: str, direct_agent: str | None,
                agents: frozenset[str] = CODING_AGENTS) -> list[tuple[agent_trace.Run, int | None]]:
    """The session's coding-agent runs, one per turn, each with the index of the user message that started it
    (the same index the Code tab's checkpoints keep)."""
    if direct_agent in agents:
        out, chunk, u, task = [], [], -1, ""
        for row in rows + [{"type": "user", "content": None}]:
            if row.get("type") == "user":
                if chunk and u >= 0:
                    for run in agent_trace.split_runs(chunk, session_id, agents=agents, direct_agent=direct_agent):
                        run.subagent_tag = f"{direct_agent} @{u}"
                        run.task_text = agent_trace.instruction(task)
                        out.append((run, u))
                u, chunk, task = u + 1, [], agent_trace.row_text(row.get("content"))
            else:
                chunk.append(row)
        return out
    users, at = 0, {}
    counters: dict[str, int] = {}
    for row in rows:
        meta = agent_trace.row_meta(row)
        if row.get("type") == "user":
            users += 1
        elif row.get("type") == "tool_call" and row.get("content") == "task" and not meta.get("subagent"):
            agent = str((meta.get("args") or {}).get("subagent_type") or "")
            counters[agent] = counters.get(agent, 0) + 1
            at[f"{agent} #{counters[agent]}"] = users - 1
    runs = agent_trace.split_runs(rows, session_id, agents=agents, direct_agent=direct_agent)
    return [(r, at.get(r.subagent_tag)) for r in runs]


def run_id(session_id: str, tag: str) -> str:
    return hashlib.sha1(f"{session_id}|{tag}".encode()).hexdigest()[:16]


def save_rows(rows: list[dict], meta: dict, *, session_id: str, st: CodingMemoryStore, max_items: int = 0,
              agents: frozenset[str] = CODING_AGENTS, project: Project | None = None,
              seen_at: float | None = None, attempt: str | None = None) -> dict[str, Any]:
    """Record what the session's coding-agent runs show about its project: command facts, and one run record per
    turn with the labels its trace gives. Safe to call again. Returns the new sightings and the run ids. ``attempt``
    tells apart several attempts at the same benchmark task (one per run folder), which share a session id."""
    host = _host_path(meta)
    if project is None:
        if not host or not Path(host).is_dir():
            return {"sightings": 0, "runs": []}
        project = identify(host)
    pairs = coding_runs(rows, session_id, meta.get("agent_name"), agents)
    if not pairs:
        return {"sightings": 0, "runs": []}
    parsed = [(run, u, trace.parse(run)) for run, u in pairs]
    found = [f for _, _, crun in parsed for f in extract.facts(crun, project.root)]
    new = st.record(project, session_id, found, seen_at=seen_at) if found else 0
    if max_items:
        st.prune(project.id, max_items)
    ids: list[str] = []
    turn_of: dict[str, int | None] = {}
    for run, u, crun in parsed:
        data = extract.recipe(crun, project.root)
        if data is None:
            continue
        tag = f"{run.subagent_tag} #{attempt}" if attempt else run.subagent_tag
        rid = run_id(session_id, tag)
        st.upsert_run(project, run_id=rid, session_id=session_id, tag=tag, user_index=u,
                      task_text=run.task_text, data=data, created_at=seen_at)
        if crun.verified():
            st.add_label(rid, "verified", "success")
        if crun.committed and "user" not in st.labels(rid):
            st.add_label(rid, "user", "success", note="committed")
        ids.append(rid)
        turn_of[rid] = u
    # A run was kept when the user moved on to a later turn without undoing it.
    latest = max((u for _, u, _ in parsed if u is not None), default=None)
    for rid in ids:
        u = turn_of[rid]
        if latest is not None and u is not None and u < latest and st.labels(rid).get("user") != "failure":
            st.add_label(rid, "kept", "success")
    return {"sightings": new, "runs": ids}


async def reconsider(run_id_: str, *, st: CodingMemoryStore, rt: Runtime, llm: Any = None) -> str:
    """Bring a run's recipe and lessons in line with its labels, then its place among attempts at the same task.
    Returns the run's status."""
    status = await _reconsider(run_id_, st=st, rt=rt, llm=llm)
    try:
        await sync_attempt(run_id_, st=st)
    except Exception:  # noqa: BLE001 — contrasts are extra; a failure here never loses the run
        logger.warning("[codemem] run %s: attempt groups not updated", run_id_, exc_info=True)
    return status


async def _reconsider(run_id_: str, *, st: CodingMemoryStore, rt: Runtime, llm: Any = None) -> str:
    run = st.run(run_id_)
    if run is None or run["excluded"]:
        return "excluded"
    decision = labels.decide(st.labels(run_id_))
    if decision.status == run.get("taught_status"):
        return decision.status
    if not (decision.teaches_recipe or decision.teaches_lessons):
        st.replace_learned(run_id_, [])
        st.set_run_status(run_id_, decision.status, taught_status=decision.status)
        return decision.status
    outcome = "success" if decision.teaches_recipe else "failure"
    if llm is None and rt.enrich_with_llm:
        llm = await enrich.default_llm()
    notes = await enrich.enrich(run["task_text"], run["data"], outcome, llm)
    items: list[dict[str, Any]] = []
    paths = run["data"].get("files") or []
    if decision.teaches_recipe:
        text = extract.render_recipe(notes["intent"], run["data"])
        items.append({"kind": "recipe", "text": text, "paths": paths, "embed": notes["intent"],
                      "search_text": f"{notes['intent']} {' '.join(paths)}"})
    for les in notes["lessons"]:
        if extract._safe(les):
            items.append({"kind": "lesson", "text": les, "paths": paths, "embed": les,
                          "search_text": f"{les} {' '.join(paths)}"})
    if items:
        try:
            vecs = await get_embedder().embed([it["embed"] for it in items])
        except Exception:  # noqa: BLE001
            logger.warning("[codemem] no embedder; run %s saved without recall vectors", run_id_, exc_info=True)
            vecs = [[] for _ in items]
        for it, v in zip(items, vecs):
            it["vector"] = v
    st.replace_learned(run_id_, items)
    st.set_run_status(run_id_, decision.status, intent=notes["intent"], taught_status=decision.status)
    return decision.status


# ── attempts and contrasts (backend/attempt_groups.py) ──────────────────────────────────────────────────────

def describe(feature: str) -> str | None:
    """A coding feature as a "worked" / "did not work" line."""
    kind, _, val = feature.partition(":")
    return {"file": f"changed `{val}`", "dir": f"changed files under `{val}/`",
            "check": f"checked with `{val}` after the last edit",
            "nocheck": "stopped without a passing test, typecheck, lint or build after the last edit",
            "error": f"ran `{val}`, which could not run here"}.get(kind)


def attempt_features(data: dict) -> tuple[list[str], list[str]]:
    """A run's features (what it touched and how it checked) and its steps in order."""
    files = data.get("files") or []
    feats = [f"file:{f}" for f in files]
    feats += sorted({f"dir:{f.split('/', 1)[0]}" for f in files if "/" in f})
    verify = data.get("verify") or []
    feats += [f"check:{v}" for v in verify] or ["nocheck"]
    errors = [m.group(1) for line in data.get("failures") or [] if (m := re.match(r"`([^`]+)`", line))]
    feats += [f"error:{e}" for e in errors]
    steps = [f"edit {f}" for f in files] + [f"run {e} (could not run)" for e in errors] + [f"check {v}" for v in verify]
    return sorted(set(feats), key=feats.index), steps


def _outcome(lab: dict[str, str]) -> tuple[str | None, float]:
    d = labels.decide(lab)
    if d.status == "admitted":
        return "success", attempt_groups.WEIGHTS.get(d.source or "", 0.5)
    if d.status == "failure":
        return "failure", attempt_groups.WEIGHTS.get(d.source or "", 1.0)
    return None, 0.0


async def sync_attempt(run_id_: str, *, st: CodingMemoryStore) -> list[str]:
    """Record the run as an attempt and update the groups it is in (retries in its session, the same task, similar
    changes elsewhere in the project). Returns the contrasts now stored for those groups."""
    if st.read_only:
        return []
    run = st.run(run_id_)
    if run is None or run["excluded"]:
        for gid in st.groups.remove_attempt(run_id_):
            st.groups.drop_contrast(gid)
        return []
    outcome, weight = _outcome(st.labels(run_id_))
    feats, steps = attempt_features(run["data"])
    intent = (run.get("intent") or agent_trace.instruction(run["task_text"]) or "").strip()[:300]
    bench = run["tag"].startswith("swebench-coding-agent")
    task_key = f"task:{run['session_id']}" if bench else attempt_groups.task_key_for(run["task_text"])
    vec: list[float] = []
    prev = st.groups.attempts([run_id_])
    if intent and not (prev and prev[0].intent == intent and prev[0].vec):
        try:
            vec = (await get_embedder(st).embed([intent]))[0]
        except Exception:  # noqa: BLE001
            vec = []
    att = attempt_groups.Attempt(id=run_id_, scope=run["project_id"], session_id=run["session_id"],
                                 turn=run.get("user_index") or 0, outcome=outcome, weight=weight, features=feats,
                                 steps=steps, task_key=task_key, intent=intent, vec=vec, created_at=run["created_at"])

    async def embed(texts: list[str]) -> list[list[float]]:
        return await get_embedder(st).embed(texts)

    return await attempt_groups.update(st.groups, att, describe=describe, embed=embed)


def _contrast_for(st: CodingMemoryStore, project_id: str, qvec: list[float], paths: list[str], *, floor: float,
                  as_of: float | None, exclude: str | None) -> attempt_groups.Contrast | None:
    feats = {f"file:{p}" for p in paths} | {f"dir:{p.split('/', 1)[0]}" for p in paths if "/" in p}
    return attempt_groups.pick(st.groups.contrasts(project_id), qvec, features=feats, floor=floor,
                               exclude_session=exclude, exclude_task_key=f"task:{exclude}" if exclude else None,
                               as_of=as_of)


def _session_files(session_id: str) -> tuple[list[dict], dict]:
    from backend.config import get_app_data_dir
    d = get_app_data_dir() / "sessions"
    rows = agent_trace.load_rows((d / f"{session_id}.messages.json").read_text(encoding="utf-8"))
    try:
        meta = json.loads((d / f"{session_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return rows, meta


async def save_session(session_id: str) -> int:
    """Called when a run ends. Does nothing unless coding memory is on in the app."""
    rt = runtime()
    if rt.mode != "app":
        return 0
    st = serve_store(rt)
    rows, meta = await asyncio.to_thread(_session_files, session_id)
    res = await asyncio.to_thread(save_rows, rows, meta, session_id=session_id, st=st, max_items=rt.max_items)
    for rid in res["runs"]:
        await reconsider(rid, st=st, rt=rt)
    if res["sightings"]:
        logger.info("[codemem] session %s: %d new sighting(s), %d run(s)", session_id, res["sightings"],
                    len(res["runs"]))
    return res["sightings"]


# ── user labels ─────────────────────────────────────────────────────────────────────────────────────────────

async def label_session(session_id: str, value: str, *, user_index: int | None = None, note: str | None = None,
                        st: CodingMemoryStore | None = None, rt: Runtime | None = None) -> list[str]:
    """A user label on the session's run for the turn starting at ``user_index`` (the latest run when None)."""
    if value not in labels.VALUES:
        raise ValueError(f"label must be one of {labels.VALUES}")
    rt = rt or runtime()
    st = st or serve_store(rt) or get_store()
    runs = st.runs_for_session(session_id)
    if user_index is not None:
        runs = [r for r in runs if r["user_index"] == user_index]
    elif runs:
        runs = [runs[-1]]
    for r in runs:
        st.add_label(r["id"], "user", value, note)
        if value == "failure":
            st.add_label(r["id"], "kept", "failure")
        await reconsider(r["id"], st=st, rt=rt)
    st.record_outcome(session_id, value)
    st.groups.record_outcome(session_id, value)
    return [r["id"] for r in runs]


async def on_revert(session_id: str, turn: int | None) -> list[str]:
    """A whole-turn revert or Undo all in the Code tab: that turn's run did not work."""
    rt = runtime()
    if rt.mode != "app":
        return []
    from backend.workspace_git import _load_state
    checkpoints = (_load_state(session_id) or {}).get("checkpoints") or []
    rec = next((c for c in reversed(checkpoints) if turn is None or c.get("turn") == turn), None)
    user_index = rec.get("user_index") if rec else None
    if user_index is None:
        return []
    return await label_session(session_id, "failure", user_index=user_index, note="reverted", rt=rt)


def session_state(session_id: str, st: CodingMemoryStore | None = None) -> dict[str, Any]:
    st = st or get_store()
    runs = st.runs_for_session(session_id)
    for r in runs:
        r["labels"] = st.labels(r["id"])
    return {"runs": runs, "served": st.served(session_id)}


# ── serving ─────────────────────────────────────────────────────────────────────────────────────────────────

def brief_for(host_path: str, agent: str | None, *, session_id: str | None = None,
              st: CodingMemoryStore | None = None, max_tokens: int | None = None) -> str:
    """The project brief for the mapped-project prompt block, or "" when there is nothing to say."""
    if st is None:
        rt = runtime()
        if agent not in rt.agents or not rt.inject_brief:
            return ""
        st, max_tokens = serve_store(rt), rt.max_brief_tokens
        if st is None:
            return ""
    elif agent not in CODING_AGENTS:
        return ""
    project, as_of, exclude = _resolve(host_path)
    items = st.items(project.id, as_of=as_of, exclude_session=exclude)
    text = retrieve.brief(items, project.root, max_tokens=max_tokens or 250)
    if text and session_id:
        commands, fixes = retrieve.select(items, project.root)
        st.record_served(session_id, "brief", [it.id for it in commands + fixes], len(text) // 4)
    return text


def recipes_served(agent: str | None) -> bool:
    rt = runtime()
    return agent in rt.agents and rt.serve_recipes


async def recall(host_path: str, task: str, paths: list[str] | None, *, session_id: str | None,
                 st: CodingMemoryStore | None = None, rt: Runtime | None = None) -> str:
    rt = rt or runtime()
    st = st or serve_store(rt)
    if st is None:
        return "Coding memory is off."
    project, as_of, exclude = _resolve(host_path)
    items = st.learned(project.id, as_of=as_of, exclude_session=exclude)
    if not items and not st.groups.contrasts(project.id):
        return retrieve.NOTHING
    query = task.strip() or " ".join(paths or [])
    try:
        qvec = (await get_embedder(st if rt.mode == "benchmark" else None).embed([query]))[0]
    except Exception:  # noqa: BLE001
        logger.warning("[codemem] no embedder for recall", exc_info=True)
        return retrieve.NOTHING
    rel = [p for p in (extract.project_path(x, project.root) for x in (paths or [])) if p]
    # Attempts at a similar task that worked and did not: first, inside the same budget.
    con = _contrast_for(st, project.id, qvec, rel, floor=rt.floor, as_of=as_of, exclude=exclude)
    con_text = con.text if con else ""
    budget = rt.max_recall_tokens - (len(con_text) // 4 if con_text else 0)
    res = retrieve.recall(items, query_vec=qvec, lexical=st.bm25(project.id, query), paths=rel, root=project.root,
                          floor=rt.floor, max_tokens=max(budget, 0))
    if con is not None and session_id:
        st.groups.record_usage(con.id, session_id)
        st.record_served(session_id, "contrast", [], len(con_text) // 4)
    if res.used and session_id:
        st.record_usage(res.used, session_id)
        st.record_served(session_id, "recall", res.used, len(res.text) // 4)
    if con is None:
        return res.text
    return con_text if res.text == retrieve.NOTHING else f"{con_text}\n\n{res.text}"


def detail(item_id: int, st: CodingMemoryStore | None = None) -> str:
    st = st or serve_store(runtime())
    it = st.item(item_id) if st else None
    if not it:
        return f"No item {item_id}."
    run = st.run(it["run_id"]) if it.get("run_id") else None
    extra = ""
    if run:
        d = run["data"]
        extra = ("\n- All files: " + ", ".join(d.get("files") or [])
                 + ("\n- Commands that could not run: " + "; ".join(d["failures"]) if d.get("failures") else ""))
    return it["text"] + extra
