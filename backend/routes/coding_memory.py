"""API for coding memory (``backend/coding_memory``): what Otto learned per project, feedback, and removal.

Readable with coding memory off, so what was saved stays visible and removable after turning it off. The
``/benchmark/*`` endpoints work only in a benchmark backend (``OTTO_CODING_MEMORY_SERVE_DB`` or
``OTTO_CODING_MEMORY_MODE=live`` set).
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Body, HTTPException

from backend import attempt_groups
from backend.coding_memory import retrieve, service

router = APIRouter(prefix="/api/coding-memory", tags=["coding-memory"])


def _item_dict(it: Any, root: str) -> dict[str, Any]:
    d = asdict(it)
    d.pop("vector", None)
    if it.kind in ("command", "fix"):
        d["shown"] = retrieve.usable(it, root)
    else:
        d["shown"] = not retrieve.retired(it) and (it.kind != "recipe" or retrieve.recipe_still_fits(it, root))
    return d


def _contrast_dict(c: Any) -> dict[str, Any]:
    d = asdict(c)
    d.pop("vec", None)
    d["shown"] = c.strength >= attempt_groups.MIN_STRENGTH and not attempt_groups.retired(c)
    return d


@router.post("/contrasts/{contrast_id}/hide")
async def hide_contrast(contrast_id: str) -> dict[str, Any]:
    await asyncio.to_thread(service.get_store().groups.hide_contrast, contrast_id)
    return {"ok": True}


@router.get("/projects")
async def projects() -> dict[str, Any]:
    st = service.get_store()
    return {"enabled": service.config().enabled, "projects": await asyncio.to_thread(st.projects)}


@router.get("/projects/{project_id}")
async def project(project_id: str) -> dict[str, Any]:
    """The project's items (with whether each would be used now), its runs, and its brief as the agent sees it."""
    st = service.get_store()

    def _load() -> dict[str, Any] | None:
        proj = st.project(project_id)
        if proj is None:
            return None
        root = proj["root"]
        items = st.items(project_id)
        runs = st.runs_for_project(project_id)
        for r in runs:
            r["labels"] = st.labels(r["id"])
        return {
            "project": proj,
            "items": [_item_dict(it, root) for it in items],
            "learned": [_item_dict(it, root) for it in st.learned(project_id)],
            "runs": runs,
            "brief": retrieve.brief(items, root, max_tokens=service.config().max_brief_tokens),
            "contrasts": [_contrast_dict(c) for c in st.groups.contrasts(project_id)],
        }

    data = await asyncio.to_thread(_load)
    if data is None:
        raise HTTPException(404, "unknown project")
    return data


@router.get("/by-path")
async def by_path(path: str) -> dict[str, Any]:
    """The project id for a mapped folder (the Code tab asks with its folder)."""
    proj = await asyncio.to_thread(service.identify, path)
    known = await asyncio.to_thread(service.get_store().project, proj.id)
    return {"project_id": proj.id, "known": known is not None}


@router.post("/items/{item_id}/hide")
async def hide(item_id: int) -> dict[str, Any]:
    await asyncio.to_thread(service.get_store().hide, item_id)
    return {"ok": True}


@router.post("/runs/{run_id}/exclude")
async def exclude_run(run_id: str) -> dict[str, Any]:
    """Don't learn from this run."""
    await asyncio.to_thread(service.get_store().exclude_run, run_id)
    return {"ok": True}


@router.delete("/projects/{project_id}")
async def forget(project_id: str) -> dict[str, Any]:
    await asyncio.to_thread(service.get_store().forget_project, project_id)
    return {"ok": True}


@router.get("/sessions/{session_id}")
async def session_state(session_id: str) -> dict[str, Any]:
    return await asyncio.to_thread(service.session_state, session_id)


@router.post("/sessions/{session_id}/feedback")
async def feedback(session_id: str, body: dict = Body(...)) -> dict[str, Any]:
    """Thumbs on the session's latest coding run (or the turn at ``user_index``). ``worked``: bool."""
    worked = body.get("worked")
    if not isinstance(worked, bool):
        raise HTTPException(400, "worked must be true or false")
    idx = body.get("user_index")
    updated = await service.label_session(session_id, "success" if worked else "failure",
                                          user_index=idx if isinstance(idx, int) else None,
                                          note=str(body.get("note") or "")[:500] or None)
    return {"updated": updated}


@router.get("/benchmark")
async def benchmark_status() -> dict[str, Any]:
    """What coding memory this backend serves (``mode``: off | snapshot | live), so a benchmark run can check before
    its first task."""
    try:
        rt = service.runtime()
    except ValueError as exc:
        return {"serving": False, "mode": "error", "error": str(exc), "snapshot": None, "recipes": False}
    serving = rt.mode == "benchmark"
    return {"serving": serving, "mode": ("live" if rt.live else "snapshot") if serving else "off",
            "snapshot": str(rt.path) if serving and rt.path else None, "recipes": serving and rt.serve_recipes}


@router.post("/benchmark/write-db")
async def benchmark_write_db(body: dict = Body(...)) -> dict[str, Any]:
    """Live benchmark only: the run's own store. Reopened as it is when the run resumes."""
    try:
        return await asyncio.to_thread(service.set_write_path, str(body["path"]))
    except KeyError as exc:
        raise HTTPException(400, f"missing {exc}") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc


@router.get("/benchmark/ingested")
async def benchmark_ingested() -> dict[str, Any]:
    """Live benchmark only: the tasks already learned from (a resumed run catches up the others)."""
    rt = service.runtime()
    if not rt.live or rt.path is None:
        raise HTTPException(403, "not a live benchmark backend with a write store set")
    return {"tasks": service.ingested_tasks(service.serve_store(rt))}


@router.post("/benchmark/ingest")
async def benchmark_ingest(body: dict = Body(...)) -> dict[str, Any]:
    """Live benchmark only: learn from a finished task so the tasks after it can use it."""
    try:
        return await service.ingest(str(body["session_id"]), task_id=str(body["task_id"]),
                                    project_key=str(body["project_key"]), root=str(body["root"]),
                                    task_text=body.get("task_text"))
    except KeyError as exc:
        raise HTTPException(400, f"missing {exc}") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, f"session files not found: {exc}") from exc


@router.post("/benchmark/project")
async def benchmark_project(body: dict = Body(...)) -> dict[str, Any]:
    """Benchmark backend only: before a task starts, say which repository its folder is, its time, and its id."""
    try:
        return service.set_benchmark_project(str(body["host_path"]), str(body["project_key"]),
                                             as_of=body.get("as_of"), exclude_session=body.get("exclude_session"))
    except KeyError as exc:
        raise HTTPException(400, f"missing {exc}") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
