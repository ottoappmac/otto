"""Build a read-only coding-memory snapshot from SWE-bench runs, for a memory-on benchmark arm.

Every instance's run goes in, keyed by repository (``django/django``) and stamped with the instance's
``created_at``. When the snapshot is served, each task is told its own time and id, so it only sees runs of the same
repository from issues filed before it, never its own run and never later fixes. Gold patches are never read.

Several ``--runs`` folders of the same tasks are several attempts at each task: they form ``task`` groups, and a
task some attempts solved and others did not gets a contrast (what the solving attempts did differently). A task is
never served its own group.

Labels come from the SWE-bench report (``resolved_ids`` → success, ``unresolved_ids`` → failure): resolved runs
teach recipes, both teach lessons (with ``--llm``). Without a report only command facts and fixes are learned.

    .venv/bin/python scripts/codemem/build_snapshot.py \
        --runs ../otto-swebench-runs/out/202610271735 \
        --dataset ../otto-swebench-runs/dataset/swe-bench_verified.jsonl \
        --report ../otto-swebench-runs/out/202610271735/otto.*.json \
        --out codemem-snap.db [--llm] [--embedder sentence-transformers/all-MiniLM-L6-v2]

Serve it to a benchmark backend with OTTO_CODING_MEMORY_SERVE_DB=codemem-snap.db.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.coding_memory import service  # noqa: E402
from backend.coding_memory.store import CodingMemoryStore  # noqa: E402

# Where the SWE-bench container sees the repository: commands are made relative to it.
CONTAINER_ROOT = "/testbed"


def load_dataset(dataset: Path) -> dict[str, tuple[float, str]]:
    """instance id → (created_at, problem statement). The problem statement, not the harness prompt around it, is
    what a recipe's intent is written from."""
    out = {}
    for line in dataset.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            ts = datetime.fromisoformat(d["created_at"].replace("Z", "+00:00")).timestamp()
            out[d["instance_id"]] = (ts, d.get("problem_statement") or "")
    return out


def outcomes(reports: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in reports:
        data = json.loads(r.read_text())
        for iid in data.get("unresolved_ids") or []:
            out.setdefault(iid, "failure")
        for iid in data.get("resolved_ids") or []:
            out[iid] = "success"
    return out


async def build(a: argparse.Namespace) -> dict:
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; pick a new path (snapshots are never edited in place)")
    instances = load_dataset(a.dataset)
    labels = outcomes(a.report)
    st = CodingMemoryStore(a.out)
    if a.embedder:
        from backend.procedural_memory.embed import default_embedder
        service.set_embedder(default_embedder(a.embedder))
    emb = service.get_embedder()
    st.set_meta("embedder", emb.name)
    st.set_meta("built_from", json.dumps([str(p) for p in a.runs]))
    rt = service.Runtime("app", a.out, service.BENCHMARK_AGENTS, True, True, 250, 600, 0.45, a.llm, 0)
    llm = None
    if a.llm:
        from backend.coding_memory.enrich import default_llm
        llm = await default_llm()
    stats = {"instances": 0, "skipped_no_time": 0, "runs": 0, "admitted": 0, "failure": 0}
    for d in a.runs:
        for f in sorted((d / "trajectories").glob("*.json")):
            if ".events" in f.name:
                continue
            data = json.loads(f.read_text())
            iid = data.get("instance_id") or f.stem
            if iid not in instances:
                stats["skipped_no_time"] += 1
                continue
            repo = iid.rsplit("-", 1)[0].replace("__", "/")
            project = service.project_from_key(repo, CONTAINER_ROOT)
            res = service.save_rows(data.get("messages") or [], {"agent_name": "swebench-coding-agent"},
                                    session_id=iid, st=st, agents=service.BENCHMARK_AGENTS, project=project,
                                    seen_at=instances[iid][0], attempt=d.name if len(a.runs) > 1 else None)
            stats["instances"] += 1
            for rid in res["runs"]:
                stats["runs"] += 1
                st.set_task_text(rid, instances[iid][1])
                if iid in labels:
                    st.add_label(rid, "benchmark", labels[iid])
                status = await service.reconsider(rid, st=st, rt=rt, llm=llm)
                if status in ("admitted", "failure"):
                    stats[status] += 1
    stats["projects"] = len(st.projects())
    groups = st.groups.groups()
    stats["groups"] = {k: sum(1 for g in groups if g["kind"] == k) for k in ("task", "retry", "intent")}
    stats["mixed_groups"] = sum(1 for g in groups if g["state"] == "mixed")
    stats["contrasts"] = len(st.groups.contrasts())
    st.set_meta("stats", json.dumps(stats))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--report", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--llm", action="store_true", help="write intents and lessons with the memory model")
    ap.add_argument("--embedder", help="embedding model name (default: Otto's configured one); hash-256 for tests")
    print(json.dumps(asyncio.run(build(ap.parse_args())), indent=2))


if __name__ == "__main__":
    main()
