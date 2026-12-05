"""Phase 4 (app): do coding sessions that got the brief or a recall do better than ones that did not?

Splits the app's coding-agent runs in mapped projects by what coding memory served the session (the store's
``served`` table), and compares:

- the first test command could not run (env or usage error);
- steps finding how to test before the first test command that ran;
- tool calls per run;
- runs the user reverted or marked as not working.

Sessions from before coding memory was turned on count as "none". Small samples say little: the report prints n.

    .venv/bin/python scripts/codemem/metrics.py [--sessions <dir>] [--db <coding_memory.db>]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import agent_trace  # noqa: E402
from backend.coding_memory import service  # noqa: E402
from backend.coding_memory.store import CodingMemoryStore  # noqa: E402
from survey import stats_for  # noqa: E402


def arm(served: list[dict]) -> str:
    kinds = {s["kind"] for s in served}
    return "brief+recall" if {"brief", "recall"} <= kinds else ("recall" if "recall" in kinds else
                                                                 ("brief" if "brief" in kinds else "none"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, default=Path.home() / "Library/Application Support/Otto/sessions")
    ap.add_argument("--db", type=Path, default=Path.home() / "Library/Application Support/Otto" / service.DB_NAME)
    a = ap.parse_args()
    st = CodingMemoryStore(a.db, read_only=True) if a.db.exists() else None
    groups: dict[str, list] = defaultdict(list)
    failed_by_user: dict[str, int] = defaultdict(int)
    for f in sorted(a.sessions.glob("*.messages.json")):
        sid = f.name[: -len(".messages.json")]
        if "." in sid:
            continue
        try:
            meta = json.loads((a.sessions / f"{sid}.json").read_text())
        except (OSError, ValueError):
            continue
        host = service._host_path(meta)
        if not host:
            continue
        rows = agent_trace.load_rows(f.read_text())
        name = arm(st.served(sid)) if st else "none"
        for run, _ in service.coding_runs(rows, sid, meta.get("agent_name")):
            groups[name].append(stats_for(run, source="app", project=host, run_id=sid))
        if st:
            failed_by_user[name] += sum(1 for r in st.runs_for_session(sid) if st.labels(r["id"]).get("user") == "failure")
    report = {}
    for name, rows in sorted(groups.items()):
        firsts = [r.first_test_outcome for r in rows if r.first_test_outcome]
        disc = [r.discovery_steps for r in rows if r.discovery_steps is not None]
        report[name] = {
            "runs": len(rows),
            "first_test_could_not_run": f"{sum(1 for x in firsts if x in ('env_error', 'usage_error'))}/{len(firsts)}",
            "discovery_steps_mean": round(statistics.mean(disc), 2) if disc else None,
            "calls_per_run_median": statistics.median([r.calls for r in rows]) if rows else None,
            "runs_marked_not_working": failed_by_user[name],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
