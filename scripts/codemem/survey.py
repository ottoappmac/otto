"""Phase 0 for coding memory: is there anything worth remembering per project?

Reads Otto app sessions (coding-agent runs in a mapped folder) and SWE-bench trajectories, and reports per run:

- steps spent finding how to run tests: config / README reads, and test commands that could not run, before the
  first test command that ran (the brief's upside);
- whether the first test command could not run (env or usage error);
- whether the working test command had been seen in an earlier run of the same project (do facts transfer?).

It also writes a sample of commands classified as env errors, for a hand check of ``trace.classify``.

    .venv/bin/python scripts/codemem/survey.py --swebench ../otto-swebench-runs/out/* --out codemem-phase0
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shlex
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import agent_trace  # noqa: E402
from backend.coding_memory import extract, trace  # noqa: E402

CONFIG_FILES = re.compile(r"(^|/)(pytest\.ini|tox\.ini|setup\.cfg|setup\.py|pyproject\.toml|package\.json|Makefile|"
                          r"noxfile\.py|conftest\.py|runtests\.py|README[^/]*|CONTRIBUTING[^/]*|"
                          r"\.github/workflows/[^/]+|\.circleci/[^/]+|azure-pipelines\.yml)$", re.I)
_CONFIG_IN_SHELL = re.compile(r"\b(cat|head|tail|less|sed|grep)\b.*\b(pytest\.ini|tox\.ini|setup\.cfg|pyproject\.toml|"
                              r"package\.json|Makefile|runtests\.py|README|CONTRIBUTING|\.github/workflows)")
_SWE_RUN = re.compile(r"^\s*(?:cd \S+ && )?\./\.swe/run\s+(.+)$", re.S)


@dataclass
class RunStats:
    source: str
    project: str
    run_id: str
    calls: int
    discovery_steps: int | None    # None: never ran a test
    first_test_outcome: str | None
    test_shape: str | None
    env_errors: list[str]


def unwrap(command: str) -> str:
    """SWE-bench runs everything as ``./.swe/run '<cmd>'``; look at the inner command."""
    m = _SWE_RUN.match(command)
    if not m:
        return command
    try:
        parts = shlex.split(m.group(1))
    except ValueError:
        return command
    return parts[0] if len(parts) == 1 else " ".join(parts)


def _unwrap_calls(run: agent_trace.Run) -> None:
    for c in run.calls:
        if c["tool"] == "execute" and isinstance(c.get("args"), dict) and c["args"].get("command"):
            c["args"] = {**c["args"], "command": unwrap(str(c["args"]["command"]))}


def stats_for(run: agent_trace.Run, *, source: str, project: str, run_id: str) -> RunStats:
    _unwrap_calls(run)
    crun = trace.parse(run)
    by_call: dict[int, list[trace.Command]] = defaultdict(list)
    for c in crun.commands:
        by_call[c.i].append(c)
    discovery = 0
    first_outcome = None
    shape = None
    found = False
    for i, call in enumerate(run.calls):
        tests = [c for c in by_call.get(i, []) if c.category == "test"]
        if tests:
            t = tests[-1]
            first_outcome = first_outcome or t.outcome
            if t.outcome in ("ok", "test_failure"):
                shape = f"{t.cwd}|{extract.shape(t.main)}"
                found = True
                break
            if t.outcome in ("env_error", "usage_error"):
                discovery += 1
            continue
        path = str((call.get("args") or {}).get("file_path") or (call.get("args") or {}).get("path") or "")
        if call["tool"] in ("read_file", "ls") and CONFIG_FILES.search(path):
            discovery += 1
        elif call["tool"] == "execute" and _CONFIG_IN_SHELL.search(str((call.get("args") or {}).get("command") or "")):
            discovery += 1
    # Only categorised commands become facts, so only they matter for the hand check.
    env = [f"{c.category}: {c.main}  ⟶  {c.error_line}" for c in crun.commands
           if c.outcome == "env_error" and c.category]
    return RunStats(source, project, run_id, len(run.calls), discovery if found else None, first_outcome, shape, env)


def swebench_runs(dirs: list[Path]) -> list[RunStats]:
    out = []
    for d in dirs:
        for f in sorted((d / "trajectories").glob("*.json")):
            if ".events" in f.name:
                continue
            data = json.loads(f.read_text())
            iid = data.get("instance_id") or f.stem
            rows = data.get("messages") or []
            runs = agent_trace.split_runs(rows, iid, agents=frozenset({"swebench-coding-agent"}),
                                          direct_agent="swebench-coding-agent")
            repo = iid.rsplit("-", 1)[0]
            out.extend(stats_for(r, source="swebench", project=repo, run_id=iid) for r in runs)
    return out


def app_runs(sessions: Path) -> list[RunStats]:
    out = []
    for f in sorted(sessions.glob("*.messages.json"), key=lambda p: p.stat().st_mtime):
        sid = f.name[: -len(".messages.json")]
        if "." in sid:
            continue
        try:
            meta = json.loads((sessions / f"{sid}.json").read_text())
        except (OSError, ValueError):
            continue
        ws = meta.get("workspace") or {}
        if not ws.get("host_path"):
            continue
        rows = agent_trace.load_rows(f.read_text())
        runs = agent_trace.split_runs(rows, sid, agents=frozenset({"coding-agent"}), direct_agent=meta.get("agent_name"))
        out.extend(stats_for(r, source="app", project=str(ws["host_path"]), run_id=sid) for r in runs)
    return out


def summarize(rows: list[RunStats]) -> dict:
    seen: dict[str, set[str]] = defaultdict(set)
    repeat = new = 0
    for r in rows:                          # in input order: earlier runs first
        if r.test_shape:
            if r.test_shape in seen[r.project]:
                repeat += 1
            else:
                new += 1
            seen[r.project].add(r.test_shape)
    disc = [r.discovery_steps for r in rows if r.discovery_steps is not None]
    firsts = [r.first_test_outcome for r in rows if r.first_test_outcome]
    return {
        "runs": len(rows),
        "projects": len({r.project for r in rows}),
        "runs_with_working_test": len(disc),
        "discovery_steps_mean": round(statistics.mean(disc), 2) if disc else None,
        "discovery_steps_median": statistics.median(disc) if disc else None,
        "runs_with_discovery_ge_2": sum(1 for x in disc if x >= 2),
        "first_test_could_not_run": sum(1 for x in firsts if x in ("env_error", "usage_error")),
        "first_test_runs": len(firsts),
        "test_command_seen_before_in_project": repeat,
        "test_command_new_in_project": new,
        "categorised_env_error_commands": sum(len(r.env_errors) for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swebench", nargs="*", default=[], type=Path, help="SWE-bench run folders (out/<run>)")
    ap.add_argument("--sessions", type=Path, default=Path.home() / "Library/Application Support/Otto/sessions")
    ap.add_argument("--no-app", action="store_true", help="skip Otto app sessions")
    ap.add_argument("--out", type=Path, default=Path("codemem-phase0"))
    ap.add_argument("--sample", type=int, default=50, help="env-error commands to write for a hand check")
    a = ap.parse_args()

    groups = {}
    if not a.no_app and a.sessions.is_dir():
        groups["app"] = app_runs(a.sessions)
    if a.swebench:
        groups["swebench"] = swebench_runs(a.swebench)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {name: summarize(rows) for name, rows in groups.items()}
    (a.out / "summary.json").write_text(json.dumps(report, indent=2))
    env = [(r.source, r.run_id, e) for rows in groups.values() for r in rows for e in r.env_errors]
    random.Random(0).shuffle(env)
    (a.out / "env_error_sample.tsv").write_text(
        "source\trun\tcommand ⟶ error\tcorrect (y/n)\n" + "".join(f"{s}\t{rid}\t{e}\t\n" for s, rid, e in env[:a.sample]))
    print(json.dumps(report, indent=2))
    print(f"wrote {a.out}/summary.json and {a.out}/env_error_sample.tsv")


if __name__ == "__main__":
    main()
