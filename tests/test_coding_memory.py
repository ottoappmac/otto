"""Coding procedural memory (backend/coding_memory): trace parsing, facts, store, brief."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend import agent_trace
from backend.coding_memory import extract, project, retrieve, service, trace
from backend.coding_memory.store import CodingMemoryStore

OK = "\n[Command succeeded with exit code 0]"


def failed(code: int) -> str:
    return f"\n\nExit code: {code}\n[Command failed with exit code {code}]"


def calls_rows(calls: list[tuple[str, dict, str]], *, tag: str | None = None) -> list[dict]:
    rows: list[dict] = [{"type": "user", "content": "fix the bug"}]
    for n, (tool, args, result) in enumerate(calls):
        meta = {"args": args, "tool_call_id": f"c{n}"}
        rmeta = {"tool_call_id": f"c{n}"}
        if tag:
            meta["subagent"] = rmeta["subagent"] = tag
        rows.append({"type": "tool_call", "content": tool, "metadata": meta})
        rows.append({"type": "tool_result", "content": result, "metadata": rmeta})
    return rows


def run_of(calls: list[tuple[str, dict, str]]) -> agent_trace.Run:
    return agent_trace.split_runs(calls_rows(calls), "s", agents=frozenset({"coding-agent"}),
                                  direct_agent="coding-agent")[0]


def ex(cmd: str, result: str) -> tuple[str, dict, str]:
    return ("execute", {"command": cmd}, result)


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_a.py").write_text("def test_a(): pass\n")
    (root / "app").mkdir()
    (root / "app" / "package.json").write_text(json.dumps({"scripts": {"typecheck": "tsc", "build": "vite"}}))
    return root


# ── trace ────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,cwd,mains", [
    ("pytest -q", ".", ["pytest -q"]),
    ("cd app && npm run typecheck 2>&1 | tail -20", "app", ["npm run typecheck"]),
    ("cd app && cd web && npm test", "app/web", ["npm test"]),
    ("ruff check . && pytest -q > out.txt", ".", ["ruff check .", "pytest -q"]),
])
def test_split_command(raw: str, cwd: str, mains: list[str]) -> None:
    assert trace.split_command(raw) == (cwd, mains)


@pytest.mark.parametrize("cmd,cat", [
    ("pytest -q tests/test_a.py", "test"),
    ("uv run --frozen pytest", "test"),
    ("PYTHONPATH=. .venv/bin/python -m pytest -x", "test"),
    ("npm run test:unit", "test"),
    ("go test ./...", "test"),
    ("npx tsc --noEmit", "typecheck"),
    ("yarn typecheck", "typecheck"),
    ("ruff check backend", "lint"),
    ("ruff format .", "format"),
    ("npm run build", "build"),
    ("make", "build"),
    ("npm run dev", "run"),
    ("uv sync", "install"),
    ("./tests/runtests.py --settings=test_sqlite basic", "test"),
    ("python bin/test sympy/core", "test"),
    ("ls -la", None),
    ("git status", None),
    ("cat pytest.ini", None),
])
def test_category(cmd: str, cat: str | None) -> None:
    assert trace.category_of(cmd) == cat


def test_classify_masked_exit_code_is_env_error() -> None:
    # Seen in a real transcript: the pipe hid pip's failure.
    out = "/bin/sh: /repo/.venv/bin/pip: No such file or directory\n" + OK
    assert trace.classify("install", 0, out)[0] == "env_error"


@pytest.mark.parametrize("cat,code,out,want", [
    ("test", 0, "3 passed" + OK, "ok"),
    ("test", 1, "FAILED tests/test_a.py::test_a\n1 failed, 2 passed" + failed(1), "test_failure"),
    ("test", 1, "E   ModuleNotFoundError: No module named 'backend'\n1 error" + failed(1), "env_error"),
    ("test", 127, "zsh: command not found: pytest" + failed(127), "env_error"),
    ("test", 2, "usage: pytest [options]\npytest: error: unrecognized arguments: --foo" + failed(2), "usage_error"),
    ("build", 1, "src/a.ts: something broke" + failed(1), "failed"),
    ("test", 1, "ImportError: Failed to import test module: CaseTests" + failed(1), "usage_error"),
    ("test", 4, "ERROR: file or directory not found: tests/gone.py\n\nno tests ran" + failed(4), "usage_error"),
    ("test", None, "Command rejected by the user", "unknown"),
])
def test_classify(cat: str, code: int | None, out: str, want: str) -> None:
    assert trace.classify(cat, code, out)[0] == want


def test_exit_codes_per_tool() -> None:
    assert trace.exit_code_of("execute", "x" + failed(2)) == 2
    assert trace.exit_code_of("run_tests", "$ pytest -q\nPASSED: 3 passed") == 0
    assert trace.exit_code_of("run_tests", "$ pytest -q\nFAILED: 1 failed") == 1
    assert trace.exit_code_of("terminal_run", "[terminal t1]\nok") == 0
    assert trace.exit_code_of("terminal_run", "[terminal t1]\nboom\n\nExit code: 3") == 3
    assert trace.exit_code_of("terminal_run", "[terminal t1] still running after 120s.") is None


def test_parse_reads_run_tests_command_and_edits() -> None:
    crun = trace.parse(run_of([
        ("edit_file", {"file_path": "/links/repo/a.py"}, "ok"),
        ("run_tests", {}, "$ pytest -q\nPASSED: 2 passed"),
    ]))
    assert crun.edits == ["/links/repo/a.py"]
    assert [(c.main, c.outcome) for c in crun.commands] == [("pytest -q", "ok")]


def test_failed_chain_credits_no_earlier_part() -> None:
    crun = trace.parse(run_of([ex("ruff check . && pytest", "1 failed" + failed(1))]))
    assert [c.main for c in crun.commands] == ["pytest"]


# ── facts ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_shape() -> None:
    assert extract.shape("pytest -q tests/test_a.py::test_x -k foo") == "pytest -q <path> -k <expr>"
    assert extract.shape("npm run typecheck") == "npm run typecheck"
    assert extract.shape("python3 -m pytest test_game.py -v") == "python3 -m pytest <path> -v"
    assert extract.shape("pytest -m slow") == "pytest -m <expr>"
    assert extract.shape("PYTHONWARNINGS=ignore bin/test sympy/core -C") == "PYTHONWARNINGS=ignore bin/test <path> -C"
    assert extract.shape("python bin/test sympy/core") == "python bin/test <path>"
    assert extract.shape("./tests/runtests.py --settings=test_sqlite basic.tests", "test") == \
        "./tests/runtests.py --settings=test_sqlite <target>"
    assert extract.shape("python -m pytest -x tests/a.py", "test") == "python -m pytest -x <path>"
    assert extract.shape("cargo test parse_args", "test") == "cargo test <target>"
    assert extract.shape("./tests/runtests.py --verbosity 2 basic", "test") == "./tests/runtests.py --verbosity 2 <target>"


def test_relative_only_at_path_starts() -> None:
    assert extract._relative("/testbed", "/opt/envs/testbed/bin/python /testbed/a.py") == "/opt/envs/testbed/bin/python a.py"
    assert extract._relative("/testbed", "cd /testbed && ls") == "cd . && ls"


def test_facts_commands_and_fix(proj: Path) -> None:
    crun = trace.parse(run_of([
        ex("pytest -q tests/test_a.py", "E ModuleNotFoundError: No module named 'backend'\n1 error" + failed(1)),
        ex("ls", OK),
        ex("PYTHONPATH=. pytest -q tests/test_a.py", "1 passed" + OK),
        ex(f"cd {proj}/app && npm run typecheck", "ok" + OK),
    ]))
    fs = extract.facts(crun, str(proj))
    kinds = [(f.kind, f.ok, f.text, f.cwd) for f in fs]
    assert ("command", False, "pytest -q <path>", ".") in kinds
    assert ("command", True, "PYTHONPATH=. pytest -q <path>", ".") in kinds
    assert ("command", True, "npm run typecheck", "app") in kinds       # absolute cd made relative
    fix = next(f for f in fs if f.kind == "fix")
    assert "No module named 'backend'" in fix.text and "`PYTHONPATH=. pytest -q <path>` works" in fix.text


def test_facts_skip_secrets_and_outside_project(proj: Path) -> None:
    crun = trace.parse(run_of([
        ex("API_KEY=abc123 pytest", "1 passed" + OK),
        ex("cd /etc && make", "ok" + OK),
        ex("cd ../other && pytest", "1 passed" + OK),
        ex("python3.11 -m pytest /Users/someone/checkouts/x/tests/a.py", "1 passed" + OK),
        ex("PYTHONPATH=/Users/someone/x pytest", "1 passed" + OK),
    ]))
    assert extract.facts(crun, str(proj)) == []


def test_same_command_retry_is_not_a_fix(proj: Path) -> None:
    crun = trace.parse(run_of([
        ex("pytest", "zsh: command not found: pytest" + failed(127)),
        ex("pytest", "1 passed" + OK),
    ]))
    assert not [f for f in extract.facts(crun, str(proj)) if f.kind == "fix"]


# ── project ──────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "git@github.com:Acme/Repo.git",
    "https://user:ghp_secret@github.com/acme/repo",
    "ssh://git@github.com/acme/repo.git/",
])
def test_normalize_remote(url: str) -> None:
    assert project.normalize_remote(url) == "github.com/acme/repo"


def test_identify_by_remote(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "remote", "add", "origin", "git@github.com:acme/repo.git"], check=True)
    project.identify.cache_clear()
    pa, pb = project.identify(str(a)), project.identify(str(b))
    assert pa.id == pb.id and pa.remote == "github.com/acme/repo"
    (a / "sub").mkdir()
    assert project.identify(str(a / "sub")).id != pa.id


def test_still_valid(proj: Path) -> None:
    assert project.still_valid(proj, "app", "npm run typecheck")
    assert not project.still_valid(proj, "app", "npm run lint")              # script gone
    assert project.still_valid(proj, "app", "npm test")                      # builtin: not checked
    assert project.still_valid(proj, ".", "pytest -q tests/test_a.py::t")
    assert not project.still_valid(proj, ".", "pytest tests/test_gone.py")
    assert not project.still_valid(proj, "web", "npm test")                  # folder gone
    assert not project.still_valid(proj, ".", "make test")                   # no Makefile


# ── store and brief ─────────────────────────────────────────────────────────────────────────────────────────

def _save(st: CodingMemoryStore, root: Path, calls: list, session: str = "s1", agent: str = "coding-agent",
          tag: str | None = None) -> int:
    meta = {"agent_name": None if tag else agent, "workspace": {"grant_id": "g", "host_path": str(root)}}
    rows = calls_rows(calls, tag=tag)
    if tag:
        rows.insert(1, {"type": "tool_call", "content": "task",
                        "metadata": {"args": {"subagent_type": tag.split(" #")[0], "description": "x"},
                                     "tool_call_id": "t"}})
    return service.save_rows(rows, meta, session_id=session, st=st)["sightings"]


def test_save_is_idempotent_and_brief(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    calls = [ex("pytest -q", "3 passed" + OK), ex("cd app && npm run typecheck", "ok" + OK)]
    assert _save(st, proj, calls) == 2
    assert _save(st, proj, calls) == 0                                      # same session saved again
    _save(st, proj, [ex("pytest -q", "1 failed, 2 passed" + failed(1))], session="s2")
    text = service.brief_for(str(proj), "coding-agent", st=st)
    assert text.startswith(retrieve.HEADER)
    assert "test: `pytest -q`, worked 2 times" in text
    assert "typecheck: `cd app && npm run typecheck`" in text
    assert service.brief_for(str(proj), "swebench-coding-agent", st=st) == ""


def test_delegated_run_is_learned(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    assert _save(st, proj, [ex("pytest -q", "3 passed" + OK)], tag="coding-agent #1") == 1


def test_not_learned_from_other_agents_or_unmapped(proj: Path, tmp_path: Path) -> None:
    st = CodingMemoryStore(tmp_path / "m.db")
    assert _save(st, proj, [ex("pytest -q", "3 passed" + OK)], agent="swebench-coding-agent") == 0
    rows = calls_rows([ex("pytest -q", "3 passed" + OK)])
    assert service.save_rows(rows, {"agent_name": "coding-agent"}, session_id="s", st=st)["sightings"] == 0


def test_env_failures_retire_then_success_restores(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)], session="s1")
    missing = "zsh: command not found: pytest" + failed(127)
    _save(st, proj, [ex("pytest -q", missing)], session="s2")
    assert "pytest" in service.brief_for(str(proj), "coding-agent", st=st)   # one failure: kept
    _save(st, proj, [ex("pytest -q", missing)], session="s3")
    assert service.brief_for(str(proj), "coding-agent", st=st) == ""          # two in a row: retired
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)], session="s4")
    assert "pytest" in service.brief_for(str(proj), "coding-agent", st=st)


def test_brief_hides_commands_the_files_no_longer_support(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("cd app && npm run typecheck", "ok" + OK)])
    assert "typecheck" in service.brief_for(str(proj), "coding-agent", st=st)
    (proj / "app" / "package.json").write_text(json.dumps({"scripts": {}}))
    assert service.brief_for(str(proj), "coding-agent", st=st) == ""


def test_projects_are_isolated(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    other = tmp_path / "other"
    other.mkdir()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)])
    assert service.brief_for(str(other), "coding-agent", st=st) == ""


def test_hidden_item_stays_hidden(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)])
    pid = project.identify(str(proj)).id
    st.hide(st.items(pid)[0].id)
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)], session="s2")
    assert service.brief_for(str(proj), "coding-agent", st=st) == ""


def test_brief_token_cap(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK), ex("ruff check .", OK), ex("uv sync", OK),
                     ex("cd app && npm run build", OK), ex("cd app && npm run typecheck", OK)])
    full = service.brief_for(str(proj), "coding-agent", st=st)
    capped = service.brief_for(str(proj), "coding-agent", st=st, max_tokens=60)
    assert 1 < len(capped.splitlines()) < len(full.splitlines())
    assert len(capped) // 4 <= 60


def test_prune_keeps_most_recent(proj: Path, tmp_path: Path) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("ruff check .", OK)], session="s1")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)], session="s2")
    pid = project.identify(str(proj)).id
    assert st.prune(pid, 1) == 1
    assert [it.category for it in st.items(pid)] == ["test"]


def test_mapped_project_block_includes_brief(proj: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import session_manager
    from backend.workspace import SessionWorkspace

    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)])
    monkeypatch.setattr(service, "brief_for",
                        lambda host, agent, **_: service.retrieve.brief(
                            st.items(project.identify(host).id), host) if agent == "coding-agent" else "")
    ws = SessionWorkspace.model_construct(grant_id="g", host_path=str(proj), virtual_path="/links/repo", mode="edit")
    assert "test: `pytest -q`" in session_manager._mapped_project_prompt_block(ws, agent="coding-agent")
    assert "Known in this project" not in session_manager._mapped_project_prompt_block(ws, agent=None)


# ── route and the narrowed AGENTS.md extraction ─────────────────────────────────────────────────────────────

async def test_routes_list_show_hide_forget(proj: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from backend.routes import coding_memory as routes

    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    monkeypatch.setattr(service, "get_store", lambda path=None: st)
    _save(st, proj, [ex("pytest -q", "3 passed" + OK)])
    listed = (await routes.projects())["projects"]
    assert len(listed) == 1 and listed[0]["items"] == 1
    pid = listed[0]["id"]
    detail = await routes.project(pid)
    assert detail["items"][0]["shown"] and "pytest -q" in detail["brief"]
    await routes.hide(detail["items"][0]["id"])
    assert (await routes.project(pid))["items"] == []
    await routes.forget(pid)
    with pytest.raises(HTTPException):
        await routes.project(pid)


def test_extraction_exclusions_only_for_coding_agent_when_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import session_manager
    from backend.config import CodingMemoryConfig

    monkeypatch.setattr(service, "config", lambda: CodingMemoryConfig(enabled=True))
    assert session_manager._coding_memory_exclusions("coding-agent")
    assert session_manager._coding_memory_exclusions("browser-agent") == []
    monkeypatch.setattr(service, "config", lambda: CodingMemoryConfig(enabled=False))
    assert session_manager._coding_memory_exclusions("coding-agent") == []


def test_extraction_prompt_carries_exclusions() -> None:
    from backend.memory_extraction import MEMORY_EXTRACTION_PROMPT, MemoryExtractionMiddleware

    mw = MemoryExtractionMiddleware(model=None, memory_path="/tmp/x.md", extra_exclusions=["Project commands"])
    text = MEMORY_EXTRACTION_PROMPT.format(existing_memory="", extra_exclusions=mw._extra_exclusions)
    assert "- Project commands\n" in text.split("## Existing memory")[0]


# ── Phase 2: runs, labels, recipes, lessons, recall ─────────────────────────────────────────────────────────

from backend.coding_memory import labels as cm_labels  # noqa: E402
from backend.coding_memory import retrieve as cm_retrieve  # noqa: E402
from backend.procedural_memory.embed import HashEmbedder  # noqa: E402


def rt_app(**kw) -> service.Runtime:
    base = dict(mode="app", path=None, agents=service.CODING_AGENTS, inject_brief=True, serve_recipes=True,
                max_brief_tokens=250, max_recall_tokens=600, floor=0.1, enrich_with_llm=False, max_items=0)
    base.update(kw)
    return service.Runtime(**base)


def turn_rows(turns: list[tuple[str, list[tuple[str, dict, str]]]]) -> list[dict]:
    rows: list[dict] = []
    n = 0
    for text, calls in turns:
        rows.append({"type": "user", "content": text})
        for tool, args, result in calls:
            rows.append({"type": "tool_call", "content": tool, "metadata": {"args": args, "tool_call_id": f"c{n}"}})
            rows.append({"type": "tool_result", "content": result, "metadata": {"tool_call_id": f"c{n}"}})
            n += 1
    return rows


def edit(path: str) -> tuple[str, dict, str]:
    return ("edit_file", {"file_path": f"/links/repo/{path}"}, "Updated file")


ROUTE_TURN = ("Add a /health route to the API with a test",
              [edit("tests/test_a.py"), ex("pytest -q tests/test_a.py", "1 passed" + OK)])


@pytest.fixture
def emb():
    service.set_embedder(HashEmbedder())
    yield
    service.set_embedder(None)


def _meta(root: Path) -> dict:
    return {"agent_name": "coding-agent", "workspace": {"grant_id": "g", "host_path": str(root)}}


async def _fake_llm(prompt: str) -> str:
    return json.dumps({"intent": "add an API route with a test",
                       "lessons": ["After adding a route, run pytest tests/test_a.py."]})


def test_coding_runs_one_per_turn_with_user_index() -> None:
    rows = turn_rows([("first", [ex("ls", OK)]), ("second", [ex("pytest", OK)])])
    pairs = service.coding_runs(rows, "s", "coding-agent")
    assert [(r.subagent_tag, u, r.task_text) for r, u in pairs] == [
        ("coding-agent @0", 0, "first"), ("coding-agent @1", 1, "second")]


def test_delegated_runs_get_the_user_index_of_their_task_call() -> None:
    rows = [{"type": "user", "content": "a"}, {"type": "user", "content": "b"},
            {"type": "tool_call", "content": "task", "metadata": {
                "args": {"subagent_type": "coding-agent", "description": "do b"}, "tool_call_id": "t"}},
            {"type": "tool_call", "content": "execute",
             "metadata": {"args": {"command": "pytest"}, "tool_call_id": "c", "subagent": "coding-agent #1"}},
            {"type": "tool_result", "content": "ok" + OK, "metadata": {"tool_call_id": "c", "subagent": "coding-agent #1"}}]
    [(run, u)] = service.coding_runs(rows, "s", None)
    assert (run.subagent_tag, u, run.task_text) == ("coding-agent #1", 1, "do b")


def test_trace_verified_and_committed() -> None:
    crun = trace.parse(run_of([edit("a.py"), ex("pytest -q", "1 passed" + OK), ("git_commit", {}, "Committed abc")]))
    assert crun.verified() and crun.committed
    crun = trace.parse(run_of([ex("pytest -q", "1 passed" + OK), edit("a.py")]))
    assert not crun.verified()                      # nothing ran after the last edit


@pytest.mark.parametrize("given,status", [
    ({}, "pending"),
    ({"verified": "success"}, "pending"),
    ({"verified": "success", "kept": "success"}, "admitted"),
    ({"user": "success"}, "admitted"),
    ({"user": "failure", "verified": "success", "kept": "success"}, "failure"),
])
def test_decide(given: dict, status: str) -> None:
    assert cm_labels.decide(given).status == status


def test_project_path_and_recipe(proj: Path) -> None:
    assert extract.project_path("/links/repo/src/a.py", str(proj)) == "src/a.py"
    assert extract.project_path(f"{proj}/src/a.py", str(proj)) == "src/a.py"
    assert extract.project_path("/etc/hosts", str(proj)) is None
    crun = trace.parse(run_of([edit("tests/test_a.py"), ex("pytest -q tests/test_a.py", "1 passed" + OK)]))
    data = extract.recipe(crun, str(proj))
    assert data["files"] == ["tests/test_a.py"] and data["verify"] == ["pytest -q <path>"]
    assert "Files changed: `tests/test_a.py`" in extract.render_recipe("add a test", data)


async def test_verified_then_kept_admits_a_recipe_and_recall_finds_it(proj: Path, tmp_path: Path, emb) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app()
    rows = turn_rows([ROUTE_TURN])
    res = service.save_rows(rows, _meta(proj), session_id="s1", st=st)
    [rid] = res["runs"]
    assert await service.reconsider(rid, st=st, rt=rt, llm=_fake_llm) == "pending"   # verified, not yet kept
    rows += turn_rows([("thanks, now rename it", [ex("ls", OK)])])
    res = service.save_rows(rows, _meta(proj), session_id="s1", st=st)
    assert await service.reconsider(rid, st=st, rt=rt, llm=_fake_llm) == "admitted"
    text = await service.recall(str(proj), "add an API route with a test", None, session_id="s2", st=st, rt=rt)
    assert "Recipe: add an API route with a test" in text and "tests/test_a.py" in text
    assert "Check: After adding a route" in text


async def test_recall_abstains_below_floor_and_drops_recipes_whose_files_are_gone(proj: Path, tmp_path: Path,
                                                                                 emb) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app(floor=0.3)
    [rid] = service.save_rows(turn_rows([ROUTE_TURN]), _meta(proj), session_id="s1", st=st)["runs"]
    st.add_label(rid, "user", "success")
    await service.reconsider(rid, st=st, rt=rt, llm=_fake_llm)
    assert await service.recall(str(proj), "upgrade the font rendering pipeline", None, session_id=None,
                                st=st, rt=rt) == cm_retrieve.NOTHING
    (proj / "tests" / "test_a.py").unlink()
    text = await service.recall(str(proj), "add an API route with a test", None, session_id=None, st=st, rt=rt)
    assert "Recipe:" not in text                     # the lesson may remain, the recipe may not


async def test_user_failure_drops_the_recipe_keeps_lessons_and_marks_usage(proj: Path, tmp_path: Path, emb) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app()
    [rid] = service.save_rows(turn_rows([ROUTE_TURN]), _meta(proj), session_id="s1", st=st)["runs"]
    st.add_label(rid, "user", "success")
    await service.reconsider(rid, st=st, rt=rt, llm=_fake_llm)
    pid = project.identify(str(proj)).id
    await service.recall(str(proj), "add an API route with a test", None, session_id="s9", st=st, rt=rt)
    await service.label_session("s1", "failure", st=st, rt=rt)
    kinds = sorted(it.kind for it in st.learned(pid))
    assert kinds == []                               # enrichment is not rerun without a model: lessons are empty
    st2 = CodingMemoryStore(tmp_path / "m2.db")
    [rid2] = service.save_rows(turn_rows([ROUTE_TURN]), _meta(proj), session_id="s1", st=st2)["runs"]
    st2.add_label(rid2, "user", "failure")
    await service.reconsider(rid2, st=st2, rt=rt, llm=_fake_llm)
    assert [it.kind for it in st2.learned(pid)] == ["lesson"]
    await service.label_session("s9", "failure", st=st, rt=rt)
    assert st.served("s9")[0]["kind"] == "recall"


def test_usage_retirement() -> None:
    it = cm_retrieve.Item(id=1, project_id="p", kind="lesson", category="lesson", key="k", text="t", cwd=".",
                          command="", uses=3, use_failures=2)
    assert cm_retrieve.retired(it)
    it.use_failures = 1
    assert not cm_retrieve.retired(it)


async def test_on_revert_labels_the_turn(proj: Path, tmp_path: Path, emb, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import workspace_git

    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rows = turn_rows([ROUTE_TURN, ("again", [edit("tests/test_a.py")])])
    res = service.save_rows(rows, _meta(proj), session_id="s1", st=st)
    monkeypatch.setattr(service, "runtime", lambda: rt_app())
    monkeypatch.setattr(service, "serve_store", lambda rt: st)
    monkeypatch.setattr(workspace_git, "_load_state", lambda sid: {"checkpoints": [
        {"turn": 1, "user_index": 0}, {"turn": 2, "user_index": 1}]})
    assert await service.on_revert("s1", 1) == [res["runs"][0]]
    assert st.labels(res["runs"][0])["user"] == "failure"


def test_tool_bound_only_when_recipes_served(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.coding_memory import tool

    monkeypatch.setattr(service, "runtime", lambda: rt_app())
    assert [t.name for t in tool.build_tools("coding-agent", "s")] == [tool.TOOL_NAME]
    assert tool.build_tools("browser-agent", "s") == []
    assert tool.prompt_line("coding-agent")
    monkeypatch.setattr(service, "runtime", lambda: rt_app(serve_recipes=False))
    assert tool.build_tools("coding-agent", "s") == [] and tool.prompt_line("coding-agent") == ""


async def test_benchmark_snapshot_filters_by_time_and_own_task(proj: Path, tmp_path: Path, emb,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    snap = tmp_path / "snap.db"
    st = CodingMemoryStore(snap)
    key_proj = service.project_from_key("acme/repo", str(proj))
    for iid, t in (("acme__repo-1", 100.0), ("acme__repo-2", 200.0)):
        res = service.save_rows(turn_rows([ROUTE_TURN]), {"agent_name": "swebench-coding-agent"}, session_id=iid,
                                st=st, agents=service.BENCHMARK_AGENTS, project=key_proj, seen_at=t)
        st.add_label(res["runs"][0], "user", "success")
        await service.reconsider(res["runs"][0], st=st, rt=rt_app(), llm=_fake_llm)
    monkeypatch.setenv(service.ENV_SERVE, str(snap))
    monkeypatch.setenv(service.ENV_FLOOR, "0.1")
    rt = service.runtime()
    assert rt.mode == "benchmark" and "swebench-coding-agent" in rt.agents
    ro = service.serve_store(rt)
    assert ro.read_only
    service.set_benchmark_project(str(proj), "acme/repo", as_of=150.0, exclude_session="acme__repo-1")
    assert service.brief_for(str(proj), "swebench-coding-agent") == ""          # only its own run is earlier
    assert await service.recall(str(proj), "add an API route", None, session_id="x") == cm_retrieve.NOTHING
    service.set_benchmark_project(str(proj), "acme/repo", as_of=250.0, exclude_session="acme__repo-2")
    assert "pytest -q" in service.brief_for(str(proj), "swebench-coding-agent")
    assert "Recipe:" in await service.recall(str(proj), "add an API route", None, session_id="x")
    service._bench_projects.clear()


def test_benchmark_override_refused_in_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(service.ENV_SERVE, raising=False)
    with pytest.raises(PermissionError):
        service.set_benchmark_project("/tmp", "a/b", as_of=None, exclude_session=None)


async def test_live_benchmark_learns_during_the_run_and_survives_a_restart(proj: Path, tmp_path: Path, emb,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.routes import coding_memory as routes

    monkeypatch.delenv(service.ENV_SERVE, raising=False)
    monkeypatch.setenv(service.ENV_MODE, "live")
    monkeypatch.setenv(service.ENV_FLOOR, "0.1")
    monkeypatch.setattr(service, "_stores", {})
    monkeypatch.setattr(service, "_live", {})
    monkeypatch.setattr(service, "_session_files",
                        lambda sid: (turn_rows([ROUTE_TURN]), {"agent_name": "swebench-coding-agent"}))
    store_path = tmp_path / "run" / "memory" / "coding.db"
    assert (await routes.benchmark_status())["mode"] == "live"
    assert service.set_write_path(store_path)["tasks"] == 0

    # Task 1 starts with nothing, then is learned from when it ends.
    service.set_benchmark_project(str(proj), "acme/repo", as_of=None, exclude_session="t1")
    assert service.brief_for(str(proj), "swebench-coding-agent") == ""
    res = await service.ingest("otto-session-1", task_id="t1", project_key="acme/repo", root=str(proj),
                               task_text="add an API route with a test")
    assert [r["status"] for r in res["runs"]] == ["admitted"]          # verified, and kept: the task is over
    again = await service.ingest("otto-session-1", task_id="t1", project_key="acme/repo", root=str(proj))
    assert again["sightings"] == 0                                    # safe to call twice

    # Task 2 of the same repository sees it; task 1 itself never does.
    service.set_benchmark_project(str(proj), "acme/repo", as_of=None, exclude_session="t2")
    assert "pytest -q" in service.brief_for(str(proj), "swebench-coding-agent")
    assert "Recipe:" in await service.recall(str(proj), "add an API route with a test", None, session_id="x")
    service.set_benchmark_project(str(proj), "acme/repo", as_of=None, exclude_session="t1")
    assert service.brief_for(str(proj), "swebench-coding-agent") == ""

    # Backend stopped and started: the same file, reattached, still holds task 1.
    monkeypatch.setattr(service, "_stores", {})
    monkeypatch.setattr(service, "_live", {})
    service._bench_projects.clear()
    assert service.set_write_path(store_path)["tasks"] == 1
    assert (await routes.benchmark_ingested())["tasks"] == ["t1"]
    service.set_benchmark_project(str(proj), "acme/repo", as_of=None, exclude_session="t3")
    assert "pytest -q" in service.brief_for(str(proj), "swebench-coding-agent")
    service._bench_projects.clear()


def test_live_benchmark_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(service.ENV_MODE, raising=False)
    with pytest.raises(PermissionError):
        service.set_write_path(tmp_path / "x.db")                      # not a live backend
    monkeypatch.setenv(service.ENV_MODE, "live")
    monkeypatch.setenv(service.ENV_SERVE, str(tmp_path / "snap.db"))
    with pytest.raises(ValueError):
        service.runtime()                                              # two arms at once
    monkeypatch.delenv(service.ENV_SERVE)
    from backend.config import get_app_data_dir
    with pytest.raises(PermissionError):
        service.set_write_path(get_app_data_dir() / "coding_memory.db")  # never the app's store


async def test_benchmark_status_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.routes import coding_memory as routes

    monkeypatch.setenv(service.ENV_SERVE, "")                   # bench.sh sets it empty for a memory-off run
    assert (await routes.benchmark_status())["serving"] is False
    monkeypatch.setenv(service.ENV_SERVE, str(tmp_path / "snap.db"))
    monkeypatch.setenv(service.ENV_RECIPES, "0")
    assert await routes.benchmark_status() == {"serving": True, "mode": "snapshot",
                                               "snapshot": str(tmp_path / "snap.db"), "recipes": False}


async def test_feedback_route(proj: Path, tmp_path: Path, emb, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.routes import coding_memory as routes

    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    [rid] = service.save_rows(turn_rows([ROUTE_TURN]), _meta(proj), session_id="s1", st=st)["runs"]
    monkeypatch.setattr(service, "runtime", lambda: rt_app())
    monkeypatch.setattr(service, "serve_store", lambda rt: st)
    monkeypatch.setattr(service, "get_store", lambda path=None, read_only=False: st)
    assert (await routes.feedback("s1", {"worked": True}))["updated"] == [rid]
    state = await routes.session_state("s1")
    assert state["runs"][0]["status"] == "admitted" and state["runs"][0]["labels"]["user"] == "success"
    detail = await routes.project(project.identify(str(proj)).id)
    assert detail["learned"][0]["kind"] == "recipe" and "vector" not in detail["learned"][0]
    await routes.exclude_run(rid)
    assert (await routes.project(project.identify(str(proj)).id))["learned"] == []


# ── attempt groups and contrasts (backend/attempt_groups.py) ────────────────────────────────────────────────

FIELD_FAIL = ("Add a discount field to the Order model so checkout can apply it",
              [edit("app/models.py"), ex("python manage.py shell -c 'x'", OK)])
FIELD_RETRY = ("That broke checkout, try again",
               [edit("app/models.py"), edit("app/migrations/0002_discount.py"),
                ex("pytest -q tests/test_a.py", "1 passed" + OK)])
FIELD_OTHER = ("Add a loyalty points field to the Order model and use it at checkout", [edit("app/models.py")])


async def test_a_reverted_turn_and_its_retry_make_a_contrast_served_to_a_later_session(
        proj: Path, tmp_path: Path, emb, monkeypatch: pytest.MonkeyPatch) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app()
    monkeypatch.setattr(service, "runtime", lambda: rt)
    (proj / "app" / "models.py").write_text("")
    (proj / "app" / "migrations").mkdir()
    (proj / "app" / "migrations" / "0002_discount.py").write_text("")

    rows = turn_rows([FIELD_FAIL, FIELD_RETRY])
    [r0, r1] = service.save_rows(rows, _meta(proj), session_id="s1", st=st)["runs"]
    for rid in (r0, r1):
        await service.reconsider(rid, st=st, rt=rt)
    await service.label_session("s1", "failure", user_index=0, st=st, rt=rt)   # turn 0 reverted
    await service.label_session("s1", "success", user_index=1, st=st, rt=rt)   # the retry worked

    [g] = st.groups.groups(kind="retry")
    assert g["state"] == "mixed" and (g["n_pass"], g["n_fail"]) == (1, 1)
    [c] = st.groups.contrasts()
    assert "changed files under `app/`" not in c.do                         # both attempts did: no advantage
    assert any("migrations" in d for d in c.do) and any("pytest -q" in d for d in c.do)
    assert c.avoid == ["stopped without a passing test, typecheck, lint or build after the last edit"]
    assert "1 worked, 1 did not" in c.text

    # A later session asking for a similar change gets it first; the session it came from never does.
    out = await service.recall(str(proj), c.when_text, ["app/models.py"], session_id="s2", st=st, rt=rt)
    assert out.startswith("Earlier attempts at") and "migrations" in out
    assert [s["kind"] for s in st.served("s2")][0] == "contrast"

    # The user says the retry did not work either: no longer mixed, so no contrast.
    await service.label_session("s1", "failure", user_index=1, st=st, rt=rt)
    assert st.groups.contrasts() == [] and st.groups.groups(kind="retry")[0]["state"] == "all_fail"


async def test_an_unrelated_next_turn_is_not_a_retry(proj: Path, tmp_path: Path, emb,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app()
    monkeypatch.setattr(service, "runtime", lambda: rt)
    other = ("Rename the README title", [edit("README.md")])
    rows = turn_rows([FIELD_FAIL, other])
    for rid in service.save_rows(rows, _meta(proj), session_id="s1", st=st)["runs"]:
        await service.reconsider(rid, st=st, rt=rt)
    await service.label_session("s1", "failure", user_index=0, st=st, rt=rt)
    assert st.groups.groups(kind="retry") == []                             # no shared file, unlike prompts


async def test_benchmark_attempts_group_by_task_and_never_serve_the_same_task(proj: Path, tmp_path: Path, emb,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    st = CodingMemoryStore(tmp_path / "snap.db")
    rt = rt_app(agents=service.BENCHMARK_AGENTS)
    key = service.project_from_key("acme/repo", str(proj))
    meta = {"agent_name": "swebench-coding-agent"}
    for attempt, turn, value in (("runA", FIELD_FAIL, "failure"), ("runB", FIELD_RETRY, "success")):
        res = service.save_rows(turn_rows([turn]), meta, session_id="acme__repo-1", st=st,
                                agents=service.BENCHMARK_AGENTS, project=key, seen_at=100.0, attempt=attempt)
        st.add_label(res["runs"][0], "benchmark", value)
        await service.reconsider(res["runs"][0], st=st, rt=rt)
    [g] = st.groups.groups(kind="task")
    assert g["key"] == "task:acme__repo-1" and g["state"] == "mixed"
    [c] = st.groups.contrasts()
    qvec = (await service.get_embedder().embed([c.when_text]))[0]
    assert service._contrast_for(st, key.id, qvec, [], floor=0.1, as_of=None, exclude="acme__repo-1") is None
    assert service._contrast_for(st, key.id, qvec, [], floor=0.1, as_of=None, exclude="acme__repo-2") is not None
    assert service._contrast_for(st, key.id, qvec, [], floor=0.1, as_of=50.0, exclude="acme__repo-2") is None


async def test_project_route_lists_contrasts_and_hides_one(proj: Path, tmp_path: Path, emb,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.routes import coding_memory as routes

    project.identify.cache_clear()
    st = CodingMemoryStore(tmp_path / "m.db")
    rt = rt_app()
    monkeypatch.setattr(service, "runtime", lambda: rt)
    monkeypatch.setattr(service, "get_store", lambda path=None, read_only=False: st)
    (proj / "app" / "models.py").write_text("")
    for rid in service.save_rows(turn_rows([FIELD_FAIL, FIELD_RETRY]), _meta(proj), session_id="s1", st=st)["runs"]:
        await service.reconsider(rid, st=st, rt=rt)
    await service.label_session("s1", "failure", user_index=0, st=st, rt=rt)
    await service.label_session("s1", "success", user_index=1, st=st, rt=rt)
    pid = st.projects()[0]["id"]
    [c] = (await routes.project(pid))["contrasts"]
    assert c["shown"] and "vec" not in c and c["kind"] == "retry"
    await routes.hide_contrast(c["id"])
    assert (await routes.project(pid))["contrasts"] == []
