"""A coding run's shell commands, each with its exit code and what kind of outcome it was. Deterministic.

Outcome kinds:

- ``ok``: exit 0 and no sign the shell could not run it. Pipelines mask exit codes (``pip ... | tail`` reports 0
  when ``pip`` does not exist), so a not-found message in the output overrides exit 0.
- ``test_failure``: a test, typecheck or lint command that ran and reported failures. The command works.
- ``env_error``: the command itself could not run here: not found, missing module, wrong interpreter.
- ``usage_error``: bad flags or arguments.
- ``failed``: other non-zero exit.
- ``unknown``: no exit code (still running, refused, approval denied).
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

from backend.agent_trace import Run

SHELL_TOOLS = frozenset({"execute", "terminal_run", "run_tests"})
EDIT_TOOLS = frozenset({"edit_file", "write_file"})

# Categories in the order a brief lists them.
CATEGORIES = ("test", "typecheck", "lint", "build", "run", "format", "install")

_EXIT_RES = (
    re.compile(r"\[Command (?:succeeded|failed) with exit code (-?\d+)\]"),
    re.compile(r"^Exit code: (-?\d+)\s*$", re.M),
)
_RUN_TESTS_RE = re.compile(r"^(PASSED|FAILED): ", re.M)

# The shell could not run the program. Checked even at exit 0 (masked by a pipe).
_SHELL_MISSING_RE = re.compile(
    r"(command not found|^(?:/bin/|/usr/bin/env: )?\S*sh: [^\n]*No such file or directory|"
    r"^env: [^\n]*No such file or directory|is not recognized as an internal or external command)",
    re.I | re.M)
# The program ran but its environment is wrong. Only at non-zero exit.
_ENV_RE = re.compile(
    r"(ModuleNotFoundError|No module named |ImportError: |Cannot find module |ERR_MODULE_NOT_FOUND|"
    r"can't open file |No such file or directory|ENOENT|error: externally-managed-environment|"
    r"Unknown command: |Missing script: |No rule to make target|npm ERR! missing script|"
    r"error: no such command|not a git repository|"
    r"Permission denied|requires Python|unsupported Python)",
    re.I)
_USAGE_RE = re.compile(r"(^usage: |unrecognized arguments|unknown option|no such option|invalid option|"
                       r"error: unexpected argument|Unknown argument)", re.I | re.M)
# The runner works but was pointed at a test that does not exist: the command is fine, the argument was wrong.
_BAD_TARGET_RE = re.compile(r"(Failed to import test module: |ERROR: file or directory not found: |ERROR: not found: |"
                            r"no tests ran|No test files found|No tests found)", re.I)
# A test runner that ran and found failures (not an environment problem).
_TEST_RAN_RE = re.compile(r"(\b\d+ (?:failed|errors?|passed)\b|^FAILED |Tests?: +\d+|^FAIL\b|^--- FAIL|"
                          r"test result: FAILED|AssertionError|Found \d+ errors?|error TS\d+|\d+ problems?)",
                          re.I | re.M)

# Wrappers in front of the real program.
_WRAPPERS = (("uv", "run"), ("poetry", "run"), ("pipenv", "run"), ("pdm", "run"), ("hatch", "run"),
             ("bundle", "exec"), ("pnpm", "exec"), ("npx",), ("bunx",), ("pnpx",), ("time",), ("nice",))

_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("test", re.compile(
        r"^(pytest|py\.test|tox|nox|jest|vitest|mocha|ava|rspec|phpunit|ctest|"
        r"python\d?(\.\d+)? -m (pytest|unittest)|manage\.py test|go test|cargo (test|nextest)|"
        r"(npm|pnpm|yarn|bun) (run )?test[\w:-]*|make (test|check)[\w-]*|(gradle|\./gradlew) test|mvn test|"
        r"swift test|dotnet test|mix test|(python\d?(\.\d+)? )?(\./)?(tests/)?runtests\.py|"
        r"(python\d?(\.\d+)? )?(\./)?bin/test)\b")),
    ("typecheck", re.compile(
        r"^(mypy|pyright|basedpyright|tsc|vue-tsc|python\d?(\.\d+)? -m mypy|cargo check|"
        r"(npm|pnpm|yarn|bun) (run )?(typecheck|type-check|tsc|check-types|types)\b)")),
    ("lint", re.compile(
        r"^(ruff( check)?(?! format)|flake8|pylint|eslint|golangci-lint|cargo clippy|rubocop|shellcheck|"
        r"(npm|pnpm|yarn|bun) (run )?lint[\w:-]*|make lint|biome (check|lint))\b")),
    ("format", re.compile(
        r"^(black|isort|prettier|ruff format|gofmt|cargo fmt|(npm|pnpm|yarn|bun) (run )?(format|fmt)[\w:-]*|"
        r"make (format|fmt))\b")),
    ("build", re.compile(
        r"^((npm|pnpm|yarn|bun) (run )?build[\w:-]*|cargo build|go build|make( build| all)?$|make build|"
        r"vite build|next build|python\d?(\.\d+)? -m build|(gradle|\./gradlew) (build|assemble)|mvn (package|install)|"
        r"swift build|dotnet build|tsc -b)\b")),
    ("run", re.compile(
        r"^((npm|pnpm|yarn|bun) (run )?(dev|start|serve|preview)\b|python\d?(\.\d+)? manage\.py runserver|"
        r"uvicorn |flask run|cargo run|go run |rails s(erver)?\b)")),
    ("install", re.compile(
        r"^((uv )?pip install|uv sync|uv pip install|(npm|pnpm|yarn|bun) (install|ci|i)\b|yarn$|poetry install|"
        r"pipenv install|bundle install|go mod (download|tidy)|cargo fetch)")),
)


@dataclass
class Command:
    i: int                  # position in the run's call list
    call_id: str
    tool: str
    raw: str                # the whole command line as run
    cwd: str                # "." or the folder from leading `cd x &&`
    main: str               # the program part: wrappers kept, cd / pipes / redirects dropped
    category: str | None
    exit_code: int | None
    outcome: str
    error_line: str = ""    # first line that explains an env / usage error


@dataclass
class CodingRun:
    run: Run
    commands: list[Command] = field(default_factory=list)
    edits: list[str] = field(default_factory=list)       # paths, in order, repeats kept
    edit_calls: list[int] = field(default_factory=list)  # call index of each edit
    committed: bool = False                              # a git_commit call succeeded

    def verified(self) -> bool:
        """A test or typecheck command passed after the last edit."""
        if not self.edit_calls:
            return False
        last = self.edit_calls[-1]
        return any(c.i > last and c.outcome == "ok" and c.category in ("test", "typecheck") for c in self.commands)


def exit_code_of(tool: str, result: str) -> int | None:
    if tool == "run_tests":
        m = _RUN_TESTS_RE.search(result)
        return None if m is None else (0 if m.group(1) == "PASSED" else 1)
    for rx in _EXIT_RES:
        m = rx.search(result)
        if m:
            return int(m.group(1))
    if tool == "terminal_run" and result.startswith("[terminal ") and "still running" not in result[:200]:
        return 0            # terminal_run adds "Exit code: N" only when N != 0
    return None


def _first_line(rx: re.Pattern[str], text: str) -> str:
    m = rx.search(text)
    if not m:
        return ""
    start = text.rfind("\n", 0, m.start()) + 1
    end = text.find("\n", m.end())
    return text[start:end if end != -1 else None].strip()[:160]


def classify(category: str | None, exit_code: int | None, result: str) -> tuple[str, str]:
    """``(outcome, error_line)`` for one command's result."""
    if exit_code is None:
        return "unknown", ""
    line = _first_line(_SHELL_MISSING_RE, result)
    if line or exit_code in (126, 127):
        return "env_error", line or f"exit code {exit_code}"
    if exit_code == 0:
        return "ok", ""
    if category in ("test", "typecheck", "lint") and _TEST_RAN_RE.search(result) and not _ENV_RE.search(
            result[:1500]):
        return "test_failure", ""
    if category in ("test", "typecheck", "lint"):
        line = _first_line(_BAD_TARGET_RE, result)
        if line:
            return "usage_error", line
    line = _first_line(_ENV_RE, result)
    if line:
        return "env_error", line
    line = _first_line(_USAGE_RE, result)
    if line:
        return "usage_error", line
    return "failed", ""


def _strip_wrappers(toks: list[str]) -> list[str]:
    changed = True
    while changed and toks:
        changed = False
        while toks and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[0]):     # env assignments
            toks = toks[1:]
            changed = True
        for w in _WRAPPERS:
            if tuple(toks[:len(w)]) == w:
                toks = toks[len(w):]
                while toks and toks[0].startswith("-"):     # wrapper flags, e.g. `uv run --frozen`
                    toks = toks[1:]
                changed = True
                break
        if toks and re.search(r"(^|/)\.?venv/bin/", toks[0]):
            toks = [toks[0].rsplit("/", 1)[-1], *toks[1:]]
            changed = True
    return toks


def category_of(main: str) -> str | None:
    try:
        toks = shlex.split(main)
    except ValueError:
        return None
    core = " ".join(_strip_wrappers(toks))
    for name, rx in _CATEGORY_RULES:
        if rx.match(core):
            return name
    return None


_SPLIT_RE = re.compile(r"\s*(?:&&|;)\s*")
_TAIL_RE = re.compile(r"\s*(?:\|(?!\|)|2>&1|>{1,2}\s*\S+|<\s*\S+).*$", re.S)


# Benchmark harnesses that run each command through a wrapper script: the inner command is the one to learn.
_BENCH_WRAPPER_RE = re.compile(r"^\s*\./\.swe/run\s+(.+)$", re.S)


def unwrap(raw: str) -> str:
    m = _BENCH_WRAPPER_RE.match(raw)
    if not m:
        return raw
    try:
        parts = shlex.split(m.group(1))
    except ValueError:
        return raw
    return parts[0] if len(parts) == 1 else " ".join(parts)


def split_command(raw: str) -> tuple[str, list[str]]:
    """``cd app && npm test 2>&1 | tail`` → ``("app", ["npm test"])``. Only leading ``cd`` sets the folder."""
    raw = unwrap(raw)
    cwd = "."
    parts = [p for p in _SPLIT_RE.split(raw.strip()) if p]
    while parts and re.match(r"^cd\s+\S+$", parts[0]):
        target = parts.pop(0).split(None, 1)[1].strip("'\"")
        cwd = target if cwd == "." else f"{cwd}/{target}"
    mains = [_TAIL_RE.sub("", p).strip() for p in parts]
    return cwd, [m for m in mains if m]


def parse(run: Run) -> CodingRun:
    out = CodingRun(run=run)
    for i, call in enumerate(run.calls):
        tool, args, result = call["tool"], call.get("args") or {}, call.get("result") or ""
        if tool in EDIT_TOOLS:
            path = str(args.get("file_path") or args.get("path") or "")
            if path and not result.lower().startswith(("error", "blocked")):
                out.edits.append(path)
                out.edit_calls.append(i)
            continue
        if tool == "git_commit" and result.startswith("Committed "):
            out.committed = True
            continue
        if tool not in SHELL_TOOLS:
            continue
        raw = str(args.get("command") or "").strip()
        if tool == "run_tests":
            first = result.split("\n", 1)[0]
            raw = first[2:].strip() if first.startswith("$ ") else raw
        if not raw:
            continue
        code = exit_code_of(tool, result)
        cwd, mains = split_command(raw)
        if not mains:
            continue
        # A chain's exit code is the last part's. Earlier parts are known to work only when the whole chain
        # passed cleanly; when the output says something could not run, no part is credited.
        chain_outcome, chain_err = classify(category_of(mains[-1]), code, result)
        for j, main in enumerate(mains):
            if j < len(mains) - 1 and chain_outcome != "ok":
                continue
            if len(mains) > 1 and code == 0 and chain_outcome != "ok":
                outcome, err = "unknown", ""
            else:
                outcome, err = chain_outcome, chain_err
            out.commands.append(Command(i=i, call_id=str(call.get("id") or i), tool=tool, raw=raw, cwd=cwd,
                                        main=main, category=category_of(main), exit_code=code, outcome=outcome,
                                        error_line=err))
    return out
