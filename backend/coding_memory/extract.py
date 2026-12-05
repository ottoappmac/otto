"""Facts from one coding run: commands that work in the project, and fixes for commands that could not run.

Deterministic, no LLM. Every fact is backed by exit codes seen in the run.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath

from backend.coding_memory.trace import CodingRun, Command

# A test runner that ran (even with failures) proves the command works.
_WORKING = frozenset({"ok", "test_failure"})
FIX_LOOKAHEAD = 8
MAX_COMMAND_CHARS = 200
_SECRET_NAME_RE = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I)
# Paths that only exist on this machine or in one session (another checkout, a temp folder, a file-tool /links/
# path): such a command means nothing elsewhere.
_HOST_PATH_RE = re.compile(r"(^|[\s=:'\"])(/Users/|/home/|/private/|/tmp/|/var/folders/|/opt/homebrew/|~/|/links/)")
_PYTHON_RE = re.compile(r"(^|/)python[\d.]*$")
_PATHISH_RE = re.compile(r"(/|::|\.(py|ts|tsx|js|jsx|mjs|go|rs|rb|java|kt|swift|c|cc|cpp|h)$)")


@dataclass
class Fact:
    kind: str           # command | fix
    category: str
    key: str            # identity within the project
    text: str           # what the brief shows
    cwd: str
    command: str        # a runnable form, checked against the files before it is shown
    ok: bool            # this sighting worked (True) or could not run (False)
    call_id: str


def _safe(text: str) -> bool:
    """Nothing that looks like a credential is stored."""
    from backend.output_redactor import redact
    if redact(text) != text:
        return False
    for tok in text.split():
        name, sep, _ = tok.partition("=")
        if sep and _SECRET_NAME_RE.search(name):
            return False
    return True


def shape(main: str, category: str | None = None) -> str:
    """The command with run-specific arguments replaced: ``pytest -q tests/a.py::t -k foo`` →
    ``pytest -q <path> -k <expr>``. For a test command every positional argument after the runner is a target
    (``runtests.py basic.tests`` → ``runtests.py <target>``)."""
    try:
        toks = shlex.split(main)
    except ValueError:
        return main
    # The program keeps its name, and so does the script an interpreter runs (`python bin/test`).
    prog = next((n for n, t in enumerate(toks) if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t)), 0)
    keep = {prog}
    if prog + 1 < len(toks) and re.search(r"(^|/)(python[\d.]*|node|bash|sh|ruby|perl)$", toks[prog]) \
            and not toks[prog + 1].startswith("-"):
        keep.add(prog + 1)
    out: list[str] = []
    take_expr = False
    for n, t in enumerate(toks):
        if n in keep:
            out.append(shlex.quote(t) if (" " in t or not t) else t)
        elif take_expr:
            out.append("<expr>")
            take_expr = False
        elif t in ("-k", "-m", "-t", "--testNamePattern", "--grep", "-run") and not (
                t == "-m" and n > 0 and _PYTHON_RE.search(toks[n - 1])):     # `python -m pytest`: a module
            out.append(t)
            take_expr = True
        elif not t.startswith("-") and _PATHISH_RE.search(t) and "=" not in t:
            if not out or out[-1] != "<path>":
                out.append("<path>")
        elif (category == "test" and n > max(keep) and not t.startswith("-") and "=" not in t
              and not t.isdigit() and toks[n - 1] != "-m" and t not in ("test", "run", "exec")):
            if not out or out[-1] not in ("<path>", "<target>"):
                out.append("<target>")
        else:
            out.append(shlex.quote(t) if (" " in t or not t) else t)
    return " ".join(out)


def _relative(root: str, text: str) -> str:
    """The project root written as a relative path, only where it starts a path (not inside another one)."""
    root = root.rstrip("/")
    text = re.sub(rf"(?<![\w./-]){re.escape(root)}/", "", text)
    return re.sub(rf"(?<![\w./-]){re.escape(root)}(?![\w.-])", ".", text)


def _norm(cmd: Command, root: str) -> tuple[str, str] | None:
    """``(cwd, main)`` relative to the project, or None when the command should not be stored."""
    cwd = _relative(root, cmd.cwd) if cmd.cwd.startswith("/") else cmd.cwd
    if cwd.startswith(("/", "~", "..")):
        return None                                # ran outside the project
    cwd = str(PurePosixPath(cwd)) if cwd not in ("", ".") else "."
    main = _relative(root, cmd.main)
    if len(main) > MAX_COMMAND_CHARS or not _safe(main) or _HOST_PATH_RE.search(main):
        return None
    return cwd, main


def _in(cwd: str) -> str:
    return "" if cwd == "." else f" (in `{cwd}/`)"


def facts(crun: CodingRun, root: str) -> list[Fact]:
    out: list[Fact] = []
    cmds = [c for c in crun.commands if c.category]
    normed = {id(c): _norm(c, root) for c in cmds}
    for n, c in enumerate(cmds):
        nm = normed[id(c)]
        if nm is None:
            continue
        cwd, main = nm
        key = f"{c.category}|{cwd}|{shape(main, c.category)}"
        if c.outcome in _WORKING:
            out.append(Fact("command", c.category, key, shape(main, c.category), cwd, main, True, c.call_id))
            continue
        if c.outcome != "env_error":
            continue
        out.append(Fact("command", c.category, key, shape(main, c.category), cwd, main, False, c.call_id))
        for later in cmds[n + 1:n + 1 + FIX_LOOKAHEAD]:
            lnm = normed[id(later)]
            if lnm is None or later.category != c.category or later.outcome not in _WORKING:
                continue
            lcwd, lmain = lnm
            if (lcwd, shape(lmain, c.category)) == (cwd, shape(main, c.category)):
                break                              # the same command worked on retry: nothing to learn
            err = f": {_relative(root, c.error_line)}" if c.error_line else ""
            text = (f"`{shape(main, c.category)}`{_in(cwd)} could not run here{err}. "
                    f"`{shape(lmain, c.category)}`{_in(lcwd)} works.")
            if not _safe(text):
                break
            out.append(Fact("fix", c.category, f"fix|{cwd}|{shape(main, c.category)}", text, lcwd, lmain, True,
                            later.call_id))
            break
    return out


# ── recipes ─────────────────────────────────────────────────────────────────────────────────────────────────

MAX_RECIPE_FILES = 8
MAX_FAILURE_LINES = 4


def project_path(path: str, root: str) -> str | None:
    """A file tool path (``/links/<name>/a/b.py``) or a host path as a path relative to the project, or None when
    it is outside the project."""
    p = path.strip()
    if p.startswith("/links/"):
        parts = p.split("/")
        rel = "/".join(parts[3:])
    elif p.startswith(root.rstrip("/") + "/"):
        rel = p[len(root.rstrip("/")) + 1:]
    elif not p.startswith(("/", "~")):
        rel = p
    else:
        return None
    rel = str(PurePosixPath(rel)) if rel else ""
    return rel if rel and not rel.startswith("..") and rel != "." else None


def recipe(crun: CodingRun, root: str) -> dict | None:
    """What a run changed and how it was checked: files in first-edit order, the checks that passed after the
    last edit, and the commands that could not run. None when the run edited nothing in the project."""
    files: list[str] = []
    for path in crun.edits:
        rel = project_path(path, root)
        if rel and rel not in files and _safe(rel):
            files.append(rel)
    if not files:
        return None
    last = crun.edit_calls[-1] if crun.edit_calls else -1
    verify: list[str] = []
    failures: list[str] = []
    for c in crun.commands:
        nm = _norm(c, root)
        if nm is None:
            continue
        cwd, main = nm
        line = f"cd {cwd} && {shape(main, c.category)}" if cwd != "." else shape(main, c.category)
        if c.i > last and c.outcome == "ok" and c.category in ("test", "typecheck", "lint", "build"):
            if line not in verify:
                verify.append(line)
        elif c.outcome == "env_error" and c.error_line:
            err = _relative(root, c.error_line)
            if _safe(err) and len(failures) < MAX_FAILURE_LINES:
                failures.append(f"`{line}`: {err}")
    return {"files": files[:MAX_RECIPE_FILES], "more_files": max(0, len(files) - MAX_RECIPE_FILES),
            "verify": verify[:4], "failures": failures}


def render_recipe(intent: str, data: dict) -> str:
    files = ", ".join(f"`{f}`" for f in data["files"])
    if data.get("more_files"):
        files += f" and {data['more_files']} more"
    lines = [f"Recipe: {intent}", f"- Files changed: {files}"]
    if data.get("verify"):
        lines.append("- Checked with: " + "; ".join(f"`{v}`" for v in data["verify"]))
    return "\n".join(lines)
