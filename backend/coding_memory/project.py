"""Which project a folder is, and whether a stored command still fits the files on disk."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Project:
    id: str
    root: str
    remote: str | None
    name: str


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def normalize_remote(url: str) -> str:
    """``git@github.com:a/b.git``, ``https://user:tok@github.com/a/b`` → ``github.com/a/b``. Credentials dropped."""
    u = url.strip()
    u = re.sub(r"^[a-z+]+://", "", u)
    u = re.sub(r"^[^@/]+@", "", u)              # user[:token]@
    u = u.replace(":", "/", 1) if re.match(r"^[^/]+:[^/]", u) else u
    u = re.sub(r"\.git/?$", "", u).rstrip("/")
    return u.lower()


@lru_cache(maxsize=64)
def identify(host_path: str) -> Project:
    """The project for a mapped folder: the repo root and its ``origin`` remote when it has one.

    A re-cloned repo keeps its memory (same remote); two folders that are not the same repo never share it.
    """
    path = Path(host_path).expanduser().resolve()
    top = _git(path, "rev-parse", "--show-toplevel")
    root = Path(top).resolve() if top else path
    remote = _git(root, "config", "--get", "remote.origin.url")
    remote = normalize_remote(remote) if remote else None
    sub = path.relative_to(root).as_posix() if path != root else ""
    key = (remote or str(root)) + ("#" + sub if sub else "")
    pid = hashlib.sha1(key.encode()).hexdigest()[:16]
    return Project(id=pid, root=str(path), remote=remote, name=path.name)


# ── does a command still fit the files? ─────────────────────────────────────────────────────────────────────

_PKG_RUN_RE = re.compile(r"^(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?([\w:.-]+)")
_PKG_BUILTIN = frozenset({"install", "ci", "i", "add", "test", "start", "exec", "x", "dlx", "init", "run"})
_MAKE_RE = re.compile(r"^make\s+(?:-\S+\s+)*([\w.-]+)")


def _package_scripts(folder: Path) -> dict | None:
    try:
        data = json.loads((folder / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    scripts = data.get("scripts") if isinstance(data, dict) else None
    return scripts if isinstance(scripts, dict) else {}


def _make_targets(folder: Path) -> set[str] | None:
    for name in ("Makefile", "makefile", "GNUmakefile"):
        try:
            text = (folder / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        return set(re.findall(r"^([\w.-]+)\s*:(?!=)", text, re.M))
    return None


def _path_tokens(command: str) -> list[str]:
    try:
        toks = shlex.split(command)
    except ValueError:
        toks = command.split()
    out = []
    for t in toks:
        t = t.split("::", 1)[0]
        if t.startswith("-") or "=" in t or "<" in t or "*" in t or "$" in t:
            continue
        if "/" in t and not t.startswith(("http:", "https:")) and not t.startswith("/"):
            out.append(t)
    return out


def still_valid(root: str | Path, cwd: str, command: str) -> bool:
    """False when the files show the command can no longer work: its folder, an npm script, a make target, or a
    relative path it names is gone. Unknown is valid (exit codes retire it later)."""
    base = Path(root) / cwd if cwd and cwd != "." else Path(root)
    if not base.is_dir():
        return False
    m = _PKG_RUN_RE.match(command)
    if m and (m.group(1) not in _PKG_BUILTIN or command.split()[1:2] == ["run"]):
        scripts = _package_scripts(base)
        if scripts is None or m.group(1) not in scripts:
            return False
    m = _MAKE_RE.match(command)
    if m:
        targets = _make_targets(base)
        if targets is None or m.group(1) not in targets:
            return False
    elif command == "make" and _make_targets(base) is None:
        return False
    for t in _path_tokens(command):
        if not (base / t).exists():
            return False
    return True
