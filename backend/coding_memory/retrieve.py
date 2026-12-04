"""The project brief: a few lines on how this project is built and tested, shown once when a session starts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from backend.coding_memory.project import still_valid
from backend.coding_memory.store import Item
from backend.coding_memory.trace import CATEGORIES

RETIRE_AFTER_FAILURES = 2       # sightings in a row that could not run, after the last that worked
PER_CATEGORY = 2                # e.g. backend and frontend tests in different folders
MAX_FIXES = 3
HEADER = "- Known in this project (learned from earlier runs here, checked against the current files):"


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def usable(it: Item, root: str) -> bool:
    return (it.successes > 0 and it.failures_since_ok < RETIRE_AFTER_FAILURES
            and still_valid(root, it.cwd, it.command))


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else "?"


def _command_line(it: Item) -> str:
    where = "" if it.cwd == "." else f"cd {it.cwd} && "
    example = f" (e.g. `{it.command}`)" if "<" in it.text and it.command != it.text else ""
    times = "once" if it.successes == 1 else f"{it.successes} times"
    return f"  - {it.category}: `{where}{it.text}`{example}, worked {times}, last {_when(it.last_ok)}"


def select(items: list[Item], root: str) -> tuple[list[Item], list[Item]]:
    """``(commands, fixes)`` worth showing, best first."""
    ok = [it for it in items if usable(it, root)]
    rank = {c: n for n, c in enumerate(CATEGORIES)}
    commands: list[Item] = []
    for cat in CATEGORIES:
        mine = sorted((it for it in ok if it.kind == "command" and it.category == cat),
                      key=lambda it: (it.successes, it.last_ok or 0), reverse=True)
        seen_cwd: set[str] = set()
        for it in mine:
            if it.cwd not in seen_cwd and len(seen_cwd) < PER_CATEGORY:
                commands.append(it)
                seen_cwd.add(it.cwd)
    fixes = sorted((it for it in ok if it.kind == "fix"),
                   key=lambda it: (rank.get(it.category, 99), -(it.last_ok or 0)))[:MAX_FIXES]
    return commands, fixes


def brief(items: list[Item], root: str, *, max_tokens: int = 250) -> str:
    commands, fixes = select(items, root)
    if not commands and not fixes:
        return ""
    lines = [HEADER]
    used = _tokens(HEADER)
    for line in [_command_line(it) for it in commands] + [f"  - {it.text}" for it in fixes]:
        cost = _tokens(line)
        if used + cost > max_tokens:
            break
        lines.append(line)
        used += cost
    return "\n".join(lines) + "\n" if len(lines) > 1 else ""


# ── recall: recipes and lessons ─────────────────────────────────────────────────────────────────────────────

DENSE_WEIGHT, LEXICAL_WEIGHT, PATH_WEIGHT = 0.6, 0.2, 0.2
MAX_LESSONS = 2
RETIRE_MIN_USES = 3
RETIRE_FAILURE_RATE = 2 / 3
NOTHING = "No similar change is recorded for this project. Work it out from the code."


@dataclass
class Recall:
    text: str
    used: list[int] = field(default_factory=list)
    best_score: float | None = None


def _cos(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _prior(it: Item) -> float:
    """Items whose use keeps ending badly fall back, then retire."""
    return (it.uses - it.use_failures + 1) / (it.uses + 2)


def retired(it: Item) -> bool:
    return it.uses >= RETIRE_MIN_USES and it.use_failures / it.uses >= RETIRE_FAILURE_RATE


def recipe_still_fits(it: Item, root: str) -> bool:
    """A recipe whose files are gone describes a project that no longer exists."""
    return all((Path(root) / p).exists() for p in it.paths)


def recall(items: list[Item], *, query_vec: list[float], lexical: dict[int, float], paths: list[str], root: str,
           floor: float, max_tokens: int = 600) -> Recall:
    want = set(paths)
    scored = []
    for it in items:
        if it.kind not in ("recipe", "lesson") or retired(it):
            continue
        if it.kind == "recipe" and not recipe_still_fits(it, root):
            continue
        dense = _cos(query_vec, it.vector)
        if dense < floor:
            continue
        overlap = len(want & set(it.paths)) / len(it.paths) if want and it.paths else 0.0
        score = (DENSE_WEIGHT * dense + LEXICAL_WEIGHT * lexical.get(it.id, 0.0) + PATH_WEIGHT * overlap)
        scored.append((score * (0.5 + 0.5 * _prior(it)), it))
    scored.sort(key=lambda p: p[0], reverse=True)
    recipe = next((it for _, it in scored if it.kind == "recipe"), None)
    lessons = [it for _, it in scored if it.kind == "lesson"][:MAX_LESSONS]
    if recipe is None and not lessons:
        return Recall(NOTHING)
    parts: list[tuple[int, str]] = []
    if recipe:
        parts.append((recipe.id, f"{recipe.text}\n(id {recipe.id})"))
    for les in lessons:
        parts.append((les.id, f"- Check: {les.text} (id {les.id})"))
    lines = ["From earlier changes in this project. Confirm every path against the current tree; never copy "
             "values from them."]
    used, budget = [], max_tokens - _tokens(lines[0])
    for item_id, text in parts:
        if _tokens(text) > budget:
            break
        lines.append(text)
        used.append(item_id)
        budget -= _tokens(text)
    if not used:
        return Recall(NOTHING)
    return Recall("\n".join(lines), used, scored[0][0])
