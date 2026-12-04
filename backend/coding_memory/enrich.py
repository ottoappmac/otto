"""One optional LLM call per labelled run: a short intent for the recipe, and up to 3 lessons phrased as checks.

Without a model the intent is the task's first sentence with values stripped, and there are no lessons.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

LLMCall = Callable[[str], Awaitable[str]]
MAX_LESSONS = 3

PROMPT = """You write short notes about how a coding agent changed one software project, so a later agent working \
on the same project can do a similar change faster. Write about this project's conventions and checks, not about \
the specific bug.

Task the user gave:
{task}

Files changed: {files}
Checks that passed after the last edit: {verify}
Commands that could not run: {failures}
Outcome: {outcome}

Reply with JSON only:
{{"intent": "<one line, at most 12 words, what kind of change this was, no file names or values>",
  "lessons": ["<at most {max_lessons}; each one sentence phrased as a check to do, specific to this project>"]}}

{rule}
Lessons must be things a later agent could not see from one file: which other file must change with this one, \
which check catches mistakes here, which command to use instead of a broken one. No lessons is fine."""

SUCCESS_RULE = "The change worked: note what made it work that is not obvious."
FAILURE_RULE = ("The user undid this change or said it did not work. The cause may not be visible: say what to "
                "check next time, not what the agent should have written.")

_QUOTED_RE = re.compile(r"\"[^\"]{1,80}\"|'[^']{1,80}'|`[^`]{1,80}`")
_NUM_RE = re.compile(r"\b\d[\d,.:/-]*\b")
_URL_RE = re.compile(r"https?://\S+")


def fallback_intent(task: str) -> str:
    t = _URL_RE.sub("<url>", task or "")
    t = _QUOTED_RE.sub("<value>", t)
    t = _NUM_RE.sub("<n>", t)
    first = re.split(r"(?<=[.!?])\s|\n", t.strip(), maxsplit=1)[0]
    return (first[:117] + "…") if len(first) > 120 else (first or "change")


def build_prompt(task: str, data: dict, outcome: str) -> str:
    return PROMPT.format(task=(task or "")[:1500], files=", ".join(data.get("files") or []) or "(none)",
                         verify="; ".join(data.get("verify") or []) or "(none)",
                         failures="; ".join(data.get("failures") or []) or "(none)",
                         outcome=outcome, max_lessons=MAX_LESSONS,
                         rule=SUCCESS_RULE if outcome == "success" else FAILURE_RULE)


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


async def enrich(task: str, data: dict, outcome: str, llm: LLMCall | None) -> dict:
    """``{"intent": str, "lessons": [str]}``. Never raises."""
    out = {"intent": fallback_intent(task), "lessons": []}
    if llm is None:
        return out
    try:
        parsed = _parse(await llm(build_prompt(task, data, outcome)))
    except Exception:  # noqa: BLE001
        logger.debug("[codemem] enrichment call failed", exc_info=True)
        return out
    if not parsed:
        return out
    intent = str(parsed.get("intent") or "").strip()
    if intent:
        out["intent"] = intent[:120]
    lessons = parsed.get("lessons") if isinstance(parsed.get("lessons"), list) else []
    out["lessons"] = [str(x).strip()[:300] for x in lessons if str(x).strip()][:MAX_LESSONS]
    return out


async def default_llm() -> LLMCall | None:
    """The memory model Otto already configures; shared with the desktop memory's enrichment."""
    from backend.procedural_memory.enrich import default_llm as _shared
    return await _shared()
