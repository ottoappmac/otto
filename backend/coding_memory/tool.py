"""``recall_project_procedure``: recipes and lessons from earlier changes in the same project."""

from __future__ import annotations

import json
import logging
from typing import Any

from backend.coding_memory import service

logger = logging.getLogger(__name__)

TOOL_NAME = "recall_project_procedure"
DESCRIPTION = (
    "Look up how a similar change was made before in this project: which files changed together, which checks "
    "passed, and notes from earlier runs (including ones the user undid). Call it once at the start of a "
    "multi-file change, with the kind of change and any files you already know. Returns nothing when there is no "
    "close match. Confirm every path against the current tree."
)
PROMPT_LINE = (
    "- For a change like one made before in this project, you may call `recall_project_procedure` once at the "
    "start; confirm every path it names against the current tree.\n"
)


def _host_path(session_id: str | None) -> str | None:
    if not session_id:
        return None
    try:
        from backend.config import get_app_data_dir
        meta = json.loads((get_app_data_dir() / "sessions" / f"{session_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return service._host_path(meta)


def build_tools(agent_name: str | None, session_id: str | None) -> list[Any]:
    """The tool for a coding agent when recipes are served, else []."""
    try:
        if not service.recipes_served(agent_name):
            return []
    except Exception:  # noqa: BLE001
        logger.debug("[codemem] runtime unavailable", exc_info=True)
        return []
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class RecallArgs(BaseModel):
        task: str = Field("", description="The kind of change, generically: 'add a REST endpoint with a test'")
        paths: list[str] | None = Field(None, description="Files you already know the change touches")
        id: int | None = Field(None, description="An item id from an earlier answer, for its full detail")

    async def recall_project_procedure(task: str = "", paths: list[str] | None = None, id: int | None = None) -> str:
        if id is not None:
            return service.detail(id)
        host = _host_path(session_id)
        if host is None:
            return "No project folder is mapped."
        return await service.recall(host, task, paths, session_id=session_id)

    return [StructuredTool(name=TOOL_NAME, description=DESCRIPTION, args_schema=RecallArgs,
                           coroutine=recall_project_procedure, metadata={"coding_memory": True})]


def prompt_line(agent_name: str | None) -> str:
    try:
        return PROMPT_LINE if service.recipes_served(agent_name) else ""
    except Exception:  # noqa: BLE001
        return ""
