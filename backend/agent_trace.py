"""Read a persisted session transcript and split it into agent runs. Shared by the memory systems.

Input is the session transcript (``{session_id}.messages.json``, one JSON row per line, or the list the sessions API
returns): rows of type ``user``, ``agent``, ``tool_call`` (``content`` = tool name, ``metadata.args``,
``metadata.tool_call_id``) and ``tool_result`` (``content`` = result text, ``metadata.tool_call_id``). Rows made by a
delegated agent carry ``metadata.subagent`` (``"browser-agent #2"``); the orchestrator's ``task`` call that started
it holds the instruction (``args.description``) and the agent (``args.subagent_type``). The n-th ``task`` call for
an agent type is that type's ``#n`` run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class Run:
    """One agent run inside a session: a delegated ``task`` run, or the session's own agent when it ran directly."""
    session_id: str
    subagent_tag: str             # "browser-agent #2", or the agent name for a direct-agent session
    agent: str
    task_text: str
    final_text: str
    calls: list[dict[str, Any]] = field(default_factory=list)   # {tool, args, id, result, ts}


def load_rows(source: str | bytes | Iterable[dict]) -> list[dict[str, Any]]:
    """Rows from a JSONL text, a JSON list text, or an iterable of dicts."""
    if isinstance(source, (str, bytes)):
        text = source.decode() if isinstance(source, bytes) else source
        stripped = text.lstrip()
        if stripped.startswith("["):
            data = json.loads(stripped)
            return [r for r in data if isinstance(r, dict)]
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    rows.append(r)
        return rows
    return [r for r in source if isinstance(r, dict)]


def row_meta(row: dict) -> dict:
    m = row.get("metadata")
    return m if isinstance(m, dict) else {}


def row_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
    return "" if content is None else str(content)


def instruction(text: str) -> str:
    """The task itself from a harness prompt ("Task: <instruction>\n\n<screen, budget, rules>"); other text
    unchanged."""
    t = (text or "").strip()
    if t.lower().startswith("task:"):
        t = t[5:].strip()
        return t.split("\n\n", 1)[0].strip()
    return t


def split_runs(rows: list[dict[str, Any]], session_id: str, *, agents: frozenset[str],
               direct_agent: str | None = None) -> list[Run]:
    """The runs of ``agents`` in one session, in the order they started.

    ``direct_agent``: the session's own agent when it ran one directly (Code sessions, benchmark sessions, "agent"
    mode). Its untagged rows are one run whose instruction is the first user message.
    """
    runs: dict[str, Run] = {}
    order: list[str] = []
    counters: dict[str, int] = {}
    pending_results: dict[str, dict] = {}
    task_calls: dict[str, tuple[str, str]] = {}      # tool_call_id -> (tag, agent)
    first_user = ""

    def _get(tag: str, agent: str, task_text: str = "") -> Run:
        if tag not in runs:
            runs[tag] = Run(session_id=session_id, subagent_tag=tag, agent=agent, task_text=task_text,
                            final_text="")
            order.append(tag)
        return runs[tag]

    for row in rows:
        rtype = row.get("type")
        meta = row_meta(row)
        tag = meta.get("subagent")
        if rtype == "user" and not first_user:
            first_user = row_text(row.get("content"))
        if rtype == "tool_call" and row.get("content") == "task" and not tag:
            args = meta.get("args") or {}
            agent = str(args.get("subagent_type") or "")
            counters[agent] = counters.get(agent, 0) + 1
            t = f"{agent} #{counters[agent]}"
            task_calls[str(meta.get("tool_call_id") or "")] = (t, agent)
            if agent in agents:
                _get(t, agent, str(args.get("description") or ""))
            continue
        if rtype == "tool_result" and not tag and meta.get("name") == "task":
            t, agent = task_calls.get(str(meta.get("tool_call_id") or ""), ("", ""))
            if t in runs:
                runs[t].final_text = row_text(row.get("content"))
            continue
        if tag:
            agent = str(tag).split(" #", 1)[0]
            if agent not in agents:
                continue
            run = _get(str(tag), agent)
        elif direct_agent in agents:
            run = _get(direct_agent, direct_agent)
        else:
            continue
        if rtype == "tool_call":
            call = {"tool": str(row.get("content") or meta.get("name") or ""),
                    "args": meta.get("args") if isinstance(meta.get("args"), dict) else {},
                    "id": str(meta.get("tool_call_id") or ""), "result": None, "ts": row.get("ts")}
            run.calls.append(call)
            if call["id"]:
                pending_results[call["id"]] = call
        elif rtype == "tool_result":
            cid = str(meta.get("tool_call_id") or "")
            call = pending_results.pop(cid, None)
            if call is None:
                for c in reversed(run.calls):
                    if c["result"] is None:
                        call = c
                        break
            if call is not None:
                call["result"] = row_text(row.get("content"))
        elif rtype == "agent" and (tag or direct_agent in agents):
            run.final_text = row_text(row.get("content")) or run.final_text

    for run in runs.values():
        if not run.task_text and run.subagent_tag == direct_agent:
            run.task_text = instruction(first_user)
    return [runs[t] for t in order if runs[t].calls]
