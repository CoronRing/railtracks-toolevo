"""Proposing a new tool text from logged calls, and gating it by replaying the model's decisions.

The gate follows DATE: a text change can only change which call the model emits, so only the decision is replayed
and no tool runs. Each replayed failure scores like a DATE flip: 1 when the decision now emits the call that later
worked in the same conversation, 0.5 when it no longer emits the failed call but its new call is unverified, 0 when
it repeats the failure. A call that worked first time is broken when the replayed decision no longer emits it; a
decision that already varies when replayed with the live text is unstable and is not counted.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

from pydantic import BaseModel
from railtracks.llm import MessageHistory, ModelBase, SystemMessage, Tool, UserMessage

from .store import ToolText

INSTRUCTIONS = """You maintain the description of one tool that an AI agent reads before calling it. The agent's calls to this tool failed, and you see the evidence: each failed call with the error it got, the call that worked afterwards when there was one, and some calls that worked first time.

Rewrite the description so a fresh agent reading it would make the working call on its first try.

Rules:
- Keep what the description already says unless the evidence shows it is wrong. Add the missing convention concisely, as short imperative lines.
- State only facts the evidence supports: formats, units, allowed values, required order of calls. Never guess.
- Stay general: no mention of the specific request (no city, object or user named in the evidence), no copied results.
- Rewrite a parameter's description only when its value convention caused the failure. Return every parameter in `params`.
- `lesson` is one plain line, at most 12 words, saying what was learned.
- The description must stay under {max_chars} characters."""

RESULT_CHARS = 400


class ParamText(BaseModel):
    """A parameter description in the healer's answer."""

    name: str
    description: str


class Patch(BaseModel):
    """The healer's answer."""

    description: str
    params: list[ParamText]
    lesson: str


@dataclass
class Call:
    """One tool call the model emitted, and its outcome once the tool answered."""

    id: str
    tool: str
    arguments: dict[str, object]
    result: str | None = None
    failed: bool | None = None
    recovery: Call | None = None


@dataclass
class Decision:
    """One model call that emitted tool calls: what the model saw, and what it called."""

    history: MessageHistory
    tools: list[Tool]
    calls: list[Call]
    earlier: set[str] = field(default_factory=set)


@dataclass
class Verdict:
    """Replay counts for one candidate text."""

    fixes: float = 0.0
    tried_fixes: int = 0
    breaks: int = 0
    tried_breaks: int = 0
    unstable: int = 0
    cost_usd: float = 0.0

    @property
    def accepted(self) -> bool:
        """Replayed failures score at least 0.5 on average, and no stable call that worked is broken."""
        return self.tried_fixes > 0 and 2 * self.fixes >= self.tried_fixes and self.breaks == 0


def text_of(tool: Tool) -> ToolText:
    """The text a tool carries."""
    return {
        "description": tool.detail,
        "params": {p.name: p.description for p in tool.parameters or []},
    }


def with_text(tool: Tool, text: ToolText) -> Tool:
    """A copy of `tool` that reads `text`; name and parameter schema are unchanged."""
    params = []
    for param in tool.parameters or []:
        clone = copy.copy(param)
        clone.description = text["params"].get(param.name, param.description)
        params.append(clone)
    return Tool(tool.name, text["description"], params)


def propose(
    model: ModelBase,
    tool: Tool,
    failures: list[Call],
    successes: list[Call],
    max_chars: int,
) -> tuple[ToolText, str, float] | None:
    """One candidate text, its lesson and the call's cost; None when the answer changes nothing or is too long."""
    payload = {
        "tool": {"name": tool.name, **text_of(tool)},
        "failed_calls": [
            {
                "arguments": c.arguments,
                "error": _clip(c.result),
                "worked_afterwards": c.recovery.arguments if c.recovery else None,
            }
            for c in failures
        ],
        "calls_that_worked_first_time": [{"arguments": c.arguments, "result": _clip(c.result)} for c in successes],
    }
    messages = MessageHistory(
        [
            SystemMessage(INSTRUCTIONS.replace("{max_chars}", str(max_chars))),
            UserMessage(json.dumps(payload, indent=1, default=str)),
        ]
    )
    response = model.structured(messages, Patch)
    patch = response.message.content
    cost = response.message_info.total_cost or 0.0
    if not isinstance(patch, Patch):
        return None
    old = text_of(tool)
    params = {p.name: p.description.strip() for p in patch.params if p.name in old["params"] and p.description.strip()}
    text: ToolText = {
        "description": patch.description.strip(),
        "params": {**old["params"], **params},
    }
    if not text["description"] or len(text["description"]) > max_chars or text == old:
        return None
    return text, patch.lesson.strip(), cost


def gate(
    model: ModelBase,
    tool: str,
    text: ToolText,
    failed: list[tuple[Decision, Call]],
    good: list[tuple[Decision, Call]],
) -> Verdict:
    """Replay each decision with `text` in place of the tool's live text and score fixes and breaks."""
    verdict = Verdict()
    for decision, call in failed:
        assert call.recovery is not None
        emitted = _replay(model, decision, tool, text, verdict)
        verdict.tried_fixes += 1
        if _same(call.recovery.arguments, emitted):
            verdict.fixes += 1.0
        elif not _same(call.arguments, emitted):
            verdict.fixes += 0.5
    for decision, call in good:
        if not _same(call.arguments, _replay(model, decision, tool, None, verdict)):
            verdict.unstable += 1
            continue
        verdict.tried_breaks += 1
        verdict.breaks += not _same(call.arguments, _replay(model, decision, tool, text, verdict))
    return verdict


def _replay(
    model: ModelBase, decision: Decision, tool: str, text: ToolText | None, verdict: Verdict
) -> list[dict[str, object]]:
    """The arguments of each call to `tool` the decision emits now; `text` None replays the text it was made with."""
    tools = [with_text(t, text) if t.name == tool and text else t for t in decision.tools]
    response = model.chat_with_tools(decision.history, tools)
    verdict.cost_usd += response.message_info.total_cost or 0.0
    return [c.arguments for c in response.message.tool_calls if c.name == tool]


def _same(arguments: dict[str, object], emitted: list[dict[str, object]]) -> bool:
    return any(_norm(arguments) == _norm(e) for e in emitted)


def _norm(arguments: dict[str, object]) -> str:
    return json.dumps(
        {k: v.strip().casefold() if isinstance(v, str) else v for k, v in arguments.items()},
        sort_keys=True,
    )


def _clip(text: str | None) -> str:
    text = text or ""
    return text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + "..."
