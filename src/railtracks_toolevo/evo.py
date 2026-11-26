"""`ToolEvo`: a model middleware that serves evolved tool texts, logs each tool call's outcome, and heals afterwards.

It sits on the agent's model call rather than on each tool, because that is the only place that both decides what
the model reads and sees every call with its outcome: each tool result comes back in the next call's history, keyed
by the call's id. See docs/design.md.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from railtracks import wrap_llm
from railtracks.llm import MessageHistory, ModelBase, Tool, ToolMessage
from railtracks.llm.middleware import ModelMiddleware
from railtracks.llm.response import Response

from . import heal
from .heal import Call, Decision
from .store import SpecStore

logger = logging.getLogger("railtracks_toolevo")

ERROR_PREFIX = "There was an error during tool execution"
KEEP_DECISIONS = 500


def raised(tool: str, result: str) -> bool:
    """The default failure test: the tool raised an exception."""
    return result.startswith(ERROR_PREFIX)


@dataclass
class HealEvent:
    """One healing attempt for one tool."""

    tool: str
    lesson: str
    verdict: heal.Verdict
    version: int | None
    cost_usd: float


class ToolEvo:
    """Evolves the descriptions of chosen tools from the agent's own failed calls.

    Attach `middleware` to an agent with `model_middleware=[evo.middleware]`. Tools not listed in `evolve` are frozen:
    their text is never changed, though the agent still sees them during replays.

    Args:
        model: The model the agent uses; replays must use the same one.
        evolve: The tools allowed to change, as functions, `function_node` results, node classes or names.
        path: The JSON file that keeps each tool's versions; evolved texts survive restarts.
        healer: The model that writes new texts; defaults to `model`.
        failed: Decides from a tool's name and result text whether a call failed; defaults to "the tool raised".
        background: Heal on a worker thread after each answer, so the answer is never delayed; False heals
            before the answer is returned.
        min_failures: New failed calls of a tool needed before a heal is tried.
        max_replays: Decisions replayed per pool (failed, worked) when gating a candidate.
        max_chars: Longest description the healer may write.
    """

    def __init__(
        self,
        model: ModelBase,
        evolve: Iterable[object],
        path: Path | str = "toolevo.json",
        *,
        healer: ModelBase | None = None,
        failed: Callable[[str, str], bool] = raised,
        background: bool = True,
        min_failures: int = 1,
        max_replays: int = 3,
        max_chars: int = 1200,
    ) -> None:
        self.store = SpecStore(path)
        self.events: list[HealEvent] = []
        self.calls: list[Call] = []
        self._model = model
        self._healer = healer or model
        self._evolve = {_tool_name(t) for t in evolve}
        self._failed = failed
        self._background = background
        self._min_failures = min_failures
        self._max_replays = max_replays
        self._max_chars = max_chars
        self._lock = threading.Lock()
        self._open: dict[str, Call] = {}
        self._decisions: list[Decision] = []
        self._used: set[str] = set()
        self._seeded: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="toolevo")
        self._futures: list[Future[None]] = []
        self.middleware: ModelMiddleware = wrap_llm(self._wrap, name="ToolEvo")
        atexit.register(self.wait)

    @property
    def spend_usd(self) -> float:
        """Model spend on healing so far (proposals and replays)."""
        return sum(e.cost_usd for e in self.events)

    def wait(self) -> None:
        """Block until every scheduled heal has finished."""
        while self._futures:
            self._futures.pop(0).result()

    async def _wrap(
        self,
        llm_call: Callable[
            [MessageHistory, type[BaseModel] | None, list[Tool] | None],
            Awaitable[Response],
        ],
        history: MessageHistory,
        schema: type[BaseModel] | None,
        tools: list[Tool] | None,
    ) -> Response:
        earlier = self._settle(history)
        served = [self._serve(t) for t in tools] if tools else tools
        response = await llm_call(history, schema, served)
        emitted = response.message.tool_calls
        if emitted and served:
            calls = [Call(c.identifier, c.name, dict(c.arguments)) for c in emitted]
            with self._lock:
                self._open.update((c.id, c) for c in calls)
                self._decisions.append(Decision(MessageHistory(list(history)), list(served), calls, earlier))
                del self._decisions[:-KEEP_DECISIONS]
        elif tools:
            await self._schedule()
        return response

    def _settle(self, history: MessageHistory) -> set[str]:
        """Fill in the outcome of every logged call answered in `history`; return the ids of calls it contains."""
        seen: set[str] = set()
        for message in history:
            if not isinstance(message, ToolMessage):
                continue
            answer = message.content
            seen.add(answer.identifier)
            with self._lock:
                call = self._open.pop(answer.identifier, None)
            if call is None:
                continue
            call.result = str(answer.result)
            call.failed = self._failed(call.tool, call.result)
            self.calls.append(call)
        return seen

    def _serve(self, tool: Tool) -> Tool:
        if tool.name not in self._evolve:
            return tool
        if tool.name not in self._seeded:
            if self.store.seed(tool.name, heal.text_of(tool)):
                logger.warning(
                    "%s: the text in code changed, so its evolved versions were dropped",
                    tool.name,
                )
            self._seeded.add(tool.name)
        text = self.store.current(tool.name)
        return heal.with_text(tool, text) if text else tool

    async def _schedule(self) -> None:
        if self._background:
            self._futures = [f for f in self._futures if not f.done()]
            self._futures.append(self._executor.submit(self._heal_all))
        else:
            await asyncio.to_thread(self._heal_all)

    def _heal_all(self) -> None:
        for tool in sorted(self._evolve):
            try:
                self._heal(tool)
            except Exception:
                logger.exception("%s: healing failed", tool)

    def _heal(self, tool: str) -> None:
        with self._lock:
            decisions = [d for d in self._decisions if all(c.failed is not None for c in d.calls)]
        _link_recoveries(decisions)
        failed = [(d, c) for d in decisions for c in d.calls if c.tool == tool and c.failed and c.id not in self._used]
        if len(failed) < self._min_failures:
            return
        good = [
            (d, c)
            for d in decisions
            for c in d.calls
            if c.tool == tool and not c.failed and not any(f.id in d.earlier for _, f in failed)
        ][-self._max_replays :]
        served = next((t for d in reversed(decisions) for t in d.tools if t.name == tool), None)
        text = self.store.current(tool)
        if served is None or text is None:
            return
        live = heal.with_text(served, text)
        shown, held = _split([x for x in failed if x[1].recovery], self._max_replays)
        if not held:
            return
        shown += [x for x in failed if not x[1].recovery]
        self._used.update(c.id for _, c in failed)
        proposal = heal.propose(
            self._healer,
            live,
            [c for _, c in shown],
            [c for _, c in good],
            self._max_chars,
        )
        if proposal is None:
            logger.info("%s: the healer proposed no usable change", tool)
            return
        candidate, lesson, cost = proposal
        verdict = heal.gate(self._model, tool, candidate, held, good)
        version = self.store.commit(tool, candidate, lesson)["version"] if verdict.accepted else None
        self.events.append(HealEvent(tool, lesson, verdict, version, cost + verdict.cost_usd))
        logger.info(
            "%s: %s v%s, fixed %g/%d, broke %d/%d (%d unstable): %s",
            tool,
            "committed" if version is not None else "rejected",
            version if version is not None else "-",
            verdict.fixes,
            verdict.tried_fixes,
            verdict.breaks,
            verdict.tried_breaks,
            verdict.unstable,
            lesson,
        )


def _link_recoveries(decisions: list[Decision]) -> None:
    """Point each failed call at the first later call of the same tool, in the same conversation, that worked."""
    for i, decision in enumerate(decisions):
        for call in decision.calls:
            if not call.failed or call.recovery:
                continue
            call.recovery = next(
                (
                    c
                    for later in decisions[i + 1 :]
                    if call.id in later.earlier
                    for c in later.calls
                    if c.tool == call.tool and c.failed is False
                ),
                None,
            )


def _split(
    recovered: list[tuple[Decision, Call]], max_replays: int
) -> tuple[list[tuple[Decision, Call]], list[tuple[Decision, Call]]]:
    """Failures shown to the healer and failures held out for the gate.

    With four or more, the newer half is held out so a text is never scored on the calls it was written from; with
    fewer, the same calls serve both (see docs/design.md, Known limits).
    """
    if len(recovered) >= 4:
        half = len(recovered) // 2
        return recovered[:half], recovered[half:][:max_replays]
    return list(recovered), recovered[-max_replays:]


def _tool_name(tool: object) -> str:
    if isinstance(tool, str):
        return tool
    info = getattr(tool, "tool_info", None) or getattr(getattr(tool, "node_type", None), "tool_info", None)
    if callable(info):
        result = info()
        if isinstance(result, Tool):
            return result.name
    name = getattr(tool, "__name__", None)
    if not isinstance(name, str):
        raise TypeError(f"cannot tell the tool name of {tool!r}")
    return name
