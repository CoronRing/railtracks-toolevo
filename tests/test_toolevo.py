"""Offline tests: a stub model stands in for the provider, so no API key or spend is needed."""

from pathlib import Path

from pydantic import BaseModel
from railtracks.llm import (
    AssistantMessage,
    MessageHistory,
    Tool,
    ToolCall,
    ToolMessage,
    ToolResponse,
    UserMessage,
)
from railtracks.llm.response import MessageInfo, Response

from railtracks_toolevo import SpecStore, ToolEvo
from railtracks_toolevo.evo import ERROR_PREFIX
from railtracks_toolevo.heal import Patch

WEATHER = Tool(
    "get_weather",
    "Get the weather.",
    {"type": "object", "properties": {"city": {"type": "string", "description": "The city."}}},
)
CLOCK = Tool(
    "get_time",
    "Get the time.",
    {"type": "object", "properties": {"city": {"type": "string", "description": "The city."}}},
)
FIXED = "Get the weather. Write the city as 'City, CC'."


def _response(content: object) -> Response:
    return Response(AssistantMessage(content), MessageInfo(total_cost=0.001))


def _calls(*calls: tuple[str, str, str]) -> Response:
    return _response([ToolCall(identifier=i, name=n, arguments={"city": c}) for i, n, c in calls])


class StubModel:
    """Answers healer prompts with a fixed patch and replays by what the weather description says."""

    def __init__(self) -> None:
        self.replays = 0

    def structured(self, messages: MessageHistory, schema: type[BaseModel]) -> Response:
        return _response(Patch(description=FIXED, params=[], lesson="Cities need a country code."))

    def chat_with_tools(self, messages: MessageHistory, tools: list[Tool]) -> Response:
        self.replays += 1
        weather = next(t for t in tools if t.name == "get_weather")
        return _calls(("r", "get_weather", "Paris, FR" if "City, CC" in weather.detail else "Paris"))


async def _conversation(evo: ToolEvo, first: str) -> list[list[Tool]]:
    """Play one conversation: a failed call, its recovery, a final answer; return the tools served each turn."""
    served: list[list[Tool]] = []
    replies = iter([_calls(("a", "get_weather", first)), _calls(("b", "get_weather", "Paris, FR")), _response("Rain.")])

    async def llm_call(history: MessageHistory, schema: object, tools: list[Tool] | None) -> Response:
        served.append(tools or [])
        return next(replies)

    history = MessageHistory([UserMessage("Weather in Paris?")])
    for result_of in (None, ("a", f"{ERROR_PREFIX}: ValueError('use City, CC')"), ("b", "Paris: rain")):
        if result_of:
            history.append(ToolMessage(ToolResponse(identifier=result_of[0], name="get_weather", result=result_of[1])))
        await evo._wrap(llm_call, MessageHistory(list(history)), None, [WEATHER, CLOCK])
    return served


async def test_failed_call_heals_and_next_turn_reads_new_text(tmp_path: Path) -> None:
    model = StubModel()
    evo = ToolEvo(model, evolve=["get_weather"], path=tmp_path / "spec.json", background=False)  # type: ignore[arg-type]

    served = await _conversation(evo, "Paris")

    assert [c.failed for c in evo.calls] == [True, False]
    assert evo.events[-1].version == 1
    assert evo.events[-1].verdict.fixes == 1.0
    assert evo.store.current("get_weather") == {"description": FIXED, "params": {"city": "The city."}}
    assert served[0][0].detail == "Get the weather."
    next_turn = await _conversation(evo, "Paris, FR")
    assert next_turn[0][0].detail == FIXED
    assert next_turn[0][1].detail == "Get the time."


async def test_frozen_tool_is_never_rewritten(tmp_path: Path) -> None:
    evo = ToolEvo(StubModel(), evolve=["get_time"], path=tmp_path / "spec.json", background=False)  # type: ignore[arg-type]

    await _conversation(evo, "Paris")

    assert evo.events == []
    assert evo.store.current("get_weather") is None


async def test_patch_that_does_not_change_the_decision_is_rejected(tmp_path: Path) -> None:
    class Stubborn(StubModel):
        def chat_with_tools(self, messages: MessageHistory, tools: list[Tool]) -> Response:
            return _calls(("r", "get_weather", "Paris"))

    evo = ToolEvo(Stubborn(), evolve=["get_weather"], path=tmp_path / "spec.json", background=False)  # type: ignore[arg-type]

    await _conversation(evo, "Paris")

    assert evo.events[-1].version is None
    assert evo.store.current("get_weather") == {"description": "Get the weather.", "params": {"city": "The city."}}


def test_store_reverts_and_restarts_when_code_text_changes(tmp_path: Path) -> None:
    store = SpecStore(tmp_path / "spec.json")
    original = {"description": "Get the weather.", "params": {"city": "The city."}}
    store.seed("get_weather", original)
    store.commit("get_weather", {"description": FIXED, "params": {"city": "The city."}}, "lesson")

    assert SpecStore(store.path).current("get_weather")["description"] == FIXED
    assert store.revert("get_weather", 0)["version"] == 2
    assert store.current("get_weather") == original
    assert store.seed("get_weather", {"description": "New text.", "params": {}}) is True
    assert [v["version"] for v in store.versions("get_weather")] == [0]
