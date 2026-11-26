"""A broken weather tool that fixes its own description.

The backend wants "City, CC" but the description only says "The city.", so the agent's first call fails. After the
answer, ToolEvo writes the convention into the description, checks it by replaying the failed decision, and the next
question gets it right first time.

Run: uv run --group demo examples/weather.py   (needs OPENAI_API_KEY in the environment or a .env file)
"""

import logging
from pathlib import Path

import railtracks as rt
from dotenv import find_dotenv, load_dotenv

from railtracks_toolevo import ToolEvo

load_dotenv(find_dotenv(usecwd=True))
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("railtracks_toolevo").setLevel(logging.INFO)
logging.getLogger("RT").setLevel(logging.CRITICAL)  # hides the tool tracebacks the demo causes on purpose


def get_weather(city: str) -> str:
    """Get the weather.

    Args:
        city: The city.
    """
    name, _, country = city.partition(", ")
    if len(country) != 2 or not country.isupper():
        raise ValueError(f"Unknown location {city!r}. Use 'City, CC' with a two-letter country code, e.g. 'Paris, FR'.")
    return f"{name}: 18C, light rain"


def ask(question: str) -> None:
    before = len(evo.calls)
    answer = flow.invoke(question)
    calls = evo.calls[before:]
    print(
        f"\n> {question}\n{answer}\n  calls: {[c.arguments['city'] for c in calls]}, failed: {sum(c.failed for c in calls)}"
    )


spec = Path(__file__).with_name("weather.toolevo.json")
spec.unlink(missing_ok=True)

llm = rt.llm.OpenAILLM("gpt-6-luna")
evo = ToolEvo(llm, evolve=[get_weather], path=spec)
agent = rt.agent_node(
    "Weather",
    tool_nodes=[rt.function_node(get_weather)],
    llm=llm,
    system_message="Answer weather questions with the tool.",
    model_middleware=[evo.middleware],
)
flow = rt.Flow("weather", entry_point=agent)

ask("What's the weather in Paris?")
evo.wait()
ask("What's the weather in Tokyo?")
print(f"\nDescription now:\n{evo.store.current('get_weather')}\nHealing cost: ${evo.spend_usd:.4f}")
