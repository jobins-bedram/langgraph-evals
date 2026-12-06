# Getting Started

`langgraph-evals` is a standalone evaluation, cassette recording, and assertion framework for LangGraph agents. It depends only on `langchain-core`, `langgraph`, and `pydantic`.

## Installation

```bash
uv add langgraph-evals
```

Requires Python `>=3.12`.

## Start Directly From `create_agent`

Pass any compiled LangGraph graph — including `create_agent(...)` — directly to `expect(...)` and chain prompts, deterministic assertions, and async judge assertions in one awaitable expression:

```python
from langchain.agents import create_agent
from langgraph_evals import StructuredLLMJudge, configure, expect

agent = create_agent(model="google_genai:gemini-4-hydrogen", tools=[job_search_tool])
configure(judge=StructuredLLMJudge(my_judge_chat_model))


async def test_router_agent() -> None:
    await (
        expect(agent, cassette="router.json")
        .prompt("hello")
        .assert_text_response()
        .assert_tool_not_called(["job_search_tool"])
        .assert_response_time_lt(5)
        .assert_relevant()
        .prompt("suggest python developer jobs")
        .assert_tool_called("job_search_tool")
        .assert_follow_trajectory(["job_search_tool"])
    )
```

`expect(...)` auto-wraps compiled graphs with `wrap_graph`, records to `router.json` and `router.judge.json` on the first run, and replays with zero model or judge calls on every subsequent run.

If you prefer an explicit context manager without creating a wrapper class, use `record(agent, "router.json")`:

```python
from langgraph_evals import record


async def test_router_agent_session() -> None:
    with record(agent, "router.json") as session:
        await session.prompt("hello")
        session.assert_text_response().assert_tool_not_called(["job_search_tool"])
```

## Making an Agent Class Recordable

For reusable agent classes, inherit from `RecordableMixin` on any class implementing `async def run_turn(self, messages, config=None) -> TurnRecord`:

```python
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage
from langgraph_evals import RecordableMixin, StructuredLLMJudge, TurnRecord, wrap_graph


class RouterAgent(RecordableMixin):
    default_judge = StructuredLLMJudge(my_judge_chat_model)

    def __init__(self) -> None:
        graph = create_agent(
            model="google_genai:gemini-4-hydrogen",
            tools=[job_search_tool],
        )
        self._runner = wrap_graph(graph)

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        return await self._runner.run_turn(messages, config)
```

## Writing Your First Recorded Test

```python
async def test_router_agent() -> None:
    with RouterAgent.record("router.json") as agent:
        await agent.prompt("hello")
        agent.assert_text_response()
        agent.assert_tool_not_called(["job_search_tool"])
        agent.assert_response_time_lt(5)
        await agent.assert_relevant()

        await agent.prompt("suggest python developer jobs")
        agent.assert_tool_called("job_search_tool")
        agent.assert_follow_trajectory(["job_search_tool"])
```

The first run calls your graph and judge once and saves `router.json` and `router.judge.json`. Every subsequent run replays from disk with zero model calls.
