# Getting Started

`langgraph-evals` is a standalone evaluation, cassette recording, and assertion framework for LangGraph agents. It depends only on `langchain-core`, `langgraph`, and `pydantic`.

## Installation

```bash
uv add langgraph-evals
```

Requires Python `>=3.12`.

## Wrapping a Graph or Agent

`wrap_graph` works with any compiled LangGraph graph — including agents created with LangChain v1's `create_agent`:

```python
from langchain.agents import create_agent
from langgraph_evals import wrap_graph

graph = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[job_search_tool],
    system_prompt="You are a helpful career assistant.",
)

runner = wrap_graph(graph)
turn = await runner.run_turn([{"role": "user", "content": "suggest python developer jobs"}])
```

It works identically with custom `StateGraph(...).compile()` graphs.

## Making an Agent Class Recordable

Inherit from `RecordableMixin` on any class that implements `async def run_turn(self, messages, config=None) -> TurnRecord`:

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
            model="openai:gpt-4.1-mini",
            tools=[job_search_tool],
            system_prompt="You are a helpful career assistant.",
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
