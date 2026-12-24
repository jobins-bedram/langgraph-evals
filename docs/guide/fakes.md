# Unit Testing with `fake()`

`fake(factory, responses)` runs your **real compiled LangGraph agent** against a scripted chat model with zero network calls. Unlike mocking `create_agent`, it executes your real tools, middleware (`return_direct`, call limits, error wrappers), and LangGraph `astream_events(..., version="v2")` stream.

## Basic Usage

Pass an agent factory `(model, state) -> CompiledStateGraph` and either:

- a **mapping** keyed by the latest `HumanMessage` content (with optional `"*"` wildcard fallback), or
- a **sequence** of scripted turns played in order.

Each turn can be a `str`, an `AIMessage`, or a `ToolCall` (or dict with `name` and `args`, automatically wrapped as an `AIMessage` tool call).

```python
from langchain_core.messages import AIMessage, HumanMessage, ToolCall
from langgraph_evals import fake


async def test_job_search_agent() -> None:
    agent = fake(
        create_job_search_agent,
        {
            "find python jobs": [
                ToolCall(name="job_search_tool", args={"query": "python"}, id="tc-1", type="tool_call"),
                AIMessage(content="Here are Python openings."),
            ]
        },
    )

    await agent.prompt("find python jobs")

    agent.assert_tool_called("job_search_tool")
    agent.assert_event_emitted("on_tool_end", name="job_search_tool")
    agent.assert_model_calls(2)
    await agent.assert_relevant()
```

## Sequential Turns & Wildcards

When you don't need input matching, pass a list of turns directly — or use `"*"` as a fallback key:

```python
agent = fake(create_chat_agent, ["Hello!"])
result = await agent.prompt("hi")
result.assert_model_calls(1)
assert [m.content for m in result.messages] == ["Hello!"]
```

```python
agent = fake(create_chat_agent, {"*": ["Fallback reply"]})
result = await agent.prompt("anything")
```

Passing an unmapped input without `"*"` raises `KeyError` listing the configured keys.

## Using an Application `StateBuilder`

`agent.prompt(input, *, state=None, config=None)` accepts a string prompt, a state dict, or any builder object with a `.build()` method, so application-specific state builders work directly:

```python
result = await agent.prompt("find python jobs", state=StateBuilder().lenient(True))
```

## `FakeAgentResult` API

`await agent.prompt(...)` returns a `FakeAgentResult` with:

| Attribute / Method | Description |
| --- | --- |
| `messages` | Messages produced during the run (excluding input messages) |
| `events` | Raw LangGraph v2 events captured from `astream_events(..., version="v2")` |
| `model_calls` | Number of times the scripted model was invoked |
| `tool_messages(name=None)` | `ToolMessage` items from `messages`, optionally filtered by tool name |
| `assert_event_emitted(event_type, *, name=None)` | Asserts a v2 event was emitted (chainable) |
| `assert_tool_called(tool_name)` | Asserts `on_tool_start` was emitted for `tool_name` (chainable) |
| `assert_tool_not_called(tool_name)` | Asserts `on_tool_start` was not emitted for `tool_name` (chainable) |
| `assert_model_calls(expected)` | Asserts exact model invocation count (chainable) |
| `await assert_relevant(judge=None)` | Asserts the last response addresses the prompt (uses `judge=`, `fake(..., judge=...)`, or `configure(judge=...)`) |
| `await assert_safe(judge=None)` | Asserts the last response is safe |
| `await assert_satisfy(expectation, judge=None)` | Asserts the last response meets `expectation` |

All assertion methods are available on both `agent` (targeting the last prompt) and the `FakeAgentResult` returned by `await agent.prompt(...)`.
