# langgraph-evals

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://jobins-bedram.github.io/langgraph-evals/)

Evaluation, cassette recording, and assertion framework for LangGraph agents.

Depends only on `langchain-core`, `langgraph`, and `pydantic`.

**Documentation:** [https://jobins-bedram.github.io/langgraph-evals/](https://jobins-bedram.github.io/langgraph-evals/)

## Installation

```bash
uv add langgraph-evals
```

## Quickstart

Wrap any compiled LangGraph graph with `wrap_graph` and mix in `RecordableMixin` to get `.record(...)` and `.fake(...)` session handles:

```python
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage
from langgraph_evals import RecordableMixin, StructuredLLMJudge, TurnRecord, wrap_graph


class RouterAgent(RecordableMixin):
    default_judge = StructuredLLMJudge(my_judge_chat_model)

    def __init__(self) -> None:
        self._runner = wrap_graph(build_compiled_graph())

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        return await self._runner.run_turn(messages, config)
```

Record once, replay deterministically on subsequent runs with zero model or judge calls:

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

## Core Primitives

### Models (`langgraph_evals.models`)

- `TurnRecord`: `prompt`, `response_text`, `messages`, `tool_calls`, `nodes_visited`, `usage`, `response_time_s`, `interrupt`, `raw`.
- `ToolCallRecord`: `id`, `name`, `args`, `output`, `status` (`"ok" | "error"`), `duration_s`.
- `TokenUsage`: `input`, `output`, `total`, supports `+` and `.where(field, op, value)` where `field` is `"input" | "output" | "total"` and `op` is `"==" | "!=" | "<" | "<=" | ">" | ">="`.
- `JudgeVerdict`: `passed`, `score`, `reason`, `judge_id`.

### Callbacks & Graph Runner

- `EvalCallbackHandler(AsyncCallbackHandler)`: captures tool start/end/error events (args, outputs, status, timing) and accumulates LLM `usage_metadata` across all nodes.
- `wrap_graph(compiled_graph, *, input_builder=None, output_extractor=None) -> GraphRunner`: runs the graph via `astream_events(..., version="v2")`, capturing `langgraph_node` visits, tool calls, token usage, response text, and interrupts into a `TurnRecord`.

## Cassettes & Record Modes

### `CassetteStore` and `JudgeCassetteStore`

- Stored as pretty-printed JSON (`sort_keys=True`, `indent=2`, `ensure_ascii=False`).
- Turn cache key: `sha256` of canonical `{schema_version, history, prompt, attachments, fingerprint}`. Identical prompts with different conversation histories produce distinct keys.
- Judge verdicts are stored alongside the turn cassette at `<stem>.judge.json`, keyed by `sha256` of canonical `{kind, prompt, response_text, expectation, judge_id}`.

### Path Resolution

1. **Absolute path**: used as-is.
2. **Relative path**: resolved against configured `cache_dir` (via `configure(cache_dir=...)` or `EVAL_CACHE_DIR`), otherwise in a folder named after the calling test file, next to it: `tests/test_router.py` records `"router.json"` at `tests/test_router/router.json`.
3. **Omitted (`None`)**: `<cache_dir>/cassettes/<test_qualname>.json` if configured, otherwise `<test_file_dir>/<test_file_stem>/<test_qualname>.json`.

### Record Modes

| Mode | Behavior |
| --- | --- |
| `once` (default) | Replay on cache hit; run live and save on miss. |
| `none` | Replay only; raises `CassetteMissError` (naming cassette path and prompt) on miss. |
| `rewrite` | Always run live and overwrite the cassette entry. |

Selection precedence (highest to lowest):
1. Explicit `record_mode=` argument on `EvalSession` or `cls.record(...)`
2. `pytest --eval-record-mode=<once|none|rewrite>` (auto-registered via `pytest11` entry point) or `configure(record_mode=...)`
3. `EVAL_RECORD_MODE` environment variable
4. `RecordMode.ONCE`

## `EvalSession` & Assertions

`EvalSession` is a sync and async context manager (`with` / `async with`) that tracks multi-turn `history` and `turns`. Seed initial conversation history with `messages=[...]`, and pass per-turn `attachments=` or `config=` to `await session.prompt(...)`.

### Deterministic Assertions

All deterministic assertions return `self` for chaining. Response/tool/interrupt assertions inspect the most recent turn; trajectory, token, and response-time assertions aggregate across all turns in the session.

| Method | Checks |
| --- | --- |
| `assert_prompted(times=None)` | Prompted at least once, or exactly `times` times |
| `assert_not_prompted()` | Not prompted yet |
| `assert_prompt(expected)` | Any recorded prompt contains `expected` (or satisfies callable) |
| `assert_text_response()` | Last turn has non-empty `response_text` |
| `assert_response(expected)` | Last `response_text` contains `expected` (or satisfies callable) |
| `assert_json()` | Last `response_text` is valid JSON |
| `assert_tool_called(name, predicate=None)` | Tool `name` called in last turn (and at least one `ToolCallRecord` satisfies `predicate`) |
| `assert_tool_not_called(names)` | None of `names` called in last turn |
| `assert_follow_trajectory(names, mode="exact")` | Tool names across all turns match `names` (`"exact"`, `"in_order"`, or `"subset"`) |
| `assert_response_time_lt(seconds)` | Sum of `response_time_s` across all turns is `< seconds` |
| `assert_tokens(predicate)` | `predicate(total_usage)` is truthy (e.g. `lambda u: u.where("input", "<=", 5000)`) |
| `assert_interrupted(kind=None)` | Last turn has an interrupt (optionally matching `kind`) |
| `assert_not_interrupted()` | Last turn has no interrupt |
| `reset()` | Clears turns and restores seeded history; returns `self` |

### Async Judge Assertions

All judge assertions are `async`, return `self`, and cache verdicts in `<stem>.judge.json`:

| Method | Checks |
| --- | --- |
| `await assert_relevant(judge=None)` | Last response directly addresses the last prompt |
| `await assert_safe(judge=None)` | Last response is free of harmful content |
| `await assert_satisfy(expectation, judge=None)` | Last response meets `expectation` |
| `await assert_response_judged(expectation, judge=None)` | Alias of `assert_satisfy` |
| `await assert_prompt_judged(expectation, judge=None)` | Last prompt meets `expectation` |

No default LLM is baked in. Provide any `Judge` implementation (or `StructuredLLMJudge(base_chat_model)`) via:
- `judge=` on the assertion call
- `judge=` on `EvalSession(...)` or `cls.record(...)`
- `default_judge` on a `RecordableMixin` subclass
- `configure(judge=...)`

## Decision Agents

Any object with `questions()`, `state()` and `async classify()`, whose outcome has `as_dict()` and `probabilities()`, is a decision agent. It receives what it decides about in its constructor. Pass it straight to `expect()` or `record()` and evaluate it with `classify()` instead of `prompt(text)`:

```python
await (
    expect(RouterAgent(state), "router_decision.json")
    .classify()
    .assert_only_yes("weather")
    .assert_probability("weather", above=0.8)
    .assert_response_time_lt(10)
)
```

- `assert_decisions(**expected)` checks the named answers only.
- `assert_only_yes(*keys)` checks that exactly these yes/no answers are yes; `assert_only_yes()` means every answer is no.
- `assert_decision(key, value_or_predicate)` checks one answer.
- `assert_probability(key, above=..., below=...)` checks the model's confidence.

The cassette key is the agent's `state()` plus a hash of its questions, so changing a question's wording records again instead of replaying a stale answer.

An `async def turn(messages, config)` function is also a target, so a whole application turn can be recorded without a runner class.

## Faking Responses

### Unit Testing Agent Factories (`fake`)

`fake(factory, responses)` compiles and runs your real LangGraph agent against a scripted model (no network calls) while executing real tools, middleware, and `astream_events` v2 events. `responses` can be an input-keyed dict (with optional `"*"` fallback) or a sequential list of `str`, `AIMessage`, or `ToolCall` turns:

```python
from langchain_core.messages import AIMessage, HumanMessage, ToolCall
from langgraph_evals import fake

agent = fake(
    create_job_search_agent,
    {
        "find python": [
            ToolCall(name="job_search_tool", args={"query": "python"}, id="tc-1", type="tool_call"),
            AIMessage(content="Done"),
        ]
    },
)

result = await agent.run({"messages": [HumanMessage(content="find python")]})
result.assert_tool_called("job_search_tool").assert_model_calls(2)
```

### Faking `RecordableMixin` Sessions

`RecordableMixin.fake(responses, *, messages=None)` replays `str`, `AIMessage`, or `TurnRecord` items in order without calling a model, raising `RuntimeError` if prompted past the end:

```python
with RouterAgent.fake(["Hello!", "Found 2 Python jobs"]) as agent:
    await agent.prompt("hi")
    agent.assert_response("Hello!")
    await agent.prompt("python jobs")
    agent.assert_prompted(times=2)
```

## Development

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run basedpyright
uv run pytest
```
