# Core Primitives

## Data Models

All models live in `langgraph_evals.models` and are Pydantic `BaseModel` subclasses for clean JSON serialization.

### `TurnRecord`

Represents one executed or replayed agent turn:

| Field | Type | Description |
| --- | --- | --- |
| `prompt` | `str` | User prompt text for this turn |
| `response_text` | `str` | Final assistant text response |
| `messages` | `list[dict[str, Any]]` | Serialized conversation messages |
| `tool_calls` | `list[ToolCallRecord]` | Tool invocations captured during the turn |
| `nodes_visited` | `list[str]` | Ordered LangGraph node names executed |
| `usage` | `TokenUsage` | Aggregated LLM token usage across all nodes |
| `response_time_s` | `float` | Wall-clock duration of the turn in seconds |
| `interrupt` | `dict[str, Any] \| None` | Captured LangGraph interrupt payload, if any |
| `raw` | `dict[str, Any] \| None` | JSON-safe snapshot of the final graph output |

### `ToolCallRecord`

| Field | Type | Description |
| --- | --- | --- |
| `id` | `str` | Tool call ID (from `ToolMessage.tool_call_id` or callback `run_id`) |
| `name` | `str` | Tool name |
| `args` | `dict[str, Any]` | Parsed tool input arguments |
| `output` | `Any` | Tool output or error message |
| `status` | `Literal["ok", "error"]` | Execution outcome |
| `duration_s` | `float` | Execution duration in seconds |

### `TokenUsage`

| Field | Type | Description |
| --- | --- | --- |
| `input` | `int` | Prompt/input tokens |
| `output` | `int` | Completion/output tokens |
| `total` | `int` | Total tokens |

Supports `+` for summing across turns and `.where(field, op, value)`:

```python
from langgraph_evals import TokenUsage

turn_1 = TokenUsage(input=120, output=45, total=165)
turn_2 = TokenUsage(input=80, output=35, total=115)
combined = turn_1 + turn_2

assert combined.total == 280
assert combined.where("input", "<=", 5000)
assert combined.where("total", "<", 8000)
```

Supported operators: `==`, `!=`, `<`, `<=`, `>`, `>=`.

### `JudgeVerdict`

| Field | Type | Description |
| --- | --- | --- |
| `passed` | `bool` | Whether the evaluated response/prompt passed |
| `score` | `float \| None` | Optional numeric score |
| `reason` | `str` | Concise judge explanation |
| `judge_id` | `str` | Identifier of the judge that produced the verdict |

### Constructing Models Directly

```python
from langgraph_evals import JudgeVerdict, TokenUsage, ToolCallRecord, TurnRecord

tool_call = ToolCallRecord(
    id="tc_1",
    name="job_search_tool",
    args={"query": "python"},
    output=[{"title": "Python Engineer"}],
    status="ok",
    duration_s=0.12,
)
turn = TurnRecord(
    prompt="Find python jobs",
    response_text="Found 1 Python Engineer role.",
    tool_calls=[tool_call],
    nodes_visited=["agent", "tools", "agent"],
    usage=TokenUsage(input=100, output=40, total=140),
    response_time_s=0.45,
)
verdict = JudgeVerdict(
    passed=True,
    score=0.95,
    reason="Directly answers with matching job results.",
    judge_id="custom-judge",
)
```

## `EvalCallbackHandler`

`EvalCallbackHandler` subclasses `langchain_core.callbacks.AsyncCallbackHandler`:

- Captures `on_tool_start`, `on_tool_end`, and `on_tool_error` with parsed arguments, output, status (`"ok"` or `"error"`), and elapsed duration.
- Captures `on_llm_end` and sums `usage_metadata` (with fallback to `llm_output["token_usage"]`) across all LLM calls in every graph node.

```python
from langgraph_evals import EvalCallbackHandler

handler = EvalCallbackHandler()
await compiled_graph.ainvoke(
    {"messages": [{"role": "user", "content": "Find python jobs"}]},
    config={"callbacks": [handler]},
)

print(handler.tool_calls)
print(handler.usage.total)
handler.reset()
```

## `wrap_graph` & `GraphRunner`

```python
from langgraph_evals import GraphRunner, wrap_graph

runner: GraphRunner = wrap_graph(
    compiled_graph,
    input_builder=None,
    output_extractor=None,
)

turn = await runner.run_turn([{"role": "user", "content": "Find python jobs"}])
print(turn.response_text, turn.nodes_visited, turn.tool_calls, turn.usage)
```

`GraphRunner.run_turn(messages, config=None)` streams the compiled graph using `astream_events(..., version="v2")`:

- Injects a fresh `EvalCallbackHandler` into `config["callbacks"]` without mutating caller config.
- Records every visited `langgraph_node` in execution order (including loops such as `["agent", "tools", "agent"]`).
- Extracts final assistant text, serialized messages, and LangGraph interrupts (from streamed `__interrupt__` chunks or `aget_state`).
