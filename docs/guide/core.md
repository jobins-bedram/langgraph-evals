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
usage.where("input", "<=", 5000)
usage.where("total", "<", 8000)
```

Supported operators: `==`, `!=`, `<`, `<=`, `>`, `>=`.

### `JudgeVerdict`

| Field | Type | Description |
| --- | --- | --- |
| `passed` | `bool` | Whether the evaluated response/prompt passed |
| `score` | `float \| None` | Optional numeric score |
| `reason` | `str` | Concise judge explanation |
| `judge_id` | `str` | Identifier of the judge that produced the verdict |

## `EvalCallbackHandler`

`EvalCallbackHandler` subclasses `langchain_core.callbacks.AsyncCallbackHandler`:

- Captures `on_tool_start`, `on_tool_end`, and `on_tool_error` with parsed arguments, output, status (`"ok"` or `"error"`), and elapsed duration.
- Captures `on_llm_end` and sums `usage_metadata` (with fallback to `llm_output["token_usage"]`) across all LLM calls in every graph node.

## `wrap_graph`

```python
from langgraph_evals import wrap_graph

runner = wrap_graph(
    compiled_graph,
    input_builder=None,
    output_extractor=None,
)
```

`GraphRunner.run_turn(messages, config=None)` streams the compiled graph using `astream_events(..., version="v2")`:

- Injects a fresh `EvalCallbackHandler` into `config["callbacks"]` without mutating caller config.
- Records every visited `langgraph_node` in execution order (including loops such as `["agent", "tools", "agent"]`).
- Extracts final assistant text, serialized messages, and LangGraph interrupts (from streamed `__interrupt__` chunks or `aget_state`).
