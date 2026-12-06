# RecordableMixin & Faking

Any class that implements `async def run_turn(self, messages, config=None) -> TurnRecord` can inherit from `RecordableMixin` to expose `.record(...)` and `.fake(...)`.

## `cls.record(...)`

```python
with RouterAgent.record(
    "router.json",
    messages=[{"role": "system", "content": "Be concise."}],
    record_mode="once",
    fingerprint="v1",
) as agent:
    await agent.prompt("hello")
    agent.assert_text_response()
```

- Session kwargs (`record_mode`, `judge`, `fingerprint`, `cache_dir`, `caller_file`, `test_qualname`, `cassette_store`, `judge_store`) configure `EvalSession`.
- Any additional keyword arguments are forwarded to `cls(**agent_kw)`.
- If `judge` is not passed, `cls.default_judge` (if set) is used before falling back to `configure(judge=...)`.

## `cls.fake(responses, ...)`

`fake()` returns an `EvalSession` backed by an in-memory scripted runner with zero model calls. Each entry in `responses` can be:

- `str`: converted into an assistant text reply.
- `AIMessage`: preserves `content`, `tool_calls`, and `usage_metadata`.
- `TurnRecord`: returned directly with full control over `tool_calls`, `nodes_visited`, `interrupt`, and `usage`.

Prompting past the end of `responses` raises `RuntimeError`.

```python
from langchain_core.messages import AIMessage

with RouterAgent.fake(
    [
        "Hello! How can I help?",
        AIMessage(
            content="Here are 2 Python roles.",
            tool_calls=[{"id": "tc_1", "name": "job_search_tool", "args": {"query": "python"}}],
            usage_metadata={"input_tokens": 25, "output_tokens": 12, "total_tokens": 37},
        ),
    ]
) as agent:
    await agent.prompt("hello")
    agent.assert_text_response().assert_tool_not_called(["job_search_tool"])

    await agent.prompt("suggest python developer jobs")
    agent.assert_tool_called("job_search_tool")
    agent.assert_tokens(lambda u: u.where("total", "==", 37))
```
