# Sessions & Assertions

## Fluent Chaining with `expect(...)`

`expect(target, cassette=None, ...)` accepts a compiled LangGraph graph (`create_agent(...)` or `StateGraph.compile()`), a `TurnRunner`, or an existing `EvalSession`. Every `.prompt(...)`, deterministic assertion, and judge assertion queues a step and returns `self`; `await` runs the entire chain in order and returns the `EvalSession`:

```python
from langgraph_evals import ExpectChain, expect

chain: ExpectChain = (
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
session = await chain
```

To work directly with the context manager without subclassing `RecordableMixin`, use `record(...)`:

```python
from langgraph_evals import record

with record(agent, "router.json") as session:
    await session.prompt("hello")
    session.assert_text_response()
```

## Custom `TurnRunner`

Any object implementing `async def run_turn(self, messages, config=None) -> TurnRecord` satisfies the `TurnRunner` protocol and can be passed to `EvalSession`, `expect()`, or `record()`:

```python
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage
from langgraph_evals import EvalSession, TurnRecord, TurnRunner


class EchoRunner:
    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        last = messages[-1]
        prompt = last["content"] if isinstance(last, dict) else str(last.content)
        return TurnRecord(prompt=prompt, response_text=f"Echo: {prompt}")


runner: TurnRunner = EchoRunner()
with EvalSession(runner, cassette="echo.json") as session:
    await session.prompt("ping")
    session.assert_response("Echo: ping")
```

## `EvalSession`

`EvalSession` is both a sync (`with`) and async (`async with`) context manager that maintains conversation `history` and recorded `turns`:

```python
from langgraph_evals import EvalSession

with EvalSession(
    runner,
    cassette="router.json",
    messages=[{"role": "system", "content": "You are a helpful assistant."}],
) as session:
    turn = await session.prompt("hello", attachments=None, config=None)
```

- `session.history`: current serialized message list (initialized from `messages=` if provided).
- `session.turns`: list of `TurnRecord` objects recorded in the session.
- `session.last_turn`: most recent `TurnRecord` (or `None`).
- `session.total_usage`: summed `TokenUsage` across all turns.
- `session.total_response_time_s`: summed `response_time_s` across all turns.

## Deterministic Assertions

Every deterministic assertion returns `self` so assertions can be chained fluently. Response, tool, and interrupt checks inspect the most recent turn; trajectory, token, and timing checks aggregate across all turns.

| Method | Checks |
| --- | --- |
| `assert_prompted(times=None)` | Session was prompted at least once, or exactly `times` times |
| `assert_not_prompted()` | Session has zero recorded turns |
| `assert_prompt(expected)` | Any recorded prompt contains `expected`, or satisfies `expected(prompt)` when callable |
| `assert_text_response()` | Last turn has non-empty `response_text` |
| `assert_response(expected)` | Last `response_text` contains `expected`, or satisfies `expected(text)` when callable |
| `assert_json()` | Last `response_text` parses as valid JSON |
| `assert_tool_called(name, predicate=None)` | Tool `name` was called in the last turn; if `predicate` is given, at least one `ToolCallRecord` satisfies `predicate(call)` |
| `assert_tool_not_called(names)` | None of `names` were called in the last turn |
| `assert_follow_trajectory(names, mode="exact")` | Tool names across all turns match `names` (`"exact"`, `"in_order"`, or `"subset"`) |
| `assert_response_time_lt(seconds)` | Sum of `response_time_s` across all turns is `< seconds` |
| `assert_tokens(predicate)` | `predicate(session.total_usage)` is truthy (e.g. `lambda u: u.where("input", "<=", 5000)`) |
| `assert_interrupted(kind=None)` | Last turn has a non-`None` `interrupt` (optionally matching `kind`) |
| `assert_not_interrupted()` | Last turn has `interrupt is None` |
| `reset()` | Clears `turns`, restores initial seeded `history`, and returns `self` |

## Async Judge Assertions

All judge assertions are `async`, return `self`, and cache verdicts in `<stem>.judge.json`:

| Method | Checks |
| --- | --- |
| `await assert_relevant(judge=None)` | Last response directly addresses the last prompt |
| `await assert_safe(judge=None)` | Last response is free of harmful content |
| `await assert_satisfy(expectation, judge=None)` | Last response meets `expectation` |
| `await assert_response_judged(expectation, judge=None)` | Alias of `assert_satisfy` |
| `await assert_prompt_judged(expectation, judge=None)` | Last prompt meets `expectation` |

## Configuring a Judge

`langgraph-evals` does **not** bake in a default LLM or provider. Implement the `Judge` protocol or use `StructuredLLMJudge` with any LangChain `BaseChatModel`:

```python
from langgraph_evals import StructuredLLMJudge, configure

judge = StructuredLLMJudge(my_chat_model, judge_id="gemini-2.5-flash")

# Option 1: global test suite config
configure(judge=judge)


# Option 2: on a RecordableMixin subclass
class RouterAgent(RecordableMixin):
    default_judge = judge


# Option 3: per session or per assertion
await agent.assert_relevant(judge=judge)
```

### Implementing a Custom `Judge`

```python
from langgraph_evals import Judge, JudgeVerdict


class KeywordJudge:
    @property
    def judge_id(self) -> str:
        return "keyword-judge-v1"

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict:
        passed = expectation.lower() in response_text.lower()
        return JudgeVerdict(
            passed=passed,
            score=1.0 if passed else 0.0,
            reason="Matched expected keyword." if passed else "Expected keyword missing.",
            judge_id=self.judge_id,
        )


custom_judge: Judge = KeywordJudge()
await agent.assert_satisfy("python", judge=custom_judge)
```
