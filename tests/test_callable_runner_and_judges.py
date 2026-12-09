from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from langgraph_evals import (
    FallbackJudge,
    JudgeVerdict,
    RecordableMixin,
    StructuredLLMJudge,
    wrap_callable,
)


@dataclass
class _FakeEvent:
    tool: str
    input: dict[str, Any]
    output: Any


@dataclass
class _FakeResult:
    response: str
    events: list[_FakeEvent]
    interrupt: dict[str, Any] | None = None


async def test_wrap_callable_strips_configurable_and_extracts_events() -> None:
    seen_configs: list[dict[str, Any]] = []

    async def fake_chat(messages: list[BaseMessage], config: dict[str, Any]) -> _FakeResult:
        seen_configs.append(config)
        return _FakeResult(
            response=f"echo:{messages[-1].content}",
            events=[_FakeEvent(tool="search", input={"q": "python"}, output=["a"])],
            interrupt={"kind": "ask_user"},
        )

    runner = wrap_callable(
        fake_chat,
        base_config={"configurable": {"thread_id": "t1", "user_id": 7}},
        strip_configurable=("thread_id",),
    )
    turn = await runner.run_turn([{"role": "user", "content": "hi"}], config={"configurable": {"thread_id": "t2"}})

    assert turn.prompt == "hi"
    assert turn.response_text == "echo:hi"
    assert [tc.name for tc in turn.tool_calls] == ["search"]
    assert turn.interrupt == {"kind": "ask_user"}
    assert "thread_id" not in seen_configs[0]["configurable"]
    assert seen_configs[0]["configurable"]["user_id"] == 7
    assert len(seen_configs[0]["callbacks"]) == 1


async def test_recordable_mixin_invoke_turn_delegates_to_callable_runner() -> None:
    class SimpleAgent(RecordableMixin):
        strip_configurable = ("thread_id",)

        async def invoke_turn(self, messages: list[BaseMessage], config: dict[str, Any]) -> _FakeResult:
            return _FakeResult(response="pong", events=[])

    agent = SimpleAgent()
    turn = await agent.run_turn([{"role": "user", "content": "ping"}], config={"configurable": {"thread_id": "x"}})
    assert turn.prompt == "ping"
    assert turn.response_text == "pong"


async def test_structured_llm_judge_accepts_lazy_model_factory() -> None:
    calls = 0

    class _FakeStructured:
        async def ainvoke(self, messages: Any) -> dict[str, Any]:
            return {"passed": True, "score": 0.9, "reason": "ok"}

    class _FakeModel:
        def with_structured_output(self, schema: type[BaseModel]) -> _FakeStructured:
            return _FakeStructured()

    def factory() -> Any:
        nonlocal calls
        calls += 1
        return _FakeModel()

    judge = StructuredLLMJudge(factory, judge_id="lazy-judge")
    assert calls == 0
    assert judge.judge_id == "lazy-judge"

    verdict = await judge.evaluate(kind="relevant", prompt="hi", response_text="hello", expectation="greet")
    assert calls == 1
    assert verdict.passed is True
    assert verdict.judge_id == "lazy-judge"


async def test_fallback_judge_catches_and_delegates() -> None:
    class _UnavailableError(RuntimeError):
        pass

    class _Primary:
        judge_id = "primary"

        async def evaluate(self, **kwargs: Any) -> JudgeVerdict:
            raise _UnavailableError("down")

    class _Backup:
        judge_id = "backup"

        async def evaluate(self, **kwargs: Any) -> JudgeVerdict:
            return JudgeVerdict(passed=True, score=0.8, reason="fallback", judge_id=self.judge_id)

    judge = FallbackJudge(_Primary(), _Backup(), catch=(_UnavailableError,))
    assert judge.judge_id == "primary"
    verdict = await judge.evaluate(kind="relevant", prompt="p", response_text="r", expectation="e")
    assert verdict.passed is True
    assert verdict.judge_id == "backup"
