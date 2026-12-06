from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda

from langgraph_evals.cassette import CassetteMissError
from langgraph_evals.config import RecordMode, reset_config
from langgraph_evals.judge import StructuredLLMJudge
from langgraph_evals.models import JudgeVerdict, TokenUsage, ToolCallRecord, TurnRecord
from langgraph_evals.session import EvalSession


class _CountingRunner:
    def __init__(self, turns: list[TurnRecord]) -> None:
        self._turns = turns
        self.calls: int = 0
        self.received_configs: list[dict[str, Any] | None] = []

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        self.received_configs.append(config)
        record = self._turns[self.calls]
        self.calls += 1
        return record


class _CountingJudge:
    def __init__(self, passed: bool = True, reason: str = "ok", judge_id: str = "counting-judge") -> None:
        self._passed = passed
        self._reason = reason
        self._judge_id = judge_id
        self.calls: int = 0

    @property
    def judge_id(self) -> str:
        return self._judge_id

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict:
        self.calls += 1
        return JudgeVerdict(
            passed=self._passed, score=1.0 if self._passed else 0.0, reason=self._reason, judge_id=self._judge_id
        )


class _StructuredFakeChatModel(BaseChatModel):
    verdict_payload: dict[str, Any]
    model_name: str = "fake-judge-model"

    @property
    def _llm_type(self) -> str:
        return "structured-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        payload = self.verdict_payload
        return RunnableLambda(lambda _messages: schema.model_validate(payload))


@pytest.fixture(autouse=True)
def _clean_config() -> None:
    reset_config()


async def test_all_deterministic_assertions_and_chaining(tmp_path: Path) -> None:
    turn1 = TurnRecord(
        prompt="hello",
        response_text='{"greeting": "hi"}',
        messages=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": '{"greeting": "hi"}'}],
        tool_calls=[],
        usage=TokenUsage(input=100, output=20, total=120),
        response_time_s=0.4,
    )
    turn2 = TurnRecord(
        prompt="search python jobs",
        response_text="Found 2 jobs",
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": '{"greeting": "hi"}'},
            {"role": "user", "content": "search python jobs"},
            {"role": "assistant", "content": "Found 2 jobs"},
        ],
        tool_calls=[
            ToolCallRecord(id="tc1", name="job_search_tool", args={"q": "python"}, output="2 jobs", status="ok"),
            ToolCallRecord(id="tc2", name="rank_jobs", args={"top": 2}, output="ranked", status="ok"),
        ],
        usage=TokenUsage(input=200, output=50, total=250),
        response_time_s=0.5,
        interrupt={"id": "int-1", "kind": "confirm_apply", "value": {"kind": "confirm_apply"}},
    )
    runner = _CountingRunner([turn1, turn2])

    with EvalSession(runner, cassette=tmp_path / "sess.json") as session:
        session.assert_not_prompted()

        await session.prompt("hello")
        (
            session.assert_prompted(times=1)
            .assert_prompt("hello")
            .assert_prompt(lambda p: p.startswith("hel"))
            .assert_text_response()
            .assert_response("greeting")
            .assert_response(lambda r: "hi" in r)
            .assert_json()
            .assert_tool_not_called(["job_search_tool"])
            .assert_not_interrupted()
            .assert_response_time_lt(1.0)
            .assert_tokens(lambda u: u.where("input", "<=", 100))
        )

        await session.prompt("search python jobs")
        (
            session.assert_prompted()
            .assert_prompted(times=2)
            .assert_tool_called("job_search_tool", lambda tc: tc.args.get("q") == "python")
            .assert_tool_not_called(["delete_account"])
            .assert_follow_trajectory(["job_search_tool", "rank_jobs"], mode="exact")
            .assert_follow_trajectory(["job_search_tool", "rank_jobs"], mode="in_order")
            .assert_follow_trajectory(["rank_jobs"], mode="subset")
            .assert_response_time_lt(1.0)
            .assert_tokens(lambda u: u.where("total", "==", 370))
            .assert_interrupted()
            .assert_interrupted(kind="confirm_apply")
        )

        with pytest.raises(AssertionError):
            session.assert_response_time_lt(0.8)

        with pytest.raises(AssertionError):
            session.assert_interrupted(kind="other_kind")

        session.reset().assert_not_prompted()


async def test_replay_makes_zero_calls_and_none_mode_raises_miss(tmp_path: Path) -> None:
    cassette = tmp_path / "replay.json"
    turn = TurnRecord(prompt="ping", response_text="pong")

    first_runner = _CountingRunner([turn])
    with EvalSession(first_runner, cassette=cassette, record_mode=RecordMode.ONCE) as s1:
        await s1.prompt("ping")
    assert first_runner.calls == 1

    second_runner = _CountingRunner([])
    with EvalSession(second_runner, cassette=cassette, record_mode=RecordMode.NONE) as s2:
        replayed = await s2.prompt("ping")
        assert replayed.response_text == "pong"
        with pytest.raises(CassetteMissError) as exc_info:
            await s2.prompt("unrecorded prompt")
    assert second_runner.calls == 0
    assert str(cassette) in str(exc_info.value)
    assert "unrecorded prompt" in str(exc_info.value)

    rewrite_runner = _CountingRunner([TurnRecord(prompt="ping", response_text="pong-v2")])
    with EvalSession(rewrite_runner, cassette=cassette, record_mode=RecordMode.REWRITE) as s3:
        updated = await s3.prompt("ping")
        assert updated.response_text == "pong-v2"
    assert rewrite_runner.calls == 1


async def test_judge_assertions_and_judge_cassette_replay(tmp_path: Path) -> None:
    cassette = tmp_path / "judged.json"
    runner = _CountingRunner([TurnRecord(prompt="hello", response_text="Hello! How can I help?")])
    judge = _CountingJudge(passed=True, reason="directly answers")

    with EvalSession(runner, cassette=cassette, judge=judge) as session:
        await session.prompt("hello")
        await session.assert_relevant()
        await session.assert_safe()
        await session.assert_satisfy("greets the user")
        await session.assert_response_judged("polite greeting")
        await session.assert_prompt_judged("user says hello")

    assert judge.calls == 5
    assert (tmp_path / "judged.judge.json").exists()

    replay_judge = _CountingJudge(passed=True)
    replay_runner = _CountingRunner([])
    with EvalSession(replay_runner, cassette=cassette, judge=replay_judge, record_mode=RecordMode.NONE) as session:
        await session.prompt("hello")
        await session.assert_relevant()
        await session.assert_safe()
        await session.assert_satisfy("greets the user")
        await session.assert_response_judged("polite greeting")
        await session.assert_prompt_judged("user says hello")

    assert replay_runner.calls == 0
    assert replay_judge.calls == 0


async def test_structured_llm_judge_and_missing_judge_error(tmp_path: Path) -> None:
    model = _StructuredFakeChatModel(verdict_payload={"passed": True, "score": 0.9, "reason": "clear"})
    judge = StructuredLLMJudge(model)
    assert judge.judge_id == "fake-judge-model"

    runner = _CountingRunner([TurnRecord(prompt="hi", response_text="hello")])
    with EvalSession(runner, cassette=tmp_path / "s.json") as session:
        await session.prompt("hi")
        with pytest.raises(RuntimeError, match="No judge configured"):
            await session.assert_relevant()
        await session.assert_relevant(judge=judge)


async def test_seeded_messages_and_interrupt_resume_config_forwarding(tmp_path: Path) -> None:
    turn1 = TurnRecord(
        prompt="apply",
        response_text="Confirm?",
        interrupt={"id": "int-42", "kind": "confirm"},
    )
    turn2 = TurnRecord(prompt="yes", response_text="Applied!")
    runner = _CountingRunner([turn1, turn2])

    with EvalSession(
        runner,
        cassette=tmp_path / "resume.json",
        messages=[{"role": "system", "content": "You are a career assistant."}],
    ) as session:
        first = await session.prompt("apply")
        assert first.interrupt is not None
        interruption_id = first.interrupt["id"]
        await session.prompt("yes", config={"configurable": {"interruption_id": interruption_id, "answer": "yes"}})

    assert runner.received_configs[1] == {"configurable": {"interruption_id": "int-42", "answer": "yes"}}
