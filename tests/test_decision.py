from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from langgraph_evals import (
    CassetteMissError,
    DecisionJudgeAgent,
    JudgeRequest,
    RecordMode,
    configure,
    expect,
    record,
    reset_config,
)


@dataclass
class _YesNo:
    question: str


@dataclass(frozen=True)
class _Turn:
    message: str


class _Outcome:
    def __init__(self, values: dict[str, Any], probabilities: dict[str, float]) -> None:
        self._values = values
        self._probabilities = probabilities

    def as_dict(self) -> Mapping[str, Any]:
        return self._values

    def probabilities(self) -> Mapping[str, float]:
        return self._probabilities


class _Router:
    def __init__(self, wording: str = "Does the user want jobs?") -> None:
        self.wording = wording
        self.calls = 0

    def questions(self) -> Mapping[str, Any]:
        return {"job_search": _YesNo(self.wording), "weather": _YesNo("Is it about the weather?")}

    def state(self, subject: _Turn) -> Any:
        return {"message": subject.message}

    async def classify(self, subject: _Turn) -> _Outcome:
        self.calls += 1
        jobs = "job" in subject.message
        weather = "weather" in subject.message
        return _Outcome(
            {"job_search": jobs, "weather": weather},
            {"job_search": 0.9 if jobs else 0.1, "weather": 0.95 if weather else 0.05},
        )


class _Judge:
    def __init__(self) -> None:
        self.requests: list[JudgeRequest] = []

    def questions(self) -> Mapping[str, Any]:
        return {"passed": _YesNo("Does the response meet the expectation?")}

    def state(self, subject: JudgeRequest) -> Any:
        return {"expectation": subject.expectation, "response": subject.response_text}

    async def classify(self, subject: JudgeRequest) -> _Outcome:
        self.requests.append(subject)
        return _Outcome({"passed": True}, {"passed": 0.88})


@pytest.fixture(autouse=True)
def _clean() -> None:
    reset_config()


async def test_classifies_a_decision_agent_and_asserts_its_answers(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)
    router = _Router()

    session = await (
        expect(router, "router.json")
        .classify(_Turn("find python jobs"))
        .assert_only_yes("job_search")
        .assert_decisions(job_search=True, weather=False)
        .assert_decision("weather", lambda value: value is False)
        .assert_probability("job_search", above=0.8)
        .assert_probability("weather", below=0.2)
        .classify(_Turn("hello"))
        .assert_only_yes()
    )

    assert router.calls == 2
    assert session.decisions() == {"job_search": False, "weather": False}


async def test_a_recorded_decision_replays_without_calling_the_agent(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)
    await expect(_Router(), "router.json").classify(_Turn("weather in Tokyo?")).assert_only_yes("weather")

    replaying = _Router()
    await (
        expect(replaying, "router.json", record_mode=RecordMode.NONE)
        .classify(_Turn("weather in Tokyo?"))
        .assert_only_yes("weather")
    )

    assert replaying.calls == 0


async def test_changed_question_wording_misses_the_cassette(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)
    await expect(_Router(), "router.json").classify(_Turn("find jobs"))

    with pytest.raises(CassetteMissError):
        await expect(_Router("Does the user ask for work?"), "router.json", record_mode=RecordMode.NONE).classify(
            _Turn("find jobs")
        )


async def test_assertions_report_the_wrong_answers(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)
    session = record(_Router(), "router.json")
    await session.classify(_Turn("find jobs"))

    with pytest.raises(AssertionError, match=r"Expected only \['weather'\] answered yes, got \['job_search'\]"):
        session.assert_only_yes("weather")
    with pytest.raises(AssertionError, match="No decisions named"):
        session.assert_only_yes("memory")
    with pytest.raises(AssertionError, match="below 0.5"):
        session.assert_probability("job_search", below=0.5)


async def test_a_decision_agent_cannot_be_prompted_with_text(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)

    with pytest.raises(TypeError, match="classify"):
        await record(_Router(), "router.json").prompt("find jobs")


async def test_decision_judge_asks_the_agent_and_reports_its_probability() -> None:
    agent = _Judge()
    judge = DecisionJudgeAgent(agent, judge_id="decision:test")

    verdict = await judge.evaluate(kind="satisfy", prompt="hi", response_text="Hello!", expectation="Greets back.")

    assert verdict.passed is True
    assert verdict.score == pytest.approx(0.88)
    assert verdict.judge_id == "decision:test"
    assert agent.requests == [JudgeRequest("satisfy", "hi", "Hello!", "Greets back.")]


async def test_an_async_turn_function_is_a_target(tmp_path: Path) -> None:
    configure(cache_dir=tmp_path)
    seen: list[list[BaseMessage]] = []

    async def turn(messages: list[BaseMessage], config: dict[str, Any]) -> str:
        seen.append(messages)
        return f"echo: {messages[-1].content}"

    await (
        expect(turn, "turns.json", messages=[HumanMessage("hi"), AIMessage("hello")])
        .prompt("how are you?")
        .assert_response("echo: how are you?")
    )

    assert [message.content for message in seen[0]] == ["hi", "hello", "how are you?"]
