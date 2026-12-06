import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from langgraph_evals.models import (
    JudgeVerdict,
    TokenUsage,
    ToolCallRecord,
    TurnRecord,
    deserialize_message,
    extract_text_content,
    serialize_message,
)


def test_token_usage_where_operators() -> None:
    usage = TokenUsage(input=100, output=50, total=150)

    assert usage.where("input", "==", 100)
    assert usage.where("input", "!=", 99)
    assert usage.where("output", "<", 51)
    assert usage.where("output", "<=", 50)
    assert usage.where("total", ">", 149)
    assert usage.where("total", ">=", 150)
    assert not usage.where("input", ">", 100)


def test_token_usage_where_invalid_args() -> None:
    usage = TokenUsage(input=10, output=5, total=15)

    with pytest.raises(ValueError, match="Unknown TokenUsage field"):
        usage.where("unknown", "==", 10)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported comparison operator"):
        usage.where("input", "~=", 10)  # type: ignore[arg-type]


def test_token_usage_addition() -> None:
    first = TokenUsage(input=10, output=20, total=30)
    second = TokenUsage(input=5, output=15, total=20)
    combined = first + second

    assert combined == TokenUsage(input=15, output=35, total=50)


def test_turn_record_json_roundtrip() -> None:
    record = TurnRecord(
        prompt="hello",
        response_text="hi there",
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ],
        tool_calls=[
            ToolCallRecord(
                id="call_1",
                name="search",
                args={"q": "python"},
                output=["job1"],
                status="ok",
                duration_s=0.12,
            )
        ],
        nodes_visited=["agent", "tools", "agent"],
        usage=TokenUsage(input=10, output=5, total=15),
        response_time_s=0.25,
        interrupt=None,
        raw={"messages": []},
    )

    payload = record.model_dump_json()
    restored = TurnRecord.model_validate_json(payload)
    assert restored == record


def test_judge_verdict_defaults() -> None:
    verdict = JudgeVerdict(passed=True, score=0.95, reason="relevant", judge_id="test-judge")
    assert verdict.passed is True
    assert verdict.score == 0.95
    assert verdict.reason == "relevant"
    assert verdict.judge_id == "test-judge"


def test_message_serialization_roundtrip() -> None:
    messages = [
        SystemMessage(content="Be helpful"),
        HumanMessage(content="Find jobs"),
        AIMessage(
            content="",
            tool_calls=[{"id": "tc_1", "name": "job_search", "args": {"q": "py"}}],
        ),
        ToolMessage(content="3 jobs", tool_call_id="tc_1", name="job_search"),
        AIMessage(content="Found 3 jobs"),
    ]

    serialized = [serialize_message(m) for m in messages]
    deserialized = [deserialize_message(d) for d in serialized]

    assert [m.type for m in deserialized] == ["system", "human", "ai", "tool", "ai"]
    assert (
        extract_text_content([{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]) == "hello world"
    )
