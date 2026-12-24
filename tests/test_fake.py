from __future__ import annotations

from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolCall
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langgraph_evals import JudgeVerdict, fake


class _State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def lookup_tool(query: str) -> str:
    """Look up an answer."""
    return f"found:{query}"


def _build_agent(model: Any, _state: _State) -> Any:
    bound = model.bind_tools([lookup_tool])

    async def call_model(state: _State) -> dict[str, list[BaseMessage]]:
        reply = await bound.ainvoke(state["messages"])
        return {"messages": [reply]}

    def next_step(state: _State) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    workflow = StateGraph(_State)
    workflow.add_node("model", call_model)
    workflow.add_node("tools", ToolNode([lookup_tool]))
    workflow.add_edge(START, "model")
    workflow.add_conditional_edges("model", next_step, ["tools", END])
    workflow.add_edge("tools", "model")
    return workflow.compile(name="test_agent")


class _StateBuilder:
    def __init__(self, messages: list[BaseMessage]) -> None:
        self._messages = messages

    def build(self) -> _State:
        return {"messages": list(self._messages)}


async def test_fake_runs_input_keyed_tool_call_and_follow_up_message() -> None:
    call = ToolCall(name="lookup_tool", args={"query": "python"}, id="tc-1", type="tool_call")
    agent = fake(_build_agent, {"find python": [call, AIMessage(content="Here are Python results.")]})

    result = await agent.prompt(_StateBuilder([HumanMessage(content="find python")]))

    result.assert_event_emitted("on_chat_model_start")
    result.assert_tool_called("lookup_tool")
    result.assert_event_emitted("on_tool_end", name="lookup_tool")
    result.assert_model_calls(2)
    assert [m.content for m in result.tool_messages("lookup_tool")] == ["found:python"]
    assert result.messages[-1].content == "Here are Python results."


async def test_fake_supports_sequential_turns_and_string_shorthand() -> None:
    agent = fake(_build_agent, ["Hello there!"])

    result = await agent.prompt("hi")

    result.assert_tool_not_called("lookup_tool")
    result.assert_model_calls(1)
    assert [m.content for m in result.messages] == ["Hello there!"]


async def test_fake_uses_wildcard_fallback_when_input_is_unmapped() -> None:
    agent = fake(_build_agent, {"*": ["Fallback reply"]})

    result = await agent.prompt("anything")

    assert [m.content for m in result.messages] == ["Fallback reply"]


async def test_fake_raises_key_error_for_unmapped_input_without_wildcard() -> None:
    agent = fake(_build_agent, {"hi": ["hello"]})

    with pytest.raises(KeyError, match="unmapped"):
        await agent.prompt("unmapped")


class _StubJudge:
    judge_id = "stub-judge"

    def __init__(self, *, passed: bool = True, reason: str = "looks good") -> None:
        self.passed = passed
        self.reason = reason
        self.calls: list[dict[str, str]] = []

    async def evaluate(self, *, kind: str, prompt: str, response_text: str, expectation: str) -> JudgeVerdict:
        self.calls.append({"kind": kind, "prompt": prompt, "response_text": response_text, "expectation": expectation})
        return JudgeVerdict(
            passed=self.passed, score=1.0 if self.passed else 0.0, reason=self.reason, judge_id=self.judge_id
        )


async def test_fake_supports_judge_assertions_on_agent_and_result() -> None:
    judge = _StubJudge(passed=True)
    agent = fake(_build_agent, {"find python": ["Here are Python jobs."]}, judge=judge)

    await agent.prompt("find python")
    agent.assert_model_calls(1)
    await agent.assert_relevant()
    await agent.assert_safe()
    await agent.assert_satisfy("Mentions Python jobs")

    assert [c["kind"] for c in judge.calls] == ["relevant", "safe", "satisfy"]
    assert judge.calls[0]["prompt"] == "find python"
    assert judge.calls[0]["response_text"] == "Here are Python jobs."


async def test_fake_judge_assertion_raises_on_failure() -> None:
    agent = fake(_build_agent, {"hi": ["unrelated"]}, judge=_StubJudge(passed=False, reason="off topic"))

    await agent.prompt("hi")
    with pytest.raises(AssertionError, match="off topic"):
        await agent.assert_relevant()
