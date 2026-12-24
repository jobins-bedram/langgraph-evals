from __future__ import annotations

from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolCall
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langgraph_evals import fake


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

    result = await agent.run(_StateBuilder([HumanMessage(content="find python")]))

    result.assert_event_emitted("on_chat_model_start")
    result.assert_tool_called("lookup_tool")
    result.assert_event_emitted("on_tool_end", name="lookup_tool")
    result.assert_model_calls(2)
    assert [m.content for m in result.tool_messages("lookup_tool")] == ["found:python"]
    assert result.messages[-1].content == "Here are Python results."


async def test_fake_supports_sequential_turns_and_string_shorthand() -> None:
    agent = fake(_build_agent, ["Hello there!"])

    result = await agent.run({"messages": [HumanMessage(content="hi")]})

    result.assert_tool_not_called("lookup_tool")
    result.assert_model_calls(1)
    assert [m.content for m in result.messages] == ["Hello there!"]


async def test_fake_uses_wildcard_fallback_when_input_is_unmapped() -> None:
    agent = fake(_build_agent, {"*": ["Fallback reply"]})

    result = await agent.run({"messages": [HumanMessage(content="anything")]})

    assert [m.content for m in result.messages] == ["Fallback reply"]


async def test_fake_raises_key_error_for_unmapped_input_without_wildcard() -> None:
    agent = fake(_build_agent, {"hi": ["hello"]})

    with pytest.raises(KeyError, match="unmapped"):
        await agent.run({"messages": [HumanMessage(content="unmapped")]})
