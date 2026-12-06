from typing import Annotated, Any, TypedDict

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from langgraph_evals.runner import wrap_graph


class _ScriptedChatModel(BaseChatModel):
    responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self.responses[self.call_index]
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


class _AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool(description="Search jobs by query.")
def job_search_tool(query: str) -> str:
    return f"Found 2 jobs for {query}"


@tool(description="Always fails.")
def failing_tool(query: str) -> str:
    raise ValueError(f"search failed for {query}")


def _build_tool_graph(
    responses: list[AIMessage],
    tools: list[Any],
    *,
    handle_tool_errors: bool = False,
) -> Any:
    model = _ScriptedChatModel(responses=responses)

    async def agent_node(state: _AgentState) -> dict[str, list[BaseMessage]]:
        reply = await model.ainvoke(state["messages"])
        return {"messages": [reply]}

    def should_continue(state: _AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(_AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_errors))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


async def test_wrap_graph_captures_nodes_tools_usage_and_text() -> None:
    compiled = _build_tool_graph(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_1", "name": "job_search_tool", "args": {"query": "python"}}],
                usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
            ),
            AIMessage(
                content="Here are 2 Python developer jobs.",
                usage_metadata={"input_tokens": 70, "output_tokens": 20, "total_tokens": 90},
            ),
        ],
        tools=[job_search_tool],
    )

    runner = wrap_graph(compiled)
    turn = await runner.run_turn([{"role": "user", "content": "suggest python jobs"}])

    assert turn.prompt == "suggest python jobs"
    assert turn.response_text == "Here are 2 Python developer jobs."
    assert turn.nodes_visited == ["agent", "tools", "agent"]
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "job_search_tool"
    assert turn.tool_calls[0].args == {"query": "python"}
    assert turn.tool_calls[0].output == "Found 2 jobs for python"
    assert turn.tool_calls[0].status == "ok"
    assert turn.usage.input == 120
    assert turn.usage.output == 30
    assert turn.usage.total == 150
    assert turn.response_time_s >= 0.0
    assert turn.interrupt is None


async def test_wrap_graph_captures_tool_error() -> None:
    graph = _build_tool_graph(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_err", "name": "failing_tool", "args": {"query": "rust"}}],
            ),
            AIMessage(content="Recovered from tool error."),
        ],
        tools=[failing_tool],
        handle_tool_errors=True,
    )

    runner = wrap_graph(graph)
    turn = await runner.run_turn([{"role": "user", "content": "find rust jobs"}])

    assert turn.response_text == "Recovered from tool error."
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "failing_tool"
    assert "search failed for rust" in str(turn.tool_calls[0].output)


async def test_wrap_graph_captures_interrupt() -> None:
    def ask_node(state: _AgentState) -> dict[str, list[BaseMessage]]:
        answer = interrupt({"kind": "clarify_location", "question": "Which city?"})
        return {"messages": [AIMessage(content=f"City: {answer}")]}

    graph = StateGraph(_AgentState)
    graph.add_node("ask", ask_node)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    compiled = graph.compile(checkpointer=MemorySaver())

    runner = wrap_graph(compiled)
    turn = await runner.run_turn(
        [{"role": "user", "content": "find jobs"}],
        config={"configurable": {"thread_id": "t-1"}},
    )

    assert turn.nodes_visited == ["ask"]
    assert turn.interrupt is not None
    assert turn.interrupt.get("kind") == "clarify_location"
    assert turn.interrupt.get("value", {}).get("question") == "Which city?"
