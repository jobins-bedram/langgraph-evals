from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langgraph_evals import JudgeVerdict, RecordMode, configure, expect, record, reset_config


class _State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool(description="Search for developer jobs.")
def job_search_tool(query: str) -> str:
    return f"Python Developer at Acme ({query})"


class _ChatModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-expect-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        last = messages[-1]
        if last.type == "tool":
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=f"Jobs: {last.content}",
                            usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
                        )
                    )
                ]
            )
        if "python" in str(last.content).lower():
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"id": "tc_1", "name": "job_search_tool", "args": {"query": "python"}}],
                            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                        )
                    )
                ]
            )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="Hello! How can I help?",
                        usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    )
                )
            ]
        )


class _StubJudge:
    calls: int = 0

    @property
    def judge_id(self) -> str:
        return "stub-judge"

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict:
        self.calls += 1
        return JudgeVerdict(passed=True, score=1.0, reason="ok", judge_id=self.judge_id)


def _build_graph(model: _ChatModel) -> Any:
    async def agent_node(state: _State) -> dict[str, list[BaseMessage]]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    def route(state: _State) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(_State)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode([job_search_tool]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


@pytest.fixture(autouse=True)
def _clean() -> None:
    reset_config()


async def test_expect_chain_records_and_replays_directly_on_graph(tmp_path: Path) -> None:
    model = _ChatModel()
    agent = _build_graph(model)
    judge = _StubJudge()
    configure(cache_dir=tmp_path, judge=judge)

    session = await (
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

    assert len(session.turns) == 2
    assert model.calls == 3
    assert judge.calls == 1

    model.calls = 0
    judge.calls = 0
    configure(cache_dir=tmp_path, record_mode=RecordMode.NONE, judge=judge)

    await (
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

    assert model.calls == 0
    assert judge.calls == 0


async def test_record_helper_accepts_compiled_graph(tmp_path: Path) -> None:
    model = _ChatModel()
    agent = _build_graph(model)

    with record(agent, tmp_path / "direct.json") as session:
        await session.prompt("hello")
        session.assert_text_response().assert_prompted(times=1)
