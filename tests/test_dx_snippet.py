from collections.abc import Sequence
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

from langgraph_evals import JudgeVerdict, RecordableMixin, RecordMode, TurnRecord, configure, reset_config, wrap_graph


class _RouterState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool(description="Search for developer jobs matching a query.")
def job_search_tool(query: str) -> str:
    return f"Python Developer at Acme ({query})"


class _FakeRouterChatModel(BaseChatModel):
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-router"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.call_count += 1
        last = messages[-1]
        if last.type == "tool":
            reply = AIMessage(
                content=f"Here are matching jobs: {last.content}",
                usage_metadata={"input_tokens": 40, "output_tokens": 15, "total_tokens": 55},
            )
            return ChatResult(generations=[ChatGeneration(message=reply)])
        text = str(last.content).lower()
        if "python" in text:
            reply = AIMessage(
                content="",
                tool_calls=[{"id": "call_jobs_1", "name": "job_search_tool", "args": {"query": "python developer"}}],
                usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            )
            return ChatResult(generations=[ChatGeneration(message=reply)])
        reply = AIMessage(
            content="Hello! How can I help you today?",
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])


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
        return JudgeVerdict(passed=bool(response_text.strip()), score=1.0, reason="relevant", judge_id=self.judge_id)


class RouterAgent(RecordableMixin):
    live_runs: int = 0

    def __init__(self) -> None:
        model = _FakeRouterChatModel()

        async def agent_node(state: _RouterState) -> dict[str, list[BaseMessage]]:
            reply = await model.ainvoke(state["messages"])
            return {"messages": [reply]}

        def route(state: _RouterState) -> str:
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "tools"
            return END

        graph = StateGraph(_RouterState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", ToolNode([job_search_tool]))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        self._runner = wrap_graph(graph.compile())

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        RouterAgent.live_runs += 1
        return await self._runner.run_turn(messages, config)


@pytest.fixture(autouse=True)
def _clean_state() -> None:
    reset_config()
    RouterAgent.live_runs = 0


async def test_target_dx_snippet_records_and_replays(tmp_path: Path) -> None:
    judge = _StubJudge()
    configure(cache_dir=tmp_path, judge=judge)

    with RouterAgent.record("router.json") as agent:
        await agent.prompt("hello")
        agent.assert_text_response()
        agent.assert_tool_not_called(["job_search_tool"])
        agent.assert_response_time_lt(5)
        await agent.assert_relevant()
        await agent.prompt("suggest python developer jobs")
        agent.assert_tool_called("job_search_tool")
        agent.assert_follow_trajectory(["job_search_tool"])

    assert RouterAgent.live_runs == 2
    assert judge.calls == 1
    assert (tmp_path / "router.json").exists()
    assert (tmp_path / "router.judge.json").exists()

    RouterAgent.live_runs = 0
    judge.calls = 0
    configure(cache_dir=tmp_path, record_mode=RecordMode.NONE, judge=judge)

    with RouterAgent.record("router.json") as agent:
        await agent.prompt("hello")
        agent.assert_text_response()
        agent.assert_tool_not_called(["job_search_tool"])
        agent.assert_response_time_lt(5)
        await agent.assert_relevant()
        await agent.prompt("suggest python developer jobs")
        agent.assert_tool_called("job_search_tool")
        agent.assert_follow_trajectory(["job_search_tool"])

    assert RouterAgent.live_runs == 0
    assert judge.calls == 0


async def test_recordable_mixin_fake_replays_and_exhausts() -> None:
    with RouterAgent.fake(
        [
            "Hello there!",
            AIMessage(
                content="Found Python roles",
                tool_calls=[{"id": "tc_1", "name": "job_search_tool", "args": {"query": "python"}}],
                usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            ),
        ]
    ) as agent:
        await agent.prompt("hi")
        agent.assert_response("Hello there!").assert_tool_not_called(["job_search_tool"])
        await agent.prompt("python jobs")
        agent.assert_tool_called("job_search_tool").assert_tokens(lambda u: u.where("total", "==", 15))
        with pytest.raises(RuntimeError, match="exhausted"):
            await agent.prompt("one too many")
