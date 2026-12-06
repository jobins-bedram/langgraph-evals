from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from langgraph_evals.callbacks import EvalCallbackHandler


async def test_callback_captures_tool_ok_and_error() -> None:
    handler = EvalCallbackHandler()
    ok_run = uuid4()
    err_run = uuid4()

    await handler.on_tool_start(
        {"name": "job_search"},
        '{"query": "python"}',
        run_id=ok_run,
        inputs={"query": "python"},
    )
    await handler.on_tool_end(
        ToolMessage(content="2 jobs found", tool_call_id="call_abc", name="job_search"),
        run_id=ok_run,
    )

    await handler.on_tool_start(
        {"name": "broken_tool"},
        '{"x": 1}',
        run_id=err_run,
    )
    await handler.on_tool_error(RuntimeError("boom"), run_id=err_run)

    assert len(handler.tool_calls) == 2

    first = handler.tool_calls[0]
    assert first.id == "call_abc"
    assert first.name == "job_search"
    assert first.args == {"query": "python"}
    assert first.output == "2 jobs found"
    assert first.status == "ok"
    assert first.duration_s >= 0.0

    second = handler.tool_calls[1]
    assert second.name == "broken_tool"
    assert second.args == {"x": 1}
    assert second.output == "boom"
    assert second.status == "error"
    assert second.duration_s >= 0.0


async def test_callback_accumulates_llm_usage_metadata() -> None:
    handler = EvalCallbackHandler()

    first_msg = AIMessage(
        content="step 1",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )
    second_msg = AIMessage(
        content="step 2",
        usage_metadata={"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
    )

    await handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=first_msg)]]), run_id=uuid4())
    await handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=second_msg)]]), run_id=uuid4())

    assert handler.usage.input == 200
    assert handler.usage.output == 50
    assert handler.usage.total == 250


async def test_callback_fallback_to_llm_output_token_usage() -> None:
    handler = EvalCallbackHandler()
    result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
        llm_output={"token_usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}},
    )

    await handler.on_llm_end(result, run_id=uuid4())

    assert handler.usage.input == 12
    assert handler.usage.output == 8
    assert handler.usage.total == 20
