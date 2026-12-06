import ast
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from langgraph_evals.models import TokenUsage, ToolCallRecord


@dataclass
class _PendingToolCall:
    started_at: float
    name: str
    args: dict[str, Any]
    tool_call_id: str


def _parse_tool_args(input_str: str, inputs: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(inputs, dict):
        return dict(inputs)
    if not input_str:
        return {}
    try:
        parsed = json.loads(input_str)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, TypeError):
        pass
    try:
        parsed = ast.literal_eval(input_str)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
    except (ValueError, SyntaxError):
        pass
    return {"input": input_str}


def _serialize_tool_output(output: Any) -> Any:
    if isinstance(output, ToolMessage):
        return output.content
    if isinstance(output, (str, int, float, bool, list, dict)) or output is None:
        return output
    return str(output)


class EvalCallbackHandler(AsyncCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self._pending_tools: dict[UUID, _PendingToolCall] = {}
        self.tool_calls: list[ToolCallRecord] = []
        self.usage: TokenUsage = TokenUsage()

    def reset(self) -> None:
        self._pending_tools.clear()
        self.tool_calls.clear()
        self.usage = TokenUsage()

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = str(serialized.get("name") or (metadata or {}).get("tool_name") or "")
        tool_call_id = str(kwargs.get("tool_call_id") or run_id)
        self._pending_tools[run_id] = _PendingToolCall(
            started_at=time.monotonic(),
            name=name,
            args=_parse_tool_args(input_str, inputs),
            tool_call_id=tool_call_id,
        )

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        pending = self._pending_tools.pop(run_id, None)
        duration_s = time.monotonic() - pending.started_at if pending is not None else 0.0
        tool_call_id = pending.tool_call_id if pending is not None else str(run_id)
        if isinstance(output, ToolMessage) and output.tool_call_id:
            tool_call_id = output.tool_call_id
        name = (
            pending.name
            if pending is not None
            else (output.name if isinstance(output, ToolMessage) and output.name else "")
        )
        args = pending.args if pending is not None else {}
        self.tool_calls.append(
            ToolCallRecord(
                id=tool_call_id,
                name=name,
                args=args,
                output=_serialize_tool_output(output),
                status="ok",
                duration_s=duration_s,
            )
        )

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        pending = self._pending_tools.pop(run_id, None)
        duration_s = time.monotonic() - pending.started_at if pending is not None else 0.0
        self.tool_calls.append(
            ToolCallRecord(
                id=pending.tool_call_id if pending is not None else str(run_id),
                name=pending.name if pending is not None else "",
                args=pending.args if pending is not None else {},
                output=str(error),
                status="error",
                duration_s=duration_s,
            )
        )

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        captured = False
        for generation_list in response.generations:
            for generation in generation_list:
                if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
                    meta = generation.message.usage_metadata
                    if meta:
                        input_tokens = int(meta.get("input_tokens", 0))
                        output_tokens = int(meta.get("output_tokens", 0))
                        total_tokens = int(meta.get("total_tokens", input_tokens + output_tokens))
                        self.usage = self.usage + TokenUsage(
                            input=input_tokens,
                            output=output_tokens,
                            total=total_tokens,
                        )
                        captured = True
        if not captured and isinstance(response.llm_output, dict):
            token_usage = response.llm_output.get("token_usage") or response.llm_output.get("usage")
            if isinstance(token_usage, dict):
                input_tokens = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)))
                output_tokens = int(token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)))
                total_tokens = int(token_usage.get("total_tokens", input_tokens + output_tokens))
                self.usage = self.usage + TokenUsage(
                    input=input_tokens,
                    output=output_tokens,
                    total=total_tokens,
                )
