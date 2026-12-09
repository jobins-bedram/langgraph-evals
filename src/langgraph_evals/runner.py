import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from langgraph_evals.callbacks import EvalCallbackHandler
from langgraph_evals.models import (
    ToolCallRecord,
    TurnRecord,
    deserialize_message,
    extract_text_content,
    serialize_message,
)

InputBuilder = Callable[[list[BaseMessage]], Any]
OutputExtractor = Callable[[Any], str]
TurnCallable = Callable[[list[BaseMessage], dict[str, Any]], Awaitable[Any]]
InterruptExtractor = Callable[[Any], dict[str, Any] | None]
ToolCallsExtractor = Callable[[Any], list[ToolCallRecord]]


def _default_input_builder(messages: list[BaseMessage]) -> dict[str, Any]:
    return {"messages": messages}


def _to_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseMessage):
        return serialize_message(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        return _to_json_safe(value.model_dump())
    return str(value)


def _serialize_interrupt_item(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return _to_json_safe(item)
    payload: dict[str, Any] = {}
    interrupt_id = getattr(item, "id", None)
    if interrupt_id is not None:
        payload["id"] = str(interrupt_id)
    value = getattr(item, "value", None)
    if isinstance(value, dict):
        payload["value"] = _to_json_safe(value)
        if "kind" in value and "kind" not in payload:
            payload["kind"] = value["kind"]
    elif value is not None:
        payload["value"] = _to_json_safe(value)
    return payload or {"value": str(item)}


def _extract_interrupt(output: Any) -> dict[str, Any] | None:
    if not isinstance(output, dict):
        return None
    raw_interrupts = output.get("__interrupt__")
    if not raw_interrupts:
        return None
    first = raw_interrupts[0] if isinstance(raw_interrupts, (list, tuple)) else raw_interrupts
    return _serialize_interrupt_item(first)


async def _extract_state_interrupt(compiled_graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    if not hasattr(compiled_graph, "aget_state") or not config.get("configurable"):
        return None
    try:
        state = await compiled_graph.aget_state(config)
    except ValueError:
        return None
    interrupts = getattr(state, "interrupts", None)
    if interrupts:
        return _serialize_interrupt_item(interrupts[0])
    for task in getattr(state, "tasks", ()) or ():
        task_interrupts = getattr(task, "interrupts", None)
        if task_interrupts:
            return _serialize_interrupt_item(task_interrupts[0])
    return None


def _extract_prompt(messages: Sequence[BaseMessage | dict[str, Any]]) -> str:
    for message in reversed(messages):
        serialized = serialize_message(message)
        if serialized.get("role") in ("user", "human"):
            return extract_text_content(serialized.get("content"))
    if messages:
        return extract_text_content(serialize_message(messages[-1]).get("content"))
    return ""


def _extract_output_messages(output: Any) -> list[dict[str, Any]]:
    if isinstance(output, dict) and isinstance(output.get("messages"), list):
        return [serialize_message(m) for m in output["messages"]]
    if isinstance(output, BaseMessage):
        return [serialize_message(output)]
    return []


def _extract_response_text(
    output: Any,
    output_messages: list[dict[str, Any]],
    fallback_ai_text: str,
    output_extractor: OutputExtractor | None,
) -> str:
    if output_extractor is not None:
        return output_extractor(output)
    for message in reversed(output_messages):
        if message.get("role") in ("assistant", "ai"):
            text = extract_text_content(message.get("content"))
            if text:
                return text
    if fallback_ai_text:
        return fallback_ai_text
    if isinstance(output, str):
        return output
    return ""


def _merge_callbacks(config: dict[str, Any] | None, handler: EvalCallbackHandler) -> dict[str, Any]:
    merged: dict[str, Any] = dict(config) if config is not None else {}
    existing = merged.get("callbacks")
    if existing is None:
        merged["callbacks"] = [handler]
    elif isinstance(existing, list):
        merged["callbacks"] = [*existing, handler]
    else:
        merged["callbacks"] = [existing, handler]
    return merged


class GraphRunner:
    def __init__(
        self,
        compiled_graph: Any,
        *,
        input_builder: InputBuilder | None = None,
        output_extractor: OutputExtractor | None = None,
    ) -> None:
        self._graph = compiled_graph
        self._input_builder = input_builder or _default_input_builder
        self._output_extractor = output_extractor

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        lc_messages = [deserialize_message(m) for m in messages]
        graph_input = self._input_builder(lc_messages)
        handler = EvalCallbackHandler()
        merged_config = _merge_callbacks(config, handler)

        nodes_visited: list[str] = []
        final_output: Any = None
        fallback_ai_text = ""
        streamed_interrupt: dict[str, Any] | None = None

        started_at = time.monotonic()
        async for event in self._graph.astream_events(graph_input, config=merged_config, version="v2"):
            event_type = event.get("event")
            metadata = event.get("metadata") or {}
            node_name = metadata.get("langgraph_node")
            if event_type == "on_chain_start" and isinstance(node_name, str) and node_name == event.get("name"):
                nodes_visited.append(node_name)
            elif event_type == "on_chat_model_end":
                output_msg = (event.get("data") or {}).get("output")
                if isinstance(output_msg, AIMessage):
                    text = extract_text_content(output_msg.content)
                    if text:
                        fallback_ai_text = text
            elif event_type == "on_chain_stream":
                chunk = (event.get("data") or {}).get("chunk")
                found = _extract_interrupt(chunk)
                if found is not None:
                    streamed_interrupt = found
            elif event_type == "on_chain_end" and not event.get("parent_ids"):
                final_output = (event.get("data") or {}).get("output")

        response_time_s = time.monotonic() - started_at

        output_messages = _extract_output_messages(final_output)
        if not output_messages:
            output_messages = [serialize_message(m) for m in lc_messages]
            if fallback_ai_text:
                output_messages.append({"role": "assistant", "content": fallback_ai_text})

        response_text = _extract_response_text(
            final_output,
            output_messages,
            fallback_ai_text,
            self._output_extractor,
        )
        interrupt = (
            _extract_interrupt(final_output)
            or streamed_interrupt
            or await _extract_state_interrupt(self._graph, merged_config)
        )
        raw = _to_json_safe(final_output) if isinstance(final_output, dict) else None

        return TurnRecord(
            prompt=_extract_prompt(messages),
            response_text=response_text,
            messages=output_messages,
            tool_calls=list(handler.tool_calls),
            nodes_visited=nodes_visited,
            usage=handler.usage,
            response_time_s=response_time_s,
            interrupt=interrupt,
            raw=raw,
        )


def wrap_graph(
    compiled_graph: Any,
    *,
    input_builder: InputBuilder | None = None,
    output_extractor: OutputExtractor | None = None,
) -> GraphRunner:
    return GraphRunner(
        compiled_graph,
        input_builder=input_builder,
        output_extractor=output_extractor,
    )


def build_turn_config(
    base_config: dict[str, Any] | None,
    call_config: dict[str, Any] | None,
    handler: EvalCallbackHandler,
    *,
    strip_configurable: Sequence[str] = (),
) -> dict[str, Any]:
    merged: dict[str, Any] = {**(base_config or {}), **(call_config or {})}
    configurable = dict((base_config or {}).get("configurable") or {})
    if call_config and isinstance(call_config.get("configurable"), dict):
        configurable.update(call_config["configurable"])
    for key in strip_configurable:
        configurable.pop(key, None)
    if configurable or "configurable" in merged:
        merged["configurable"] = configurable
    return _merge_callbacks(merged, handler)


def _default_callable_response(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, BaseMessage):
        return extract_text_content(result.content)
    response = getattr(result, "response", None)
    if isinstance(response, str):
        return response
    if isinstance(result, dict):
        for key in ("response", "content", "text"):
            if isinstance(result.get(key), str):
                return result[key]
    return ""


def _default_callable_interrupt(result: Any) -> dict[str, Any] | None:
    if isinstance(result, dict):
        return _extract_interrupt(result)
    interrupt = getattr(result, "interrupt", None)
    if interrupt is None:
        return None
    return _serialize_interrupt_item(interrupt)


def _default_callable_tool_calls(result: Any) -> list[ToolCallRecord]:
    events = getattr(result, "events", None)
    if not isinstance(events, list):
        return []
    records: list[ToolCallRecord] = []
    for event in events:
        tool_name = getattr(event, "tool", None)
        if not isinstance(tool_name, str) or not tool_name:
            continue
        raw_input = getattr(event, "input", None)
        records.append(
            ToolCallRecord(
                name=tool_name,
                args=dict(raw_input) if isinstance(raw_input, dict) else {},
                output=getattr(event, "output", None),
            )
        )
    return records


class CallableRunner:
    def __init__(
        self,
        fn: TurnCallable,
        *,
        base_config: dict[str, Any] | None = None,
        strip_configurable: Sequence[str] = (),
        output_extractor: OutputExtractor | None = None,
        interrupt_extractor: InterruptExtractor | None = None,
        tool_calls_extractor: ToolCallsExtractor | None = None,
    ) -> None:
        self._fn = fn
        self._base_config = dict(base_config) if base_config is not None else None
        self._strip_configurable = tuple(strip_configurable)
        self._output_extractor = output_extractor
        self._interrupt_extractor = interrupt_extractor
        self._tool_calls_extractor = tool_calls_extractor

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        lc_messages = [deserialize_message(m) for m in messages]
        handler = EvalCallbackHandler()
        effective_config = build_turn_config(
            self._base_config,
            config,
            handler,
            strip_configurable=self._strip_configurable,
        )

        started_at = time.monotonic()
        result = await self._fn(lc_messages, effective_config)
        response_time_s = time.monotonic() - started_at

        if isinstance(result, TurnRecord):
            return result

        response_text = (
            self._output_extractor(result) if self._output_extractor is not None else _default_callable_response(result)
        )
        interrupt = (
            self._interrupt_extractor(result)
            if self._interrupt_extractor is not None
            else _default_callable_interrupt(result)
        )
        if handler.tool_calls:
            tool_calls = list(handler.tool_calls)
        elif self._tool_calls_extractor is not None:
            tool_calls = list(self._tool_calls_extractor(result))
        else:
            tool_calls = _default_callable_tool_calls(result)

        serialized_in = [serialize_message(m) for m in messages]
        output_messages = [*serialized_in, {"role": "assistant", "content": response_text}]

        return TurnRecord(
            prompt=_extract_prompt(messages),
            response_text=response_text,
            messages=output_messages,
            tool_calls=tool_calls,
            usage=handler.usage,
            response_time_s=response_time_s,
            interrupt=interrupt,
        )


def wrap_callable(
    fn: TurnCallable,
    *,
    base_config: dict[str, Any] | None = None,
    strip_configurable: Sequence[str] = (),
    output_extractor: OutputExtractor | None = None,
    interrupt_extractor: InterruptExtractor | None = None,
    tool_calls_extractor: ToolCallsExtractor | None = None,
) -> CallableRunner:
    return CallableRunner(
        fn,
        base_config=base_config,
        strip_configurable=strip_configurable,
        output_extractor=output_extractor,
        interrupt_extractor=interrupt_extractor,
        tool_calls_extractor=tool_calls_extractor,
    )
