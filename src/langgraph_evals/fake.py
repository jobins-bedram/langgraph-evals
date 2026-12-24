from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolCall, ToolMessage
from langchain_core.messages.tool import ToolCallChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool

from langgraph_evals.models import extract_text_content

type TurnSpec = str | AIMessage | ToolCall | Mapping[str, Any]
type FakeResponses = Sequence[TurnSpec] | Mapping[str, Sequence[TurnSpec]]


def _to_ai_message(turn: TurnSpec) -> AIMessage:
    if isinstance(turn, AIMessage):
        return turn
    if isinstance(turn, Mapping) and "name" in turn and "args" in turn:
        call = {"id": turn.get("id") or f"call_{turn['name']}", **turn}
        return AIMessage(content="", tool_calls=[cast(Any, call)])
    return AIMessage(content=str(turn))


def _latest_human_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content
    return ""


def _resolve_turns(responses: FakeResponses, messages: Sequence[BaseMessage]) -> list[AIMessage]:
    if isinstance(responses, Mapping):
        key = _latest_human_text(messages)
        turns = responses.get(key) if key in responses else responses.get("*")
        if turns is None:
            raise KeyError(f"No fake response configured for input {key!r}; keys={sorted(responses)}")
        return [_to_ai_message(turn) for turn in turns]
    return [_to_ai_message(turn) for turn in responses]


class _ScriptedFakeModel(GenericFakeChatModel):
    model_calls: int = 0

    def bind_tools(
        self, tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool], **kwargs: Any
    ) -> _ScriptedFakeModel:
        return self

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.model_calls += 1
        raw = next(self.messages)
        message = raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw))
        content = message.content if isinstance(message.content, str) else str(message.content)
        for token in re.split(r"(\s)", content):
            if token:
                yield ChatGenerationChunk(message=AIMessageChunk(content=token, id=message.id))

        tool_calls = list(message.tool_calls or [])
        if tool_calls:
            chunks: list[ToolCallChunk] = [
                {
                    "name": call["name"],
                    "args": json.dumps(call.get("args", {})),
                    "id": call.get("id"),
                    "index": index,
                }
                for index, call in enumerate(tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks, id=message.id))


@dataclass
class FakeAgentResult:
    prompt_text: str
    messages: list[BaseMessage]
    events: list[dict[str, Any]]
    model_calls: int

    @property
    def response_text(self) -> str:
        for message in reversed(self.messages):
            if isinstance(message, AIMessage):
                text = extract_text_content(message.content)
                if text:
                    return text
        return ""

    def assert_event_emitted(self, event_type: str, *, name: str | None = None) -> FakeAgentResult:
        matched = [e for e in self.events if e.get("event") == event_type and (name is None or e.get("name") == name)]
        assert matched, f"Expected event {event_type!r} (name={name!r}) to be emitted"
        return self

    def assert_tool_called(self, tool_name: str) -> FakeAgentResult:
        return self.assert_event_emitted("on_tool_start", name=tool_name)

    def assert_tool_not_called(self, tool_name: str) -> FakeAgentResult:
        matched = [e for e in self.events if e.get("event") == "on_tool_start" and e.get("name") == tool_name]
        assert not matched, f"Expected tool {tool_name!r} not to be called"
        return self

    def assert_model_calls(self, expected: int) -> FakeAgentResult:
        assert self.model_calls == expected, f"Expected {expected} model call(s), got {self.model_calls}"
        return self

    def tool_messages(self, name: str | None = None) -> list[ToolMessage]:
        return [m for m in self.messages if isinstance(m, ToolMessage) and (name is None or m.name == name)]


class FakeAgent[StateT]:
    def __init__(
        self,
        factory: Callable[[Any, StateT], Runnable[Any, Any]],
        responses: FakeResponses,
    ) -> None:
        self._factory = factory
        self._responses = responses
        self.last_result: FakeAgentResult | None = None

    def _require_last(self) -> FakeAgentResult:
        if self.last_result is None:
            raise AssertionError("No prompt has been run yet; call await agent.prompt(...) first.")
        return self.last_result

    async def prompt(
        self,
        input: str | Any,
        *,
        state: Any = None,
        config: RunnableConfig | None = None,
    ) -> FakeAgentResult:
        if isinstance(input, str):
            base: dict[str, Any] = dict(state.build() if hasattr(state, "build") else (state or {}))
            base["messages"] = [*base.get("messages", []), HumanMessage(content=input)]
            built_state = cast(StateT, base)
        else:
            built_state = cast(StateT, input.build() if hasattr(input, "build") else input)
        input_messages = list(cast(Mapping[str, Any], built_state).get("messages", []))
        turns = _resolve_turns(self._responses, input_messages)
        model = _ScriptedFakeModel(messages=iter(turns))
        compiled = self._factory(model, built_state)
        events: list[dict[str, Any]] = []
        final_messages: list[BaseMessage] = []
        root_name = getattr(compiled, "name", None)
        async for raw_event in compiled.astream_events({"messages": input_messages}, config=config, version="v2"):
            event = cast(dict[str, Any], raw_event)
            events.append(event)
            if event.get("event") == "on_chain_end" and (root_name is None or event.get("name") == root_name):
                output = event.get("data", {}).get("output")
                if isinstance(output, dict) and isinstance(output.get("messages"), list):
                    final_messages = list(output["messages"])
        produced = final_messages[len(input_messages) :] if final_messages else []
        result = FakeAgentResult(
            prompt_text=_latest_human_text(input_messages),
            messages=produced,
            events=events,
            model_calls=model.model_calls,
        )
        self.last_result = result
        return result

    def assert_event_emitted(self, event_type: str, *, name: str | None = None) -> FakeAgent[StateT]:
        self._require_last().assert_event_emitted(event_type, name=name)
        return self

    def assert_tool_called(self, tool_name: str) -> FakeAgent[StateT]:
        self._require_last().assert_tool_called(tool_name)
        return self

    def assert_tool_not_called(self, tool_name: str) -> FakeAgent[StateT]:
        self._require_last().assert_tool_not_called(tool_name)
        return self

    def assert_model_calls(self, expected: int) -> FakeAgent[StateT]:
        self._require_last().assert_model_calls(expected)
        return self


def fake[StateT](
    factory: Callable[[Any, StateT], Runnable[Any, Any]],
    responses: FakeResponses,
) -> FakeAgent[StateT]:
    return FakeAgent(factory, responses)
