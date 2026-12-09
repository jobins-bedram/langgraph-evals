from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from langgraph_evals.cassette import detect_caller_context
from langgraph_evals.config import RecordMode
from langgraph_evals.judge import Judge
from langgraph_evals.models import (
    TokenUsage,
    ToolCallRecord,
    TurnRecord,
    extract_text_content,
    serialize_message,
)
from langgraph_evals.runner import CallableRunner
from langgraph_evals.session import EvalSession, TurnRunner

FakeResponse = str | AIMessage | TurnRecord


class _FakeTurnRunner:
    def __init__(self, responses: Sequence[FakeResponse]) -> None:
        self._responses = list(responses)
        self._index = 0

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        if self._index >= len(self._responses):
            raise RuntimeError(f"Fake responses exhausted after {len(self._responses)} turn(s).")
        item = self._responses[self._index]
        self._index += 1

        serialized_in = [serialize_message(m) for m in messages]
        prompt = ""
        for msg in reversed(serialized_in):
            if msg.get("role") in ("user", "human"):
                prompt = extract_text_content(msg.get("content"))
                break

        if isinstance(item, TurnRecord):
            return item.model_copy(
                update={
                    "prompt": item.prompt or prompt,
                    "messages": item.messages or [*serialized_in, {"role": "assistant", "content": item.response_text}],
                }
            )

        if isinstance(item, AIMessage):
            text = extract_text_content(item.content)
            tool_calls = [
                ToolCallRecord(
                    id=str(tc.get("id", "")),
                    name=str(tc.get("name", "")),
                    args=dict(tc.get("args") or {}),
                    output=None,
                    status="ok",
                    duration_s=0.0,
                )
                for tc in item.tool_calls
            ]
            usage = TokenUsage()
            if item.usage_metadata:
                inp = int(item.usage_metadata.get("input_tokens", 0))
                out = int(item.usage_metadata.get("output_tokens", 0))
                tot = int(item.usage_metadata.get("total_tokens", inp + out))
                usage = TokenUsage(input=inp, output=out, total=tot)
            return TurnRecord(
                prompt=prompt,
                response_text=text,
                messages=[*serialized_in, serialize_message(item)],
                tool_calls=tool_calls,
                usage=usage,
            )

        return TurnRecord(
            prompt=prompt,
            response_text=item,
            messages=[*serialized_in, {"role": "assistant", "content": item}],
        )


_SESSION_KWARGS = frozenset(
    {
        "record_mode",
        "judge",
        "fingerprint",
        "cache_dir",
        "caller_file",
        "test_qualname",
        "cassette_store",
        "judge_store",
    }
)


class RecordableMixin:
    default_judge: Judge | None = None
    strip_configurable: tuple[str, ...] = ()
    base_config: dict[str, Any] | None = None

    async def invoke_turn(
        self,
        messages: list[BaseMessage],
        config: dict[str, Any],
    ) -> Any:
        raise NotImplementedError

    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        runner = CallableRunner(
            self.invoke_turn,
            base_config=self.base_config,
            strip_configurable=self.strip_configurable,
        )
        return await runner.run_turn(messages, config)

    @classmethod
    def record(
        cls,
        cassette: str | Path | None = None,
        *,
        messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
        **kw: Any,
    ) -> EvalSession:
        session_kw: dict[str, Any] = {}
        agent_kw: dict[str, Any] = {}
        for key, value in kw.items():
            if key in _SESSION_KWARGS:
                session_kw[key] = value
            else:
                agent_kw[key] = value

        if "caller_file" not in session_kw or "test_qualname" not in session_kw:
            detected_file, detected_qualname = detect_caller_context()
            session_kw.setdefault("caller_file", detected_file)
            session_kw.setdefault("test_qualname", detected_qualname)

        if "judge" not in session_kw and cls.default_judge is not None:
            session_kw["judge"] = cls.default_judge

        instance: TurnRunner = cls(**agent_kw)
        return EvalSession(
            instance,
            cassette=cassette,
            messages=messages,
            use_cassette=True,
            **session_kw,
        )

    @classmethod
    def fake(
        cls,
        responses: Sequence[FakeResponse],
        *,
        messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
        judge: Judge | None = None,
        record_mode: RecordMode | str | None = None,
        **kw: Any,
    ) -> EvalSession:
        resolved_judge = judge if judge is not None else cls.default_judge
        return EvalSession(
            _FakeTurnRunner(responses),
            messages=messages,
            judge=resolved_judge,
            record_mode=record_mode,
            use_cassette=False,
            **kw,
        )
