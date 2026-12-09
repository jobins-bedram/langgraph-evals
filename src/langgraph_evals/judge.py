from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from langgraph_evals.models import JudgeVerdict


@runtime_checkable
class Judge(Protocol):
    @property
    def judge_id(self) -> str: ...

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict: ...


class _StructuredJudgeOutput(BaseModel):
    passed: bool
    score: float | None = None
    reason: str = ""


def _infer_model_id(model: BaseChatModel) -> str:
    for attr in ("model_name", "model", "model_id"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


class StructuredLLMJudge:
    def __init__(
        self,
        model: BaseChatModel | Callable[[], BaseChatModel],
        *,
        judge_id: str | None = None,
    ) -> None:
        self._model = model
        self._judge_id = judge_id or (_infer_model_id(model) if isinstance(model, BaseChatModel) else "structured-llm")

    @property
    def judge_id(self) -> str:
        return self._judge_id

    def _resolve_model(self) -> BaseChatModel:
        if callable(self._model) and not isinstance(self._model, BaseChatModel):
            return self._model()
        return self._model

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict:
        structured = self._resolve_model().with_structured_output(_StructuredJudgeOutput)
        messages = [
            SystemMessage(
                content=(
                    "You are an impartial evaluation judge. "
                    "Grade whether the evaluated content satisfies the criterion. "
                    "Return passed (bool), an optional score in [0.0, 1.0], and a concise reason."
                )
            ),
            HumanMessage(
                content=(
                    f"Evaluation kind: {kind}\n"
                    f"User prompt: {prompt}\n"
                    f"Assistant response: {response_text}\n"
                    f"Expectation: {expectation}"
                )
            ),
        ]
        result: Any = await structured.ainvoke(messages)
        if isinstance(result, _StructuredJudgeOutput):
            parsed = result
        elif isinstance(result, dict):
            parsed = _StructuredJudgeOutput.model_validate(result)
        else:
            parsed = _StructuredJudgeOutput.model_validate(result, from_attributes=True)
        return JudgeVerdict(
            passed=parsed.passed,
            score=parsed.score,
            reason=parsed.reason,
            judge_id=self._judge_id,
        )


class FallbackJudge:
    def __init__(
        self,
        primary: Judge,
        fallback: Judge,
        *,
        catch: tuple[type[BaseException], ...] = (Exception,),
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._catch = catch

    @property
    def judge_id(self) -> str:
        return self._primary.judge_id

    async def evaluate(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
    ) -> JudgeVerdict:
        try:
            return await self._primary.evaluate(
                kind=kind,
                prompt=prompt,
                response_text=response_text,
                expectation=expectation,
            )
        except self._catch:
            return await self._fallback.evaluate(
                kind=kind,
                prompt=prompt,
                response_text=response_text,
                expectation=expectation,
            )
