import inspect
from collections.abc import Awaitable, Callable, Generator, Sequence
from pathlib import Path
from typing import Any, Self

from langchain_core.messages import BaseMessage

from langgraph_evals.cassette import CassetteStore, JudgeCassetteStore, detect_caller_context
from langgraph_evals.config import RecordMode
from langgraph_evals.decision import DecisionAgent, DecisionRunner
from langgraph_evals.judge import Judge
from langgraph_evals.models import TokenUsage, ToolCallRecord
from langgraph_evals.runner import wrap_callable, wrap_graph
from langgraph_evals.session import EvalSession, TrajectoryMode, TurnRunner

_Step = Callable[[EvalSession], Awaitable[Any] | Any]


def _to_runner(target: Any) -> TurnRunner | DecisionRunner:
    if isinstance(target, TurnRunner):
        return target
    if isinstance(target, type) and issubclass(target, TurnRunner):
        return target()
    if hasattr(target, "astream_events"):
        return wrap_graph(target)
    if isinstance(target, DecisionAgent):
        return DecisionRunner(target)
    if inspect.iscoroutinefunction(target):
        return wrap_callable(target)
    raise TypeError(
        "Expected an EvalSession, TurnRunner, compiled LangGraph graph (with astream_events), "
        f"decision agent (questions, state, classify) or async turn function, got {type(target).__name__}"
    )


def record(
    target: Any,
    cassette: str | Path | None = None,
    *,
    messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
    record_mode: RecordMode | str | None = None,
    judge: Judge | None = None,
    fingerprint: str = "",
    cache_dir: str | Path | None = None,
    caller_file: Path | None = None,
    test_qualname: str | None = None,
    cassette_store: CassetteStore | None = None,
    judge_store: JudgeCassetteStore | None = None,
) -> EvalSession:
    if caller_file is None or test_qualname is None:
        detected_file, detected_qualname = detect_caller_context()
        caller_file = caller_file or detected_file
        test_qualname = test_qualname or detected_qualname

    resolved_judge = judge
    if resolved_judge is None and hasattr(target, "default_judge"):
        resolved_judge = getattr(target, "default_judge", None)

    return EvalSession(
        _to_runner(target),
        cassette=cassette,
        cassette_store=cassette_store,
        judge_store=judge_store,
        record_mode=record_mode,
        messages=messages,
        judge=resolved_judge,
        fingerprint=fingerprint,
        cache_dir=cache_dir,
        caller_file=caller_file,
        test_qualname=test_qualname,
        use_cassette=True,
    )


class ExpectChain:
    def __init__(self, session: EvalSession) -> None:
        self._session = session
        self._steps: list[_Step] = []

    @property
    def session(self) -> EvalSession:
        return self._session

    def _enqueue(self, step: _Step) -> Self:
        self._steps.append(step)
        return self

    def prompt(
        self,
        text: str,
        *,
        attachments: list[Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> Self:
        return self._enqueue(lambda s: s.prompt(text, attachments=attachments, config=config))

    def classify(self, subject: Any) -> Self:
        return self._enqueue(lambda s: s.classify(subject))

    def assert_decisions(self, **expected: Any) -> Self:
        return self._enqueue(lambda s: s.assert_decisions(**expected))

    def assert_decision(self, key: str, expected: Any) -> Self:
        return self._enqueue(lambda s: s.assert_decision(key, expected))

    def assert_only_yes(self, *keys: str) -> Self:
        return self._enqueue(lambda s: s.assert_only_yes(*keys))

    def assert_probability(self, key: str, *, above: float | None = None, below: float | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_probability(key, above=above, below=below))

    def reset(self) -> Self:
        return self._enqueue(lambda s: s.reset())

    def assert_prompted(self, times: int | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_prompted(times=times))

    def assert_not_prompted(self) -> Self:
        return self._enqueue(lambda s: s.assert_not_prompted())

    def assert_prompt(self, expected: str | Callable[[str], bool]) -> Self:
        return self._enqueue(lambda s: s.assert_prompt(expected))

    def assert_text_response(self) -> Self:
        return self._enqueue(lambda s: s.assert_text_response())

    def assert_response(self, expected: str | Callable[[str], bool]) -> Self:
        return self._enqueue(lambda s: s.assert_response(expected))

    def assert_json(self) -> Self:
        return self._enqueue(lambda s: s.assert_json())

    def assert_tool_called(
        self,
        name: str,
        predicate: Callable[[ToolCallRecord], bool] | None = None,
    ) -> Self:
        return self._enqueue(lambda s: s.assert_tool_called(name, predicate=predicate))

    def assert_tool_not_called(self, names: Sequence[str] | str) -> Self:
        return self._enqueue(lambda s: s.assert_tool_not_called(names))

    def assert_follow_trajectory(
        self,
        names: Sequence[str],
        *,
        mode: TrajectoryMode = "exact",
    ) -> Self:
        return self._enqueue(lambda s: s.assert_follow_trajectory(names, mode=mode))

    def assert_response_time_lt(self, seconds: float) -> Self:
        return self._enqueue(lambda s: s.assert_response_time_lt(seconds))

    def assert_tokens(self, predicate: Callable[[TokenUsage], bool]) -> Self:
        return self._enqueue(lambda s: s.assert_tokens(predicate))

    def assert_interrupted(self, kind: str | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_interrupted(kind=kind))

    def assert_not_interrupted(self) -> Self:
        return self._enqueue(lambda s: s.assert_not_interrupted())

    def assert_relevant(self, *, judge: Judge | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_relevant(judge=judge))

    def assert_safe(self, *, judge: Judge | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_safe(judge=judge))

    def assert_satisfy(self, expectation: str, *, judge: Judge | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_satisfy(expectation, judge=judge))

    def assert_response_judged(self, expectation: str, *, judge: Judge | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_response_judged(expectation, judge=judge))

    def assert_prompt_judged(self, expectation: str, *, judge: Judge | None = None) -> Self:
        return self._enqueue(lambda s: s.assert_prompt_judged(expectation, judge=judge))

    async def run(self) -> EvalSession:
        steps = list(self._steps)
        self._steps.clear()
        with self._session as session:
            for step in steps:
                result = step(session)
                if inspect.isawaitable(result):
                    await result
        return self._session

    def __await__(self) -> Generator[Any, None, EvalSession]:
        return self.run().__await__()


def expect(
    target: Any,
    cassette: str | Path | None = None,
    *,
    messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
    record_mode: RecordMode | str | None = None,
    judge: Judge | None = None,
    fingerprint: str = "",
    cache_dir: str | Path | None = None,
    caller_file: Path | None = None,
    test_qualname: str | None = None,
    cassette_store: CassetteStore | None = None,
    judge_store: JudgeCassetteStore | None = None,
) -> ExpectChain:
    if isinstance(target, EvalSession):
        return ExpectChain(target)

    if caller_file is None or test_qualname is None:
        detected_file, detected_qualname = detect_caller_context()
        caller_file = caller_file or detected_file
        test_qualname = test_qualname or detected_qualname

    session = record(
        target,
        cassette=cassette,
        messages=messages,
        record_mode=record_mode,
        judge=judge,
        fingerprint=fingerprint,
        cache_dir=cache_dir,
        caller_file=caller_file,
        test_qualname=test_qualname,
        cassette_store=cassette_store,
        judge_store=judge_store,
    )
    return ExpectChain(session)
