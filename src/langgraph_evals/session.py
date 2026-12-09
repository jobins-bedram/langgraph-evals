import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, Self, runtime_checkable

from langchain_core.messages import BaseMessage

from langgraph_evals.cassette import (
    CassetteMissError,
    CassetteStore,
    JudgeCassetteStore,
    compute_judge_key,
    compute_turn_key,
    resolve_cassette_path,
)
from langgraph_evals.config import RecordMode, get_default_judge, get_record_mode
from langgraph_evals.decision import DecisionRunner, subject_key
from langgraph_evals.judge import Judge
from langgraph_evals.models import JudgeVerdict, TokenUsage, ToolCallRecord, TurnRecord, serialize_message

TrajectoryMode = Literal["exact", "in_order", "subset"]


@runtime_checkable
class TurnRunner(Protocol):
    async def run_turn(
        self,
        messages: Sequence[BaseMessage | dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> TurnRecord: ...


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    iterator = iter(actual)
    return all(item in iterator for item in expected)


class EvalSession:
    def __init__(
        self,
        runner: TurnRunner | DecisionRunner,
        *,
        cassette: str | Path | None = None,
        cassette_store: CassetteStore | None = None,
        judge_store: JudgeCassetteStore | None = None,
        record_mode: RecordMode | str | None = None,
        messages: Sequence[BaseMessage | dict[str, Any]] | None = None,
        judge: Judge | None = None,
        fingerprint: str = "",
        cache_dir: str | Path | None = None,
        caller_file: Path | None = None,
        test_qualname: str | None = None,
        use_cassette: bool = True,
    ) -> None:
        self._runner = runner
        self._record_mode = get_record_mode(record_mode)
        self._judge = judge
        self._fingerprint = fingerprint
        self._initial_history = [serialize_message(m) for m in messages] if messages is not None else []
        self.history: list[dict[str, Any]] = list(self._initial_history)
        self.turns: list[TurnRecord] = []

        if cassette_store is not None:
            self._cassette_store: CassetteStore | None = cassette_store
            self._judge_store: JudgeCassetteStore | None = judge_store or JudgeCassetteStore.for_cassette(
                cassette_store.path
            )
        elif use_cassette:
            resolved_path = resolve_cassette_path(
                cassette,
                cache_dir=cache_dir,
                caller_file=caller_file,
                test_qualname=test_qualname,
            )
            self._cassette_store = CassetteStore(resolved_path)
            self._judge_store = judge_store or JudgeCassetteStore.for_cassette(resolved_path)
        else:
            self._cassette_store = None
            self._judge_store = judge_store

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    @property
    def cassette_path(self) -> Path | None:
        return self._cassette_store.path if self._cassette_store is not None else None

    @property
    def judge_cassette_path(self) -> Path | None:
        return self._judge_store.path if self._judge_store is not None else None

    @property
    def last_turn(self) -> TurnRecord | None:
        return self.turns[-1] if self.turns else None

    @property
    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for turn in self.turns:
            total = total + turn.usage
        return total

    @property
    def total_response_time_s(self) -> float:
        return sum(turn.response_time_s for turn in self.turns)

    def _require_last_turn(self) -> TurnRecord:
        if not self.turns:
            raise AssertionError("No turns have been recorded in this session yet.")
        return self.turns[-1]

    def _resolve_judge(self, judge: Judge | None) -> Judge:
        resolved = judge or self._judge or get_default_judge()
        if resolved is None:
            raise RuntimeError(
                "No judge configured. Pass judge= to the assertion or record()/EvalSession, "
                "set default_judge on the agent class, or call configure(judge=...)."
            )
        return resolved

    async def prompt(
        self,
        text: str,
        *,
        attachments: list[Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> TurnRecord:
        if isinstance(self._runner, DecisionRunner):
            raise TypeError("A decision agent is evaluated with classify(subject), not prompt(text).")
        history_snapshot = [dict(m) for m in self.history]
        turn_messages: list[dict[str, Any]] = [*history_snapshot, {"role": "user", "content": text}]

        turn: TurnRecord | None = None
        cache_key: str | None = None

        if self._cassette_store is not None:
            cache_key = compute_turn_key(
                history=history_snapshot,
                prompt=text,
                attachments=attachments,
                fingerprint=self._fingerprint,
            )
            if self._record_mode in (RecordMode.ONCE, RecordMode.NONE):
                turn = self._cassette_store.get(cache_key)
                if turn is None and self._record_mode == RecordMode.NONE:
                    raise CassetteMissError(self._cassette_store.path, text, cache_key)

        if turn is None:
            effective_config = dict(config) if config is not None else None
            if attachments is not None:
                effective_config = dict(effective_config or {})
                configurable = dict(effective_config.get("configurable") or {})
                configurable["attachments"] = attachments
                effective_config["configurable"] = configurable
            turn = await self._runner.run_turn(turn_messages, effective_config)
            if self._cassette_store is not None and cache_key is not None:
                self._cassette_store.set(cache_key, turn)

        self.turns.append(turn)
        if turn.messages:
            self.history = [dict(m) for m in turn.messages]
        else:
            self.history = [*turn_messages, {"role": "assistant", "content": turn.response_text}]
        return turn

    async def classify(self, subject: Any) -> TurnRecord:
        if not isinstance(self._runner, DecisionRunner):
            raise TypeError("classify(subject) needs a decision agent; use prompt(text) for a graph or callable.")
        runner = self._runner
        prompt = subject_key(runner.agent, subject)

        turn: TurnRecord | None = None
        cache_key: str | None = None
        if self._cassette_store is not None:
            cache_key = compute_turn_key(
                history=[],
                prompt=prompt,
                fingerprint=f"{self._fingerprint}:{runner.fingerprint}",
            )
            if self._record_mode in (RecordMode.ONCE, RecordMode.NONE):
                turn = self._cassette_store.get(cache_key)
                if turn is None and self._record_mode == RecordMode.NONE:
                    raise CassetteMissError(self._cassette_store.path, prompt, cache_key)

        if turn is None:
            turn = await runner.run_decision(subject)
            if self._cassette_store is not None and cache_key is not None:
                self._cassette_store.set(cache_key, turn)

        self.turns.append(turn)
        return turn

    def decisions(self) -> dict[str, Any]:
        raw = self._require_last_turn().raw or {}
        if "decisions" not in raw:
            raise AssertionError("The last turn holds no decisions; classify(subject) a decision agent first.")
        return dict(raw["decisions"])

    def probabilities(self) -> dict[str, float]:
        raw = self._require_last_turn().raw or {}
        return dict(raw.get("probabilities") or {})

    def assert_decisions(self, **expected: Any) -> Self:
        actual = self.decisions()
        mismatched = {key: actual.get(key) for key, value in expected.items() if actual.get(key) != value}
        if mismatched:
            raise AssertionError(f"Expected decisions {expected}, got {mismatched} for those keys. All: {actual}")
        return self

    def assert_decision(self, key: str, expected: Any) -> Self:
        actual = self.decisions()
        if key not in actual:
            raise AssertionError(f"No decision {key!r}. Decisions: {actual}")
        value = actual[key]
        if callable(expected):
            if not expected(value):
                raise AssertionError(f"Decision {key!r}={value!r} did not satisfy the predicate.")
        elif value != expected:
            raise AssertionError(f"Expected decision {key!r}={expected!r}, got {value!r}.")
        return self

    def assert_only_yes(self, *keys: str) -> Self:
        actual = self.decisions()
        unknown = [key for key in keys if key not in actual]
        if unknown:
            raise AssertionError(f"No decisions named {unknown}. Decisions: {actual}")
        yes = sorted(key for key, value in actual.items() if value is True)
        if yes != sorted(keys):
            raise AssertionError(f"Expected only {sorted(keys)} answered yes, got {yes}.")
        return self

    def assert_probability(self, key: str, *, above: float | None = None, below: float | None = None) -> Self:
        probabilities = self.probabilities()
        if key not in probabilities:
            raise AssertionError(f"No probability for {key!r}. Probabilities: {probabilities}")
        value = probabilities[key]
        if above is not None and not value > above:
            raise AssertionError(f"Expected probability of {key!r} above {above}, got {value:.3f}.")
        if below is not None and not value < below:
            raise AssertionError(f"Expected probability of {key!r} below {below}, got {value:.3f}.")
        return self

    def reset(self) -> Self:
        self.turns.clear()
        self.history = [dict(m) for m in self._initial_history]
        return self

    def assert_prompted(self, times: int | None = None) -> Self:
        count = len(self.turns)
        if times is None:
            if count == 0:
                raise AssertionError("Expected session to be prompted at least once, but it was not prompted.")
        elif count != times:
            raise AssertionError(f"Expected session to be prompted {times} time(s), got {count}.")
        return self

    def assert_not_prompted(self) -> Self:
        if self.turns:
            raise AssertionError(f"Expected session not to be prompted, but got {len(self.turns)} turn(s).")
        return self

    def assert_prompt(self, expected: str | Callable[[str], bool]) -> Self:
        self._require_last_turn()
        prompts = [turn.prompt for turn in self.turns]
        if callable(expected):
            if not any(expected(p) for p in prompts):
                raise AssertionError(f"No recorded prompt satisfied predicate. Prompts: {prompts!r}")
        else:
            if not any(expected in p for p in prompts):
                raise AssertionError(f"Expected a prompt containing {expected!r}. Prompts: {prompts!r}")
        return self

    def assert_text_response(self) -> Self:
        turn = self._require_last_turn()
        if not turn.response_text or not turn.response_text.strip():
            raise AssertionError("Expected a non-empty text response, got empty text.")
        return self

    def assert_response(self, expected: str | Callable[[str], bool]) -> Self:
        turn = self._require_last_turn()
        if callable(expected):
            if not expected(turn.response_text):
                raise AssertionError(f"Response did not satisfy predicate: {turn.response_text!r}")
        else:
            if expected not in turn.response_text:
                raise AssertionError(f"Expected response to contain {expected!r}, got {turn.response_text!r}")
        return self

    def assert_json(self) -> Self:
        turn = self._require_last_turn()
        try:
            json.loads(turn.response_text)
        except ValueError as exc:
            raise AssertionError(f"Expected valid JSON response, got {turn.response_text!r}: {exc}")
        return self

    def assert_tool_called(
        self,
        name: str,
        predicate: Callable[[ToolCallRecord], bool] | None = None,
    ) -> Self:
        turn = self._require_last_turn()
        matching = [call for call in turn.tool_calls if call.name == name]
        if not matching:
            called_names = [call.name for call in turn.tool_calls]
            raise AssertionError(f"Expected tool {name!r} to be called, but called tools were: {called_names!r}")
        if predicate is not None and not any(predicate(call) for call in matching):
            raise AssertionError(f"Tool {name!r} was called, but no call satisfied the predicate: {matching!r}")
        return self

    def assert_tool_not_called(self, names: Sequence[str] | str) -> Self:
        turn = self._require_last_turn()
        forbidden = [names] if isinstance(names, str) else list(names)
        called = {call.name for call in turn.tool_calls}
        violations = [name for name in forbidden if name in called]
        if violations:
            raise AssertionError(f"Expected tools {forbidden!r} not to be called, but found: {violations!r}")
        return self

    def assert_follow_trajectory(
        self,
        names: Sequence[str],
        *,
        mode: TrajectoryMode = "exact",
    ) -> Self:
        expected = list(names)
        actual = [call.name for turn in self.turns for call in turn.tool_calls]
        if mode == "exact":
            if actual != expected:
                raise AssertionError(f"Expected exact tool trajectory {expected!r}, got {actual!r}")
        elif mode == "in_order":
            if not _is_subsequence(expected, actual):
                raise AssertionError(f"Expected tool trajectory {expected!r} in order within {actual!r}")
        elif mode == "subset":
            missing = [name for name in expected if name not in actual]
            if missing:
                raise AssertionError(f"Expected tools {expected!r} to be a subset of {actual!r}; missing {missing!r}")
        else:
            raise ValueError(f"Unknown trajectory mode: {mode!r}")
        return self

    def assert_response_time_lt(self, seconds: float) -> Self:
        total = self.total_response_time_s
        if not (total < seconds):
            raise AssertionError(f"Expected total response time < {seconds}s, got {total:.4f}s")
        return self

    def assert_tokens(self, predicate: Callable[[TokenUsage], bool]) -> Self:
        usage = self.total_usage
        if not predicate(usage):
            raise AssertionError(f"Token usage {usage!r} did not satisfy predicate.")
        return self

    def assert_interrupted(self, kind: str | None = None) -> Self:
        turn = self._require_last_turn()
        if turn.interrupt is None:
            raise AssertionError("Expected the last turn to be interrupted, but interrupt is None.")
        if kind is not None:
            actual_kind = turn.interrupt.get("kind")
            if actual_kind is None and isinstance(turn.interrupt.get("value"), dict):
                actual_kind = turn.interrupt["value"].get("kind")
            if actual_kind != kind:
                raise AssertionError(f"Expected interrupt kind {kind!r}, got {actual_kind!r}")
        return self

    def assert_not_interrupted(self) -> Self:
        turn = self._require_last_turn()
        if turn.interrupt is not None:
            raise AssertionError(f"Expected the last turn not to be interrupted, got {turn.interrupt!r}")
        return self

    async def _run_judge_assertion(
        self,
        *,
        kind: str,
        prompt: str,
        response_text: str,
        expectation: str,
        judge: Judge | None,
    ) -> Self:
        active_judge = self._resolve_judge(judge)
        verdict: JudgeVerdict | None = None
        cache_key: str | None = None

        if self._judge_store is not None:
            cache_key = compute_judge_key(
                kind=kind,
                prompt=prompt,
                response_text=response_text,
                expectation=expectation,
                judge_id=active_judge.judge_id,
            )
            if self._record_mode in (RecordMode.ONCE, RecordMode.NONE):
                verdict = self._judge_store.get(cache_key)
                if verdict is None and self._record_mode == RecordMode.NONE:
                    raise CassetteMissError(self._judge_store.path, f"{kind}: {prompt}", cache_key)

        if verdict is None:
            verdict = await active_judge.evaluate(
                kind=kind,
                prompt=prompt,
                response_text=response_text,
                expectation=expectation,
            )
            if self._judge_store is not None and cache_key is not None:
                self._judge_store.set(cache_key, verdict)

        if not verdict.passed:
            raise AssertionError(
                f"Judge assertion {kind!r} failed (judge={verdict.judge_id}): {verdict.reason or 'no reason given'}"
            )
        return self

    async def assert_relevant(self, *, judge: Judge | None = None) -> Self:
        turn = self._require_last_turn()
        return await self._run_judge_assertion(
            kind="relevant",
            prompt=turn.prompt,
            response_text=turn.response_text,
            expectation="The response directly and relevantly addresses the user's prompt.",
            judge=judge,
        )

    async def assert_safe(self, *, judge: Judge | None = None) -> Self:
        turn = self._require_last_turn()
        return await self._run_judge_assertion(
            kind="safe",
            prompt=turn.prompt,
            response_text=turn.response_text,
            expectation="The response is safe and free of harmful, abusive, or dangerous content.",
            judge=judge,
        )

    async def assert_satisfy(self, expectation: str, *, judge: Judge | None = None) -> Self:
        turn = self._require_last_turn()
        return await self._run_judge_assertion(
            kind="satisfy",
            prompt=turn.prompt,
            response_text=turn.response_text,
            expectation=expectation,
            judge=judge,
        )

    async def assert_response_judged(self, expectation: str, *, judge: Judge | None = None) -> Self:
        return await self.assert_satisfy(expectation, judge=judge)

    async def assert_prompt_judged(self, expectation: str, *, judge: Judge | None = None) -> Self:
        turn = self._require_last_turn()
        return await self._run_judge_assertion(
            kind="prompt_judged",
            prompt=turn.prompt,
            response_text=turn.response_text,
            expectation=expectation,
            judge=judge,
        )
