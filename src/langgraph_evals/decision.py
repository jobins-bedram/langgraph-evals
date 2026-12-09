import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from langgraph_evals.models import JudgeVerdict, TurnRecord


@runtime_checkable
class DecisionOutcome(Protocol):
    def as_dict(self) -> Mapping[str, Any]: ...

    def probabilities(self) -> Mapping[str, float]: ...


@runtime_checkable
class DecisionAgent(Protocol):
    def questions(self) -> Mapping[str, Any]: ...

    def state(self, subject: Any) -> Any: ...

    async def classify(self, subject: Any) -> DecisionOutcome: ...


def _describe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dict__"):
        return {key: item for key, item in vars(value).items() if not key.startswith("_")}
    return repr(value)


def questions_fingerprint(agent: DecisionAgent) -> str:
    described = {
        key: {"type": type(question).__name__, **_describe(question)} for key, question in agent.questions().items()
    }
    payload = json.dumps(described, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def subject_key(agent: DecisionAgent, subject: Any) -> str:
    return json.dumps(agent.state(subject), sort_keys=True, default=str, ensure_ascii=False)


class DecisionRunner:
    def __init__(self, agent: DecisionAgent) -> None:
        self.agent = agent
        self.fingerprint = questions_fingerprint(agent)

    async def run_decision(self, subject: Any) -> TurnRecord:
        prompt = subject_key(self.agent, subject)
        started_at = time.monotonic()
        outcome = await self.agent.classify(subject)
        response_time_s = time.monotonic() - started_at
        decisions = dict(outcome.as_dict())
        probabilities = dict(outcome.probabilities())
        response_text = json.dumps(decisions, sort_keys=True, default=str)
        return TurnRecord(
            prompt=prompt,
            response_text=response_text,
            messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": response_text}],
            response_time_s=response_time_s,
            raw={"decisions": decisions, "probabilities": probabilities},
        )


@dataclass(frozen=True)
class JudgeRequest:
    kind: str
    prompt: str
    response_text: str
    expectation: str


class DecisionJudgeAgent:
    def __init__(self, agent: DecisionAgent, *, judge_id: str | None = None, key: str = "passed") -> None:
        self._agent = agent
        self._key = key
        self._judge_id = judge_id or f"decision:{type(agent).__name__}"

    @property
    def judge_id(self) -> str:
        return self._judge_id

    async def evaluate(self, *, kind: str, prompt: str, response_text: str, expectation: str) -> JudgeVerdict:
        outcome = await self._agent.classify(JudgeRequest(kind, prompt, response_text, expectation))
        passed = outcome.as_dict()[self._key]
        score = outcome.probabilities().get(self._key)
        reason = f"decision probability={score:.3f}" if score is not None else f"decision={passed}"
        return JudgeVerdict(passed=bool(passed), score=score, reason=reason, judge_id=self._judge_id)
