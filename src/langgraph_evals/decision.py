import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from langgraph_evals.models import TurnRecord


@runtime_checkable
class DecisionOutcome(Protocol):
    def as_dict(self) -> Mapping[str, Any]: ...

    def probabilities(self) -> Mapping[str, float]: ...


@runtime_checkable
class DecisionAgent(Protocol):
    def questions(self) -> Mapping[str, Any]: ...

    def state(self) -> Any: ...

    async def classify(self) -> DecisionOutcome: ...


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


def state_key(agent: DecisionAgent) -> str:
    return json.dumps(agent.state(), sort_keys=True, default=str, ensure_ascii=False)


class DecisionRunner:
    def __init__(self, agent: DecisionAgent) -> None:
        self.agent = agent
        self.fingerprint = questions_fingerprint(agent)

    async def run_decision(self) -> TurnRecord:
        prompt = state_key(self.agent)
        started_at = time.monotonic()
        outcome = await self.agent.classify()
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
