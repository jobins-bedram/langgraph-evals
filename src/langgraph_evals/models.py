from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

ToolCallStatus = Literal["ok", "error"]
TokenUsageField = Literal["input", "output", "total"]
ComparisonOp = Literal["==", "!=", "<", "<=", ">", ">="]

_COMPARATORS: dict[str, Callable[[int, int], bool]] = {
    "==": lambda left, right: left == right,
    "!=": lambda left, right: left != right,
    "<": lambda left, right: left < right,
    "<=": lambda left, right: left <= right,
    ">": lambda left, right: left > right,
    ">=": lambda left, right: left >= right,
}


class ToolCallRecord(BaseModel):
    id: str = ""
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    status: ToolCallStatus = "ok"
    duration_s: float = 0.0


class TokenUsage(BaseModel):
    input: int = 0
    output: int = 0
    total: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input=self.input + other.input,
            output=self.output + other.output,
            total=self.total + other.total,
        )

    def where(self, field: TokenUsageField, op: ComparisonOp, value: int) -> bool:
        if field not in ("input", "output", "total"):
            raise ValueError(f"Unknown TokenUsage field: {field!r}")
        comparator = _COMPARATORS.get(op)
        if comparator is None:
            raise ValueError(f"Unsupported comparison operator: {op!r}")
        return comparator(getattr(self, field), value)


class TurnRecord(BaseModel):
    prompt: str
    response_text: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    nodes_visited: list[str] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    response_time_s: float = 0.0
    interrupt: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


class JudgeVerdict(BaseModel):
    passed: bool
    score: float | None = None
    reason: str = ""
    judge_id: str = ""


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def serialize_message(message: BaseMessage | dict[str, Any]) -> dict[str, Any]:
    if isinstance(message, dict):
        return dict(message)

    role_map = {
        "human": "user",
        "ai": "assistant",
        "system": "system",
        "tool": "tool",
    }
    data: dict[str, Any] = {
        "role": role_map.get(message.type, message.type),
        "content": message.content,
    }
    if message.id is not None:
        data["id"] = message.id
    if message.name is not None:
        data["name"] = message.name
    if isinstance(message, AIMessage) and message.tool_calls:
        data["tool_calls"] = [dict(tc) for tc in message.tool_calls]
    if isinstance(message, ToolMessage):
        data["tool_call_id"] = message.tool_call_id
    return data


def deserialize_message(message: BaseMessage | dict[str, Any]) -> BaseMessage:
    if isinstance(message, BaseMessage):
        return message

    role = str(message.get("role") or message.get("type") or "user")
    content = message.get("content", "")
    name = message.get("name")
    msg_id = message.get("id")

    if role in ("user", "human"):
        return HumanMessage(content=content, name=name, id=msg_id)
    if role in ("assistant", "ai"):
        tool_calls = message.get("tool_calls") or []
        return AIMessage(content=content, name=name, id=msg_id, tool_calls=tool_calls)
    if role == "system":
        return SystemMessage(content=content, name=name, id=msg_id)
    if role == "tool":
        return ToolMessage(
            content=content,
            tool_call_id=str(message.get("tool_call_id", "")),
            name=name,
            id=msg_id,
        )
    return HumanMessage(content=content, name=name, id=msg_id)
