import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

from langgraph_evals.config import get_cache_dir, get_current_test_context
from langgraph_evals.models import JudgeVerdict, TurnRecord

CASSETTE_SCHEMA_VERSION = 1

_PACKAGE_ROOT = Path(__file__).resolve().parent


class CassetteMissError(RuntimeError):
    def __init__(self, cassette_path: Path, prompt: str, key: str = "") -> None:
        self.cassette_path = cassette_path
        self.prompt = prompt
        self.key = key
        detail = f"Cassette miss in {cassette_path} for prompt {prompt!r}"
        if key:
            detail = f"{detail} (key={key[:12]})"
        super().__init__(detail)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256_hex(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _dump_json_file(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False)
    path.write_text(f"{serialized}\n", encoding="utf-8")


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in cassette {path}")
    return loaded


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return cleaned or "default"


def detect_caller_context() -> tuple[Path | None, str | None]:
    test_file, test_qualname = get_current_test_context()
    frame = inspect.currentframe()
    caller_file: Path | None = None
    caller_func: str | None = None
    try:
        current = frame.f_back if frame is not None else None
        while current is not None:
            filename = Path(current.f_code.co_filename).resolve()
            if _PACKAGE_ROOT not in filename.parents and filename != _PACKAGE_ROOT:
                caller_file = filename
                caller_func = current.f_code.co_qualname
                break
            current = current.f_back
    finally:
        del frame

    return (
        caller_file or test_file,
        test_qualname or caller_func,
    )


def resolve_cassette_path(
    cassette: str | Path | None,
    *,
    cache_dir: str | Path | None = None,
    caller_file: Path | None = None,
    test_qualname: str | None = None,
) -> Path:
    configured_cache_dir = get_cache_dir(cache_dir)

    if cassette is not None:
        candidate = Path(cassette)
        if candidate.is_absolute():
            return candidate
        if configured_cache_dir is not None:
            return configured_cache_dir / candidate
        detected_file, _ = detect_caller_context()
        base_file = caller_file or detected_file
        if base_file is not None:
            return _beside(base_file) / candidate
        return Path.cwd() / candidate

    detected_file, detected_qualname = detect_caller_context()
    base_file = caller_file or detected_file
    qualname = _sanitize_filename(test_qualname or detected_qualname or "session")
    if configured_cache_dir is not None:
        return configured_cache_dir / "cassettes" / f"{qualname}.json"
    if base_file is not None:
        return _beside(base_file) / f"{qualname}.json"
    return Path.cwd() / "cassettes" / f"{qualname}.json"


def _beside(test_file: Path) -> Path:
    resolved = test_file.resolve()
    return resolved.parent / resolved.stem


def compute_turn_key(
    *,
    history: list[dict[str, Any]],
    prompt: str,
    attachments: list[Any] | None = None,
    fingerprint: str = "",
    schema_version: int = CASSETTE_SCHEMA_VERSION,
) -> str:
    payload = {
        "schema_version": schema_version,
        "history": history,
        "prompt": prompt,
        "attachments": attachments or [],
        "fingerprint": fingerprint,
    }
    return _sha256_hex(payload)


def compute_judge_key(
    *,
    kind: str,
    prompt: str,
    response_text: str,
    expectation: str,
    judge_id: str,
) -> str:
    payload = {
        "kind": kind,
        "prompt": prompt,
        "response_text": response_text,
        "expectation": expectation,
        "judge_id": judge_id,
    }
    return _sha256_hex(payload)


class CassetteStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] | None = None

    def _ensure_loaded(self) -> dict[str, dict[str, Any]]:
        if self._entries is None:
            data = _load_json_file(self.path)
            entries = data.get("entries", data)
            self._entries = dict(entries) if isinstance(entries, dict) else {}
        return self._entries

    def get(self, key: str) -> TurnRecord | None:
        entries = self._ensure_loaded()
        raw = entries.get(key)
        if raw is None:
            return None
        return TurnRecord.model_validate(raw)

    def set(self, key: str, record: TurnRecord) -> None:
        entries = self._ensure_loaded()
        entries[key] = record.model_dump(mode="json")
        _dump_json_file(self.path, {"schema_version": CASSETTE_SCHEMA_VERSION, "entries": entries})

    def judge_path(self) -> Path:
        return self.path.with_name(f"{self.path.stem}.judge.json")


class JudgeCassetteStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] | None = None

    @classmethod
    def for_cassette(cls, cassette_path: Path) -> "JudgeCassetteStore":
        return cls(cassette_path.with_name(f"{cassette_path.stem}.judge.json"))

    def _ensure_loaded(self) -> dict[str, dict[str, Any]]:
        if self._entries is None:
            data = _load_json_file(self.path)
            entries = data.get("entries", data)
            self._entries = dict(entries) if isinstance(entries, dict) else {}
        return self._entries

    def get(self, key: str) -> JudgeVerdict | None:
        entries = self._ensure_loaded()
        raw = entries.get(key)
        if raw is None:
            return None
        return JudgeVerdict.model_validate(raw)

    def set(self, key: str, verdict: JudgeVerdict) -> None:
        entries = self._ensure_loaded()
        entries[key] = verdict.model_dump(mode="json")
        _dump_json_file(self.path, {"schema_version": CASSETTE_SCHEMA_VERSION, "entries": entries})
