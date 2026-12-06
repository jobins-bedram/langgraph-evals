import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class RecordMode(StrEnum):
    ONCE = "once"
    NONE = "none"
    REWRITE = "rewrite"


@dataclass
class _RuntimeConfig:
    cache_dir: Path | None = None
    record_mode_override: RecordMode | None = None
    default_judge: Any = None
    current_test_file: Path | None = None
    current_test_qualname: str | None = None


_CONFIG = _RuntimeConfig()


def parse_record_mode(value: RecordMode | str) -> RecordMode:
    if isinstance(value, RecordMode):
        return value
    normalized = value.strip().lower()
    try:
        return RecordMode(normalized)
    except ValueError:
        valid = ", ".join(m.value for m in RecordMode)
        raise ValueError(f"Invalid record mode {value!r}; expected one of: {valid}")


def get_record_mode(explicit: RecordMode | str | None = None) -> RecordMode:
    if explicit is not None:
        return parse_record_mode(explicit)
    if _CONFIG.record_mode_override is not None:
        return _CONFIG.record_mode_override
    env_value = os.environ.get("EVAL_RECORD_MODE")
    if env_value:
        return parse_record_mode(env_value)
    return RecordMode.ONCE


def get_cache_dir(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    if _CONFIG.cache_dir is not None:
        return _CONFIG.cache_dir
    env_dir = os.environ.get("EVAL_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return None


def get_default_judge() -> Any:
    return _CONFIG.default_judge


def get_current_test_context() -> tuple[Path | None, str | None]:
    return _CONFIG.current_test_file, _CONFIG.current_test_qualname


def set_current_test_context(test_file: Path | None, qualname: str | None) -> None:
    _CONFIG.current_test_file = test_file
    _CONFIG.current_test_qualname = qualname


def configure(
    *,
    cache_dir: str | Path | None = None,
    record_mode: RecordMode | str | None = None,
    judge: Any = None,
) -> None:
    if cache_dir is not None:
        _CONFIG.cache_dir = Path(cache_dir)
    if record_mode is not None:
        _CONFIG.record_mode_override = parse_record_mode(record_mode)
    if judge is not None:
        _CONFIG.default_judge = judge


def reset_config() -> None:
    _CONFIG.cache_dir = None
    _CONFIG.record_mode_override = None
    _CONFIG.default_judge = None
    _CONFIG.current_test_file = None
    _CONFIG.current_test_qualname = None
