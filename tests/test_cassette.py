from pathlib import Path

import pytest

from langgraph_evals.cassette import (
    CassetteMissError,
    CassetteStore,
    JudgeCassetteStore,
    compute_judge_key,
    compute_turn_key,
    resolve_cassette_path,
)
from langgraph_evals.config import RecordMode, configure, get_record_mode, reset_config
from langgraph_evals.models import JudgeVerdict, TurnRecord


@pytest.fixture(autouse=True)
def _clean_config() -> None:
    reset_config()


def test_cassette_json_format_sorted_indented_utf8(tmp_path: Path) -> None:
    path = tmp_path / "sample.json"
    store = CassetteStore(path)
    record = TurnRecord(prompt="こんにちは", response_text="café ☕")
    store.set("k1", record)

    raw = path.read_text(encoding="utf-8")
    assert "こんにちは" in raw
    assert "café ☕" in raw
    assert "\\u" not in raw
    assert '  "entries": {' in raw
    assert raw.endswith("\n")


def test_turn_key_differs_for_same_prompt_with_different_history() -> None:
    key_turn_1 = compute_turn_key(history=[], prompt="tell me more")
    key_turn_2 = compute_turn_key(
        history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        prompt="tell me more",
    )
    key_with_attachment = compute_turn_key(history=[], prompt="tell me more", attachments=[{"type": "pdf"}])
    key_with_fingerprint = compute_turn_key(history=[], prompt="tell me more", fingerprint="model-v2")

    assert len({key_turn_1, key_turn_2, key_with_attachment, key_with_fingerprint}) == 4


def test_path_resolution_rules(tmp_path: Path) -> None:
    abs_path = tmp_path / "abs" / "c.json"
    assert resolve_cassette_path(abs_path) == abs_path

    caller = tmp_path / "tests" / "test_foo.py"
    assert resolve_cassette_path("router.json", caller_file=caller) == tmp_path / "tests" / "test_foo" / "router.json"

    configure(cache_dir=tmp_path / "cache")
    assert resolve_cassette_path("router.json", caller_file=caller) == tmp_path / "cache" / "router.json"
    assert (
        resolve_cassette_path(None, caller_file=caller, test_qualname="test_router")
        == tmp_path / "cache" / "cassettes" / "test_router.json"
    )

    reset_config()
    assert (
        resolve_cassette_path(None, caller_file=caller, test_qualname="TestSuite.test_case")
        == tmp_path / "tests" / "test_foo" / "TestSuite.test_case.json"
    )


def test_judge_cassette_store_path_and_roundtrip(tmp_path: Path) -> None:
    cassette_path = tmp_path / "router.json"
    judge_store = JudgeCassetteStore.for_cassette(cassette_path)
    assert judge_store.path == tmp_path / "router.judge.json"

    key = compute_judge_key(
        kind="relevant",
        prompt="hello",
        response_text="hi there",
        expectation="relevant",
        judge_id="mock-judge",
    )
    verdict = JudgeVerdict(passed=True, score=1.0, reason="looks good", judge_id="mock-judge")
    judge_store.set(key, verdict)

    reloaded = JudgeCassetteStore(judge_store.path)
    assert reloaded.get(key) == verdict


def test_record_mode_env_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_RECORD_MODE", raising=False)
    assert get_record_mode() == RecordMode.ONCE

    monkeypatch.setenv("EVAL_RECORD_MODE", "none")
    assert get_record_mode() == RecordMode.NONE

    configure(record_mode="rewrite")
    assert get_record_mode() == RecordMode.REWRITE
    assert get_record_mode("once") == RecordMode.ONCE


def test_cassette_miss_error_names_cassette_and_prompt(tmp_path: Path) -> None:
    path = tmp_path / "router.json"
    err = CassetteMissError(path, "find python jobs", "abcdef1234567890")
    assert str(path) in str(err)
    assert "find python jobs" in str(err)
