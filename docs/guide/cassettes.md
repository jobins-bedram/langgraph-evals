# Cassettes & Record Modes

## `CassetteStore`

`CassetteStore` persists recorded `TurnRecord` entries as human-readable JSON formatted with `sort_keys=True`, `indent=2`, and `ensure_ascii=False`.

### Turn Cache Key

Every turn is keyed by the SHA-256 hex digest of canonical JSON containing:

```json
{
  "schema_version": 1,
  "history": [...],
  "prompt": "...",
  "attachments": [...],
  "fingerprint": "..."
}
```

Because `history` is part of the key, sending the exact same prompt after different prior turns produces distinct cache keys.

## `JudgeCassetteStore`

Judge verdicts are stored in a companion file at `<stem>.judge.json` next to the turn cassette (for example, `router.json` pairs with `router.judge.json`).

Judge keys are the SHA-256 hex digest of canonical JSON containing:

```json
{
  "kind": "relevant",
  "prompt": "...",
  "response_text": "...",
  "expectation": "...",
  "judge_id": "..."
}
```

Replaying a recorded test makes zero judge LLM calls.

## Path Resolution Rules

| `cassette` argument | Resolved path |
| --- | --- |
| Absolute path (`/abs/router.json`) | Used as-is |
| Relative path (`"router.json"`) | `<cache_dir>/router.json` if configured, else `<calling_test_file_dir>/router.json` |
| Omitted (`None`) | `<base_dir>/cassettes/<test_qualname>.json` |

Configure a shared cache directory programmatically or via environment variable:

```python
from langgraph_evals import configure

configure(cache_dir="tests/cassettes")
```

Or set `EVAL_CACHE_DIR=tests/cassettes`.

## Record Modes

| Mode | On Cache Hit | On Cache Miss |
| --- | --- | --- |
| `once` (default) | Replay from cassette | Run live and save to cassette |
| `none` | Replay from cassette | Raise `CassetteMissError` naming the cassette path and prompt |
| `rewrite` | Run live and overwrite entry | Run live and save to cassette |

### Selecting a Record Mode

Precedence from highest to lowest:

1. Explicit `record_mode=` parameter on `EvalSession` or `cls.record(...)`
2. CLI flag `pytest --eval-record-mode=<once|none|rewrite>` (auto-registered via the `pytest11` plugin) or `configure(record_mode=...)`
3. `EVAL_RECORD_MODE` environment variable
4. Default: `RecordMode.ONCE`

```bash
# Strict CI replay mode (fail on any unrecorded turn or judge verdict)
uv run pytest --eval-record-mode=none

# Re-record cassettes
EVAL_RECORD_MODE=rewrite uv run pytest
```
