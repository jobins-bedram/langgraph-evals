from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from langgraph_evals.config import configure, parse_record_mode, set_current_test_context


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("langgraph-evals")
    group.addoption(
        "--eval-record-mode",
        action="store",
        default=None,
        choices=["once", "none", "rewrite"],
        help="Record mode for langgraph-evals cassettes (once, none, rewrite).",
    )


def pytest_configure(config: pytest.Config) -> None:
    mode = config.getoption("--eval-record-mode", default=None)
    if mode is not None:
        configure(record_mode=parse_record_mode(str(mode)))


@pytest.fixture(autouse=True)
def _langgraph_evals_test_context(request: pytest.FixtureRequest) -> Generator[None, Any, None]:
    node_path = Path(str(request.path)).resolve()
    qualname = request.node.nodeid.split("::", 1)[-1].replace("::", ".")
    set_current_test_context(node_path, qualname)
    try:
        yield
    finally:
        set_current_test_context(None, None)
