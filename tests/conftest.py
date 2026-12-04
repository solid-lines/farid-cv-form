from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def results(monkeypatch, tmp_path: Path) -> Path:
    """Send everything a run writes to tmp_path/ri/<stamp> instead of results/."""
    import offline_runner

    monkeypatch.setattr(offline_runner, "RESULTS_DIR", tmp_path)
    return tmp_path
