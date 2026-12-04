"""offline_runner.py: JSON, DHIS2 payloads, scores and debugging images.

The ``results`` fixture (tests/conftest.py) sends every output to tmp_path.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import offline_runner
from evaluations.samples import REAL_RI_DIR, expected_json_path
from form.ri import SECTION_B_NAME, SECTION_H_NAME

STAMP = "20261204T090000Z"
PHOTO_B = REAL_RI_DIR / "Sample 1" / "Sample-1-B.jpg"
PHOTO_H = REAL_RI_DIR / "Sample 1" / "Sample-1-H.jpg"
SAMPLE_1_EXPORT = REAL_RI_DIR / "Sample 1" / "RI21-01_dataValues.json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _warnings(monkeypatch) -> list[str]:
    """Collect the runner's warnings."""
    messages: list[str] = []
    monkeypatch.setattr(
        offline_runner.logger,
        "warning",
        lambda message, *args: messages.append(message % args),
    )
    return messages


def _blank_photo(folder: Path, name: str = "Sample-99-B.jpg") -> Path:
    """A photo with no corner squares, which the processor refuses."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    assert cv2.imwrite(str(path), np.full((400, 600, 3), 200, np.uint8))
    return path


def test_outputs_follow_the_results_layout(results: Path) -> None:
    run_dir = results / "ri" / STAMP

    assert offline_runner.section_json_path(PHOTO_B, STAMP) == (
        run_dir / "Sample-1" / "Sample-1-B.json"
    )
    assert offline_runner.debugging_image_path(Path("Sample-10-H.jpg"), STAMP) == (
        run_dir / "Sample-10" / "Sample-10-H-processed.png"
    )
    assert offline_runner.section_json_path(Path("IMG_0042.jpg"), STAMP) == (
        run_dir / "IMG_0042" / "IMG_0042.json"
    )
    assert offline_runner.metrics_csv_path(STAMP) == run_dir / "metrics.csv"


def test_writes_json_and_the_dhis2_payload(results: Path) -> None:
    run = offline_runner.run(
        [(SECTION_B_NAME, PHOTO_B), (SECTION_H_NAME, PHOTO_H)], stamp=STAMP
    )

    sample = results / "ri" / STAMP / "Sample-1"
    assert run.paths == [sample / "Sample-1-B.json", sample / "Sample-1-H.json"]
    assert run.metric_rows == []
    assert run.failed == 0
    section_b = json.loads((sample / "Sample-1-B.json").read_text(encoding="utf-8"))
    assert section_b["section"] == SECTION_B_NAME
    assert len(section_b["fields"]) == 6
    payload = json.loads((sample / "Sample-1.dataValueSet.json").read_text(encoding="utf-8"))
    assert payload["dataValues"]
    assert not (results / "ri" / STAMP / "metrics.csv").exists()


def test_unread_photo_gets_no_json_without_scores(results: Path, monkeypatch) -> None:
    """An unreadable photo is not written as an empty sheet."""
    warnings = _warnings(monkeypatch)
    blank = _blank_photo(results / "photos")

    run = offline_runner.run(
        [(SECTION_B_NAME, blank), (SECTION_B_NAME, PHOTO_B)], stamp=STAMP
    )

    assert [path.name for path in run.paths] == ["Sample-1-B.json"]
    assert run.failed == 1
    assert not (results / "ri" / STAMP / "Sample-99").exists()
    assert any(
        str(blank) in message and "corner squares were not found" in message
        for message in warnings
    )


def test_unread_photo_is_scored_as_empty_with_scores(results: Path, monkeypatch) -> None:
    """An unreadable photo counts against the scores instead of dropping out of them."""
    warnings = _warnings(monkeypatch)
    monkeypatch.setattr(offline_runner, "build_real_ground_truth", lambda exports=None: [])
    blank = _blank_photo(results / "photos")
    expected = expected_json_path(blank)
    expected.parent.mkdir()
    shutil.copy(expected_json_path(PHOTO_B), expected)

    run = offline_runner.run([(SECTION_B_NAME, blank)], stamp=STAMP, evaluate=True)

    payload = json.loads(run.paths[0].read_text(encoding="utf-8"))
    assert [field["value"] for field in payload["fields"]] == [None] * 6
    assert run.failed == 0
    assert [row["photo"] for row in run.metric_rows] == ["Sample-99-B.jpg"]
    assert any(
        "Sample-99-B.jpg" in message and "scored as empty" in message
        for message in warnings
    )


def test_scores_sample_1_on_this_machine(results: Path) -> None:
    run = offline_runner.run(
        [(SECTION_B_NAME, PHOTO_B), (SECTION_H_NAME, PHOTO_H)],
        stamp=STAMP,
        evaluate=True,
        exports=[SAMPLE_1_EXPORT],
    )

    assert [row["photo"] for row in run.metric_rows] == ["Sample-1-B.jpg", "Sample-1-H.jpg"]
    row_b, row_h = run.metric_rows
    assert row_b == {
        "photo": "Sample-1-B.jpg",
        "sample": "Sample-1",
        "section": SECTION_B_NAME,
        "accuracy": "1.0",
        "field_f1": "1.0",
        "ganted": "1.0",
    }
    assert 0.0 <= float(row_h["accuracy"]) <= 1.0
    with (results / "ri" / STAMP / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == run.metric_rows


def test_debugging_images_skip_a_photo_without_corners(results: Path, monkeypatch) -> None:
    """One photo that cannot be aligned must not stop the other images."""
    warnings = _warnings(monkeypatch)
    blank = _blank_photo(results / "photos")

    offline_runner.write_debugging_images(
        [(SECTION_B_NAME, blank), (SECTION_B_NAME, PHOTO_B)], STAMP, compare=False
    )

    images = sorted(path.name for path in (results / "ri" / STAMP).rglob("*.png"))
    assert images == ["Sample-1-B-processed.png"]
    assert len(warnings) == 1
    assert str(blank) in warnings[0]
    assert "corner squares were not found" in warnings[0]


def test_a_run_needs_no_network_or_model_package(tmp_path: Path) -> None:
    """A whole run works with network and model-service packages unavailable."""
    script = f"""
import sys
from pathlib import Path

blocked = {{"langfuse", "openai", "httpx", "replicate", "pydantic", "opentelemetry"}}

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ImportError(name + " must not be imported")
        return None

sys.meta_path.insert(0, Block())
sys.path.insert(0, {str(PROJECT_ROOT)!r})
import offline_runner
offline_runner.RESULTS_DIR = Path({str(tmp_path)!r})
import run_ri_offline
sys.exit(run_ri_offline.main(["--input-image", {str(PHOTO_H)!r}]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert list(tmp_path.glob("ri/*/Sample-1/Sample-1-H.json"))
