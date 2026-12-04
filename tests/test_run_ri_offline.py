"""run_ri_offline.py: options, photos and their sections, and whole runs.

The ``results`` fixture (tests/conftest.py) sends every output to tmp_path.
"""

from __future__ import annotations

import csv
import os
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

import offline_runner
import run_ri_offline
from dhis2.ri_payloads import PayloadHeader
from evaluations.samples import REAL_RI_DIR
from form.ri import SECTION_B_NAME, SECTION_H_NAME

PHOTO_B = REAL_RI_DIR / "Sample 1" / "Sample-1-B.jpg"
PHOTO_H = REAL_RI_DIR / "Sample 1" / "Sample-1-H.jpg"
SAMPLE_1_EXPORT = REAL_RI_DIR / "Sample 1" / "RI21-01_dataValues.json"
SAMPLE_2_EXPORT = REAL_RI_DIR / "Sample 2" / "RI21-02_dataValues.json"


def _error(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as raised:
        run_ri_offline.parse_args(list(argv))
    assert raised.value.code == 2
    return capsys.readouterr().err


def test_the_section_comes_from_the_file_name() -> None:
    options = run_ri_offline.parse_args(["--input-image", str(PHOTO_B), str(PHOTO_H)])

    assert options.photos == ((SECTION_B_NAME, PHOTO_B), (SECTION_H_NAME, PHOTO_H))
    assert options.evaluation is False
    assert options.ground_truth == ()
    assert options.generate_debugging_image is False


def test_section_type_names_a_photo_without_a_letter(tmp_path: Path) -> None:
    photo = tmp_path / "scan.jpg"
    photo.write_bytes(PHOTO_H.read_bytes())

    options = run_ri_offline.parse_args(
        ["--input-image", str(photo), "--section-type", "h"]
    )

    assert options.photos == ((SECTION_H_NAME, photo),)


def test_a_photo_without_a_letter_needs_section_type(capsys, tmp_path: Path) -> None:
    photo = tmp_path / "scan.jpg"
    photo.write_bytes(b"not read")

    assert "pass --section-type" in _error(capsys, "--input-image", str(photo))


def test_section_type_must_match_the_name(capsys) -> None:
    err = _error(capsys, "--input-image", str(PHOTO_B), "--section-type", "C")

    assert "named as section B, but --section-type is C" in err


def test_section_a_is_refused(capsys) -> None:
    err = _error(capsys, "--input-image", str(PHOTO_B), "--section-type", "A")

    assert "section A is not processed" in err


def test_a_photo_given_twice_is_read_once() -> None:
    # The same file three times: twice as written, once by a relative path.
    relative = os.path.relpath(PHOTO_B)

    options = run_ri_offline.parse_args(
        ["--input-image", str(PHOTO_B), str(PHOTO_B), relative]
    )

    assert options.photos == ((SECTION_B_NAME, PHOTO_B),)


def test_two_photos_with_one_name_are_refused(capsys, tmp_path: Path) -> None:
    copy = tmp_path / PHOTO_B.name
    copy.write_bytes(PHOTO_B.read_bytes())

    err = _error(capsys, "--input-image", str(PHOTO_B), str(copy))

    assert "have the same name" in err


def test_a_missing_photo_is_refused(capsys, tmp_path: Path) -> None:
    missing = tmp_path / "Sample-1-B.jpg"

    assert "--input-image not found" in _error(capsys, "--input-image", str(missing))


@pytest.mark.parametrize(
    "extra",
    [
        # Abbreviations of real options are refused, not expanded.
        ["--section", "B"],
        ["--input", "photo.jpg"],
        ["--generate-debugging"],
        ["--eval", "true"],
        ["--ground", "export.json"],
        ["--dhis-org", "qaifNR1cHub"],
        # Options that don't exist.
        ["--output", "elsewhere"],
        ["--threshold", "0.4"],
        ["--sample", "1"],
    ],
)
def test_unknown_options_are_refused(capsys, extra: list[str]) -> None:
    _error(capsys, "--input-image", str(PHOTO_B), *extra)


def test_the_payload_header_takes_the_dhis_options() -> None:
    options = run_ri_offline.parse_args(
        [
            "--input-image", str(PHOTO_B),
            "--dhis-period", "2026-10-01",
            "--dhis-org-unit", "qaifNR1cHub",
            "--dhis-dataset-aoc", "Fixed/Facility",
        ]
    )

    assert options.payload_header == PayloadHeader(
        date(2026, 10, 1), "qaifNR1cHub", "Fixed/Facility"
    )


def test_evaluation_takes_the_ground_truth_exports() -> None:
    options = run_ri_offline.parse_args(
        [
            "--input-image", str(PHOTO_B),
            "--evaluation", "TRUE",
            "--ground-truth", str(SAMPLE_1_EXPORT), str(SAMPLE_2_EXPORT),
        ]
    )

    assert options.evaluation is True
    assert options.ground_truth == (SAMPLE_1_EXPORT, SAMPLE_2_EXPORT)


@pytest.mark.parametrize("text", ["false", "False", "no", "0"])
def test_evaluation_reads_false_spellings(text: str) -> None:
    options = run_ri_offline.parse_args(["--input-image", str(PHOTO_B), "--evaluation", text])

    assert options.evaluation is False


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--evaluation", "true"], "--evaluation true needs --ground-truth"),
        (["--evaluation", "maybe"], "expected true or false"),
        (["--ground-truth", str(SAMPLE_1_EXPORT)], "--ground-truth only applies with --evaluation true"),
        (["--evaluation", "true", "--ground-truth", "nothing.json"], "--ground-truth file not found"),
    ],
)
def test_evaluation_options_are_checked(capsys, extra: list[str], message: str) -> None:
    assert message in _error(capsys, "--input-image", str(PHOTO_B), *extra)


def test_two_exports_for_one_sample_are_refused(capsys, tmp_path: Path) -> None:
    sample = tmp_path / "Sample 1"
    sample.mkdir()
    first = sample / "a_dataValues.json"
    second = sample / "b_dataValues.json"
    first.write_text("{}", encoding="utf-8")
    second.write_text("{}", encoding="utf-8")

    err = _error(
        capsys,
        "--input-image", str(PHOTO_B),
        "--evaluation", "true",
        "--ground-truth", str(first), str(second),
    )

    assert "two files for Sample 1" in err


def test_scores_need_the_export_of_the_photo_sample(capsys) -> None:
    other_sample = REAL_RI_DIR / "Sample 2" / "Sample-2-B.jpg"

    err = _error(
        capsys,
        "--input-image", str(other_sample),
        "--evaluation", "true",
        "--ground-truth", str(SAMPLE_1_EXPORT),
    )

    assert "not in them" in err


def test_main_reads_one_photo(results: Path) -> None:
    assert run_ri_offline.main(["--input-image", str(PHOTO_B)]) == 0

    [sample] = (results / "ri").glob("*/Sample-1")
    assert sorted(path.name for path in sample.iterdir()) == [
        "Sample-1-B.json",
        "Sample-1.dataValueSet.json",
    ]


def test_main_scores_on_this_machine(results: Path) -> None:
    code = run_ri_offline.main(
        [
            "--input-image", str(PHOTO_B), str(PHOTO_H),
            "--evaluation", "true",
            "--ground-truth", str(SAMPLE_1_EXPORT),
        ]
    )

    assert code == 0
    [metrics] = (results / "ri").glob("*/metrics.csv")
    with metrics.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["photo"] for row in rows] == ["Sample-1-B.jpg", "Sample-1-H.jpg"]
    assert list(rows[0]) == ["photo", "sample", "section", "accuracy", "field_f1", "ganted"]


def test_main_fails_when_a_photo_cannot_be_read(results: Path, tmp_path: Path) -> None:
    blank = tmp_path / "photos" / "Sample-99-B.jpg"
    blank.parent.mkdir()
    assert cv2.imwrite(str(blank), np.full((400, 600, 3), 200, np.uint8))

    assert run_ri_offline.main(["--input-image", str(blank)]) == 1
    assert not list((results / "ri").glob("*/Sample-99"))


def test_debugging_images_do_not_compare_without_scores(
    results: Path, monkeypatch
) -> None:
    calls: list[tuple[list, bool]] = []

    def record(photos, _stamp, *, compare):
        calls.append((list(photos), compare))

    monkeypatch.setattr(offline_runner, "write_debugging_images", record)

    run_ri_offline.main(["--input-image", str(PHOTO_H), "--generate-debugging-image"])

    assert calls == [([(SECTION_H_NAME, PHOTO_H)], False)]


def test_no_debugging_image_unless_asked(results: Path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("no debugging image was asked for")

    monkeypatch.setattr(offline_runner, "write_debugging_images", refuse)

    assert run_ri_offline.main(["--input-image", str(PHOTO_B)]) == 0
