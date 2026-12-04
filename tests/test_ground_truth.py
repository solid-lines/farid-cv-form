"""RI ground truth from the DHIS2 exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluations.ground_truth import (
    GroundTruthError,
    build_real_ground_truth,
    section_payloads,
)
from evaluations.samples import (
    REAL_RI_DIR,
    expected_json_path,
    iter_sample_dirs,
    section_images,
)
from form.payload import to_canonical_payload
from form.ri import RI_SCHEMA, SECTION_B_NAME


def _sample_values(number: int) -> list[dict]:
    folder = REAL_RI_DIR / f"Sample {number}"
    path = next(folder.glob("*dataValues.json"))
    return json.loads(path.read_text(encoding="utf-8"))["dataValues"]


def _by_label(payload: dict) -> dict[str, str]:
    return {field["label"]: field["value"] for field in payload["fields"]}


def test_sample_1_matches_the_sheet_counts() -> None:
    payloads = section_payloads(_sample_values(1))
    section_a = _by_label(payloads["A"])
    assert section_a == {"Date": "01-10-2026", "MFL code": "57325"}
    children = _by_label(payloads["B"])
    assert children == {
        "Children vaccinated | Boys | 0-11m": "3",
        "Children vaccinated | Girls | 0-11m": "1",
        "Children vaccinated | Boys | 12-23m": "5",
        "Children vaccinated | Girls | 12-23m": "10",
        "Children vaccinated | Boys | 24-59m": "3",
        "Children vaccinated | Girls | 24-59m": "10",
    }
    doses = _by_label(payloads["C"])
    assert doses["BCG | Boys"] == "3"
    assert doses["BCG | Girls"] == "10"
    assert doses["OPV 0 | Boys"] == "3"
    assert doses["OPV 0 | Girls"] == "9"
    reasons = _by_label(payloads["G"])
    assert reasons == {
        "Long waiting times": "7",
        "Unwell child": "3",
        "Vaccine stockouts": "9",
        "Fear of injection": "1",
        "Need to open multi dose vial": "9",
        "Fear of adverse effect": "4",
        "Other": "8",
        "Caregiver refusal": "8",
    }
    assert "Other reason" not in reasons
    inventory = _by_label(payloads["H"])
    assert inventory["BCG | Issued"] == "2"
    assert inventory["BCG | Returned"] == "2"
    assert inventory["Td | Issued"] == "4"
    assert inventory["Td | Returned"] == "1"


def test_sample_2_inventory_matches_the_photo() -> None:
    payloads = section_payloads(_sample_values(2))
    assert _by_label(payloads["A"])["Date"] == "06-09-2026"
    assert _by_label(payloads["A"])["MFL code"] == "32535"
    inventory = _by_label(payloads["H"])
    assert inventory["BCG | Issued"] == "2"
    assert inventory["BCG | Returned"] == "1"
    assert inventory["Penta | Issued"] == "9"
    assert inventory["Penta | Returned"] == "4"
    assert inventory["IPV | Issued"] == "7"
    assert inventory["MR | Issued"] == "1"
    assert inventory["MR | Returned"] == "1"
    assert inventory["Td | Issued"] == "1"
    assert inventory["Td | Returned"] == "1"


def test_every_real_sample_scores_the_exported_cells() -> None:
    expected_counts = {"A": 2, "B": 6, "C": 30, "D": 30, "E": 30, "F": 26, "G": 8, "H": 16}
    for number in range(1, 11):
        payloads = section_payloads(_sample_values(number))
        counts = {letter: len(payloads[letter]["fields"]) for letter in expected_counts}
        assert counts == expected_counts


def test_ri_schema_canonicalizes_section_b() -> None:
    payload = to_canonical_payload(
        "B",
        {
            "fields": [
                {"label": "Children vaccinated | Boys | 0-11m", "value": 3},
            ]
        },
        RI_SCHEMA,
    )
    assert payload["section"] == SECTION_B_NAME
    assert payload["fields"][0] == {
        "label": "Children vaccinated | Boys | 0-11m",
        "value": "3",
    }
    assert len(payload["fields"]) == 6


def test_photos_follow_section_order_and_ground_truth_files() -> None:
    images = section_images(REAL_RI_DIR / "Sample 1")
    assert [path.name for path in images] == [
        "Sample-1-A.jpg",
        "Sample-1-B.jpg",
        "Sample-1-C.jpg",
        "Sample-1-D.jpg",
        "Sample-1-E.jpg",
        "Sample-1-F.jpg",
        "Sample-1-G.jpg",
        "Sample-1-H.jpg",
    ]
    assert [path.name for path in section_images(REAL_RI_DIR / "Sample 2")][-1] == "Sample-2-H.jpg"
    lines = build_real_ground_truth()
    assert len(lines) == 10
    photos = [
        photo
        for sample_dir in iter_sample_dirs()
        for photo in section_images(sample_dir)[1:]
        if expected_json_path(photo).exists()
    ]
    assert len(photos) == 70
    assert photos[0].name == "Sample-1-B.jpg"
    assert photos[6].name == "Sample-1-H.jpg"
    written = json.loads(
        (REAL_RI_DIR / "Sample 1" / "ground_truth" / "Sample-1-B.expected.json").read_text(
            encoding="utf-8"
        )
    )
    assert written["section"] == SECTION_B_NAME


SAMPLE_1_EXPORT = REAL_RI_DIR / "Sample 1" / "RI21-01_dataValues.json"
SAMPLE_2_EXPORT = REAL_RI_DIR / "Sample 2" / "RI21-02_dataValues.json"


def test_ground_truth_export_without_data_values_is_refused(tmp_path: Path) -> None:
    sample = tmp_path / "Sample 1"
    sample.mkdir()
    export = sample / "RI21-01_dataValues.json"
    export.write_text('{"period": "20261001"}', encoding="utf-8")
    with pytest.raises(GroundTruthError, match="has no dataValues list"):
        build_real_ground_truth(exports=[export])
