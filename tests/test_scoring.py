from __future__ import annotations

import json

from evaluations.scoring import (
    compare_field_f1,
    compare_ganted,
    ganted_similarity,
    levenshtein_distance,
    structured_field_f1,
)


def test_levenshtein_identical_strings() -> None:
    assert levenshtein_distance("banadir", "banadir") == 0


def test_levenshtein_one_edit() -> None:
    assert levenshtein_distance("banadir", "banadlr") == 1


def test_field_f1_exact_match_including_nulls() -> None:
    reference = {
        "fields": [
            {"label": "Date", "value": "21-03-2024"},
            {"label": "Reporting officer Name", "value": None},
        ]
    }
    predicted = {
        "fields": [
            {"label": "Date", "value": "21-03-2024"},
            {"label": "Reporting officer Name", "value": None},
        ]
    }

    f1, precision, recall, tp, fp, fn, comment = structured_field_f1(
        predicted_payload=predicted,
        reference_payload=reference,
    )

    assert (f1, precision, recall, tp, fp, fn) == (1.0, 1.0, 1.0, 2, 0, 0)
    assert "tp=2 fp=0 fn=0" in comment


def test_field_f1_missing_blank_label() -> None:
    f1, precision, recall, tp, fp, fn, _ = structured_field_f1(
        predicted_payload={
            "fields": [{"label": "Date", "value": "21-03-2024"}]
        },
        reference_payload={
            "fields": [
                {"label": "Date", "value": "21-03-2024"},
                {"label": "Reporting officer Name", "value": None},
            ]
        },
    )

    assert (tp, fp, fn) == (1, 0, 1)
    assert precision == 1.0
    assert recall == 0.5
    assert f1 == 2 / 3


def test_field_f1_extra_label() -> None:
    f1, precision, recall, tp, fp, fn, _ = structured_field_f1(
        predicted_payload={
            "fields": [
                {"label": "Date", "value": "21-03-2024"},
                {"label": "Extra", "value": "invented"},
            ]
        },
        reference_payload={"fields": [{"label": "Date", "value": "21-03-2024"}]},
    )

    assert (tp, fp, fn) == (1, 1, 0)
    assert precision == 0.5
    assert recall == 1.0
    assert f1 == 2 / 3


def test_field_f1_value_mismatch() -> None:
    f1, precision, recall, tp, fp, fn, _ = structured_field_f1(
        predicted_payload={
            "fields": [
                {"label": "Date", "value": "21-03-2024"},
                {"label": "District", "value": "Wrong"},
            ]
        },
        reference_payload={
            "fields": [
                {"label": "Date", "value": "21-03-2024"},
                {"label": "District", "value": "Banadir"},
            ]
        },
    )

    assert (tp, fp, fn) == (1, 1, 1)
    assert precision == 0.5
    assert recall == 0.5
    assert f1 == 0.5


def test_compare_field_f1_normalizes_case_space_and_blanks() -> None:
    comparison = compare_field_f1(
        model_output=json.dumps(
            {
                "fields": [
                    {"label": "BCG | Boys", "value": " 3 "},
                    {"label": "Other", "value": "YES"},
                    {"label": "MR 1 | Girls", "value": "n/a"},
                ]
            }
        ),
        ground_truth={
            "fields": [
                {"label": "BCG | Boys", "value": "3"},
                {"label": "Other", "value": "yes"},
                {"label": "MR 1 | Girls", "value": None},
            ]
        },
    )
    assert comparison["value"] == 1.0
    assert comparison["metric"] == "field_f1"
    assert comparison["true_positives"] == 3
    assert comparison["false_positives"] == 0
    assert comparison["false_negatives"] == 0


def test_compare_field_f1_invalid_json_is_zero() -> None:
    comparison = compare_field_f1(
        model_output="not-json",
        ground_truth={"fields": [{"label": "District", "value": "Banadir"}]},
    )
    assert comparison["value"] == 0.0
    assert comparison["metric"] == "field_f1"
    assert comparison["true_positives"] == 0
    assert comparison["false_positives"] == 0
    assert comparison["false_negatives"] == 0
    assert "not valid JSON" in str(comparison["comment"])


def test_field_f1_both_empty_is_one() -> None:
    f1, precision, recall, tp, fp, fn, comment = structured_field_f1(
        predicted_payload={"fields": []},
        reference_payload={"fields": []},
    )
    assert (f1, precision, recall, tp, fp, fn) == (1.0, 1.0, 1.0, 0, 0, 0)
    assert "both payloads empty" in comment


_GANTED_REFERENCE = {
    "section": "A - Meta data",
    "fields": [
        {"label": "Date", "value": "21-03-2024"},
        {"label": "District", "value": "Banadir"},
    ],
}


def test_ganted_identical_payloads_are_one() -> None:
    assert (
        ganted_similarity(
            predicted_payload=_GANTED_REFERENCE,
            reference_payload=_GANTED_REFERENCE,
        )
        == 1.0
    )


def test_ganted_both_empty_is_one() -> None:
    assert ganted_similarity(predicted_payload={}, reference_payload={}) == 1.0


def test_compare_ganted_invalid_json_is_zero() -> None:
    comparison = compare_ganted(
        model_output="not-json",
        ground_truth=_GANTED_REFERENCE,
    )
    assert comparison["value"] == 0.0
    assert comparison["metric"] == "ganted"
    assert "not valid JSON" in str(comparison["comment"])


def test_ganted_changed_leaf_is_between_identical_and_unrelated() -> None:
    changed = {
        "section": "A - Meta data",
        "fields": [
            {"label": "Date", "value": "21-03-2024"},
            {"label": "District", "value": "Banadlr"},
        ],
    }
    unrelated = {"unrelated": "payload"}
    changed_score = ganted_similarity(
        predicted_payload=changed,
        reference_payload=_GANTED_REFERENCE,
    )
    unrelated_score = ganted_similarity(
        predicted_payload=unrelated,
        reference_payload=_GANTED_REFERENCE,
    )
    assert changed_score < 1.0
    assert unrelated_score < changed_score


def test_ganted_extra_predicted_field_is_below_identical() -> None:
    extra = {
        "section": "A - Meta data",
        "fields": [
            {"label": "Date", "value": "21-03-2024"},
            {"label": "District", "value": "Banadir"},
            {"label": "Extra", "value": "invented"},
        ],
    }
    extra_score = ganted_similarity(
        predicted_payload=extra,
        reference_payload=_GANTED_REFERENCE,
    )
    assert extra_score < 1.0
