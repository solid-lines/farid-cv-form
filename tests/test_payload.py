from __future__ import annotations

from form.payload import dumps_payload, empty_payload, to_canonical_payload
from form.ri import (
    RI_SCHEMA,
    SECTION_B_LABELS,
    SECTION_B_NAME,
    SECTION_C_LABELS,
    SECTION_C_NAME,
    SECTION_D_NAME,
    SECTION_H_LABELS,
    SECTION_H_NAME,
)


def _field_map(payload: dict) -> dict[str, str | None]:
    return {field["label"]: field["value"] for field in payload["fields"]}


def test_label_case_is_normalized() -> None:
    payload = to_canonical_payload(
        SECTION_B_NAME,
        {"fields": [{"label": "children vaccinated | BOYS | 0-11m", "value": "2"}]},
        RI_SCHEMA,
    )
    assert _field_map(payload)["Children vaccinated | Boys | 0-11m"] == "2"


def test_missing_labels_are_filled_null() -> None:
    payload = to_canonical_payload(
        SECTION_B_NAME,
        {"fields": [{"label": "Children vaccinated | Girls | 0-11m", "value": "1"}]},
        RI_SCHEMA,
    )
    values = _field_map(payload)
    assert values["Children vaccinated | Girls | 0-11m"] == "1"
    assert values["Children vaccinated | Boys | 0-11m"] is None
    assert [field["label"] for field in payload["fields"]] == list(SECTION_B_LABELS)


def test_duplicate_labels_keep_first() -> None:
    payload = to_canonical_payload(
        SECTION_C_NAME,
        {
            "fields": [
                {"label": "BCG | Boys", "value": "4"},
                {"label": "BCG | Boys", "value": "9"},
            ]
        },
        RI_SCHEMA,
    )
    assert _field_map(payload)["BCG | Boys"] == "4"


def test_unknown_labels_and_extra_keys_are_dropped() -> None:
    payload = to_canonical_payload(
        SECTION_C_NAME,
        {
            "section": "ignored",
            "notes": ["do not keep"],
            "fields": [
                {"label": "BCG | Girls", "value": "2", "confidence": 0.9},
                {"label": "Not on the sheet", "value": "7"},
                "not a field",
            ],
        },
        RI_SCHEMA,
    )
    assert set(payload) == {"section", "fields"}
    assert payload["section"] == SECTION_C_NAME
    assert [field["label"] for field in payload["fields"]] == list(SECTION_C_LABELS)
    assert payload["fields"][1] == {"label": "BCG | Girls", "value": "2"}
    assert all(set(field) == {"label", "value"} for field in payload["fields"])


def test_values_become_strings_or_null() -> None:
    labels = SECTION_H_LABELS
    payload = to_canonical_payload(
        SECTION_H_NAME,
        {
            "fields": [
                {"label": labels[0], "value": 4},
                {"label": labels[1], "value": 12.0},
                {"label": labels[2], "value": " 7 "},
                {"label": labels[3], "value": "n/a"},
                {"label": labels[4], "value": ""},
                {"label": labels[5], "value": "null"},
                {"label": labels[6], "value": [1]},
            ]
        },
        RI_SCHEMA,
    )
    assert [field["value"] for field in payload["fields"][:7]] == [
        "4",
        "12",
        "7",
        None,
        None,
        None,
        None,
    ]


def test_section_names_resolve_by_letter_or_name() -> None:
    assert RI_SCHEMA.canonical_name("C") == SECTION_C_NAME
    assert RI_SCHEMA.canonical_name("d - vaccinations (6-11m)") == SECTION_D_NAME
    assert RI_SCHEMA.canonical_name("h") == SECTION_H_NAME
    payload = to_canonical_payload("h", {"fields": []}, RI_SCHEMA)
    assert payload == empty_payload(SECTION_H_NAME, RI_SCHEMA)


def test_empty_payload_lists_every_label_as_null() -> None:
    payload = empty_payload("B", RI_SCHEMA)
    assert payload["section"] == SECTION_B_NAME
    assert [field["label"] for field in payload["fields"]] == list(SECTION_B_LABELS)
    assert all(field["value"] is None for field in payload["fields"])


def test_dumps_payload_keeps_non_ascii() -> None:
    assert dumps_payload({"section": "≥", "fields": []}) == '{"section": "≥", "fields": []}'
