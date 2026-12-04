"""Canonical section JSON payloads shared by the reader and the scorer.

Each payload is ``{section, fields: [{label, value}]}`` with the labels of a
``SectionSchema``, which is ``RI_SCHEMA`` from ``form/ri.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

_BLANK_VALUES = frozenset({"", "null", "none", "n/a"})


@dataclass(frozen=True)
class SectionSchema:
    """Section names and canonical field labels for one tally sheet."""

    form_id: str
    aliases: dict[str, str]
    labels: dict[str, tuple[str, ...]]

    def canonical_name(self, section: str) -> str:
        key = section.strip()
        letter = key.split(" - ", 1)[0].strip()
        resolved = self.aliases.get(key.casefold()) or self.aliases.get(letter.casefold())
        if resolved is None:
            raise ValueError(f"Unknown {self.form_id.upper()} section {section!r}")
        return resolved

    def labels_for(self, section: str) -> tuple[str, ...]:
        return self.labels[self.canonical_name(section)]


def empty_payload(section: str, schema: SectionSchema) -> dict[str, Any]:
    section_name = schema.canonical_name(section)
    return {
        "section": section_name,
        "fields": [
            {"label": label, "value": None} for label in schema.labels_for(section_name)
        ],
    }


def normalize_label_key(label: str) -> str:
    return label.strip().replace(">=", "≥").replace("<=", "≤").casefold()


def coerce_field_value(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    if isinstance(value, bool):
        text = str(value)
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = str(int(value)) if value.is_integer() else str(value)
    else:
        text = str(value).strip()
    if text.casefold() in _BLANK_VALUES:
        return None
    return text


def to_canonical_payload(
    section: str,
    payload: dict[str, Any],
    schema: SectionSchema,
) -> dict[str, Any]:
    """Return ``payload`` with every label of the section, in schema order.

    Labels are matched after ``normalize_label_key``; unknown labels and later
    duplicates are dropped, and missing labels get ``None``. Values become
    strings, or ``None`` when blank. Keys other than ``label`` and ``value``
    are dropped.
    """
    labels = schema.labels_for(section)
    by_key = {normalize_label_key(label): label for label in labels}
    seen: set[str] = set()
    values: dict[str, str | None] = {}

    for field in payload.get("fields", []):
        if not isinstance(field, dict):
            continue
        raw_label = field.get("label")
        if not isinstance(raw_label, str) or not raw_label.strip():
            continue
        canonical_label = by_key.get(normalize_label_key(raw_label))
        if canonical_label is None or canonical_label in seen:
            continue
        seen.add(canonical_label)
        values[canonical_label] = coerce_field_value(field.get("value"))

    return {
        "section": schema.canonical_name(section),
        "fields": [
            {"label": label, "value": values.get(label)}
            for label in labels
        ],
    }


def dumps_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)
