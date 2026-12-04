"""Rebuild ``dhis2/ri_label_map.json`` from the ten sample exports.

Each export lists its values in sheet order, so the n-th value of a data
element is the n-th label of that element on the sheet (``expected_runs`` in
``evaluations/ground_truth.py``). Every sample must map each label to the
same category option combo. ``dhis2/ri_payloads.py`` reads the result; it
never needs the exports.

Usage:
  pipenv run python -m evaluations.label_map
"""

from __future__ import annotations

import json
from pathlib import Path

from dhis2.data_value_set import PayloadError
from dhis2.ri_payloads import DATA_SET_ID, MAP_PATH
from evaluations.ground_truth import expected_runs, export_runs, inventory_label
from evaluations.samples import REAL_RI_DIR, iter_sample_dirs
from form.ri import RI_SCHEMA, SECTION_NAMES, UNSCORED


def _sample_cells(data_values: list[dict]) -> dict[tuple[str, str], tuple[str, str]]:
    """``{(data element, combo): (section letter, label)}`` for one export."""
    runs = export_runs(data_values)
    expected = expected_runs()
    if [element for element, _values in runs] != [element for element, *_ in expected]:
        raise PayloadError("Export does not list data elements in sheet order")
    cells: dict[tuple[str, str], tuple[str, str]] = {}
    for (element, values), (_element, letter, labels) in zip(runs, expected):
        if len(values) != len(labels):
            raise PayloadError(
                f"{element}: expected {len(labels)} values, found {len(values)}"
            )
        for value, label in zip(values, labels):
            combo = value["categoryOptionCombo"]
            if letter == "H":
                label = inventory_label(element, combo)
            cells[(element, combo)] = (letter, label)
    return cells


def label_map_document(sample_dirs: list[Path] | None = None) -> dict:
    """Build the label map from the sample exports, checking they agree."""
    dirs = sample_dirs if sample_dirs is not None else iter_sample_dirs(REAL_RI_DIR)
    agreed: dict[tuple[str, str], tuple[str, str]] | None = None
    for sample_dir in dirs:
        path = next(sample_dir.glob("*dataValues.json"), None)
        if path is None:
            continue
        values = json.loads(path.read_text(encoding="utf-8"))["dataValues"]
        cells = _sample_cells(values)
        if agreed is None:
            agreed = cells
        elif cells != agreed:
            raise PayloadError(f"{sample_dir.name} maps labels to different combos")
    if agreed is None:
        raise PayloadError("No RI dataValues export found")

    order = {
        (letter, label): index
        for index, (letter, label) in enumerate(
            (letter, label)
            for letter, name in SECTION_NAMES.items()
            for label in RI_SCHEMA.labels_for(name)
        )
    }
    rows = sorted(agreed.items(), key=lambda item: order[item[1]])
    return {
        "data_set": DATA_SET_ID,
        "unscored_data_elements": [UNSCORED],
        "cells": [
            {
                "data_element": element,
                "category_option_combo": combo,
                "section": letter,
                "label": label,
            }
            for (element, combo), (letter, label) in rows
        ],
    }


def write_label_map(path: Path = MAP_PATH) -> Path:
    document = label_map_document()
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def main() -> None:
    print(write_label_map())


if __name__ == "__main__":
    main()
