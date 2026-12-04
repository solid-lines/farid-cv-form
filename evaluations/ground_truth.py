"""Turn an RI DHIS2 ``dataValues`` export into per-section ground truth.

The export lists tally cells in sheet order: section B, then each age band
(C 0–5m, D 6–11m, E 12–23m, F 24–59m) with antigens in printed order, then
section G row by row, then section H issued/returned. Category-option order
inside a run is stable across the ten real samples. ``yevBm3aRq19`` is ``1``
on every sample and is not a field on the sheet, so it is not scored.

Section A keeps only the date (from ``period``) and the MFL code (the
export's ``orgUnit``). Section A is not processed, so the facility name is not
looked up. Handwritten village, district, region, session type, and officer
lines are not in the export.

Each photo's expected JSON is written to ``ground_truth/<photo
stem>.expected.json`` beside it; ``load_ground_truth`` and ``expected_output``
read it back for scoring. ``export_runs``, ``expected_runs`` and
``inventory_label`` also serve ``evaluations/label_map.py``.

Usage, to rebuild the expected JSON of the ten samples:
  pipenv run python -m evaluations.ground_truth
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from evaluations.samples import (
    REAL_RI_DIR,
    expected_json_path,
    iter_sample_dirs,
    section_images,
)
from form.ri import (
    CHILDREN,
    CHILDREN_AGES,
    INVENTORY,
    ISSUED_COC,
    MOV,
    MOV_LABELS,
    RETURNED_COC,
    RI_SCHEMA,
    SECTION_NAMES,
    SEXES,
    UNSCORED,
    VACCINE_BANDS,
)


class GroundTruthError(ValueError):
    """A data value cannot be turned into a canonical field."""


def period_to_date(period: str) -> str:
    """Return ``DD-MM-YYYY`` for a DHIS2 daily period ``YYYYMMDD``."""
    if len(period) != 8 or not period.isdigit():
        raise GroundTruthError(f"Period {period!r} is not YYYYMMDD")
    return f"{period[6:8]}-{period[4:6]}-{period[0:4]}"


def export_runs(data_values: list[dict]) -> list[tuple[str, list[dict]]]:
    """Consecutive values of one data element, in export order, without ``UNSCORED``."""
    runs: list[tuple[str, list[dict]]] = []
    for value in data_values:
        element = value["dataElement"]
        if element == UNSCORED:
            continue
        if not runs or runs[-1][0] != element:
            runs.append((element, []))
        runs[-1][1].append(value)
    return runs


def _pair_labels(rows: tuple[str, ...]) -> list[str]:
    return [f"{row} | {sex}" for row in rows for sex in SEXES]


def expected_runs() -> list[tuple[str, str, list[str]]]:
    """``(data element, section letter, labels in export order)``."""
    expected: list[tuple[str, str, list[str]]] = [
        (
            CHILDREN,
            "B",
            [
                f"Children vaccinated | {sex} | {age}"
                for age in CHILDREN_AGES
                for sex in SEXES
            ],
        )
    ]
    for letter, antigens in VACCINE_BANDS:
        for element, rows in antigens:
            expected.append((element, letter, _pair_labels(rows)))
    expected.append((MOV, "G", list(MOV_LABELS)))
    for element, vaccine in INVENTORY:
        expected.append(
            (
                element,
                "H",
                [f"{vaccine} | Issued", f"{vaccine} | Returned"],
            )
        )
    return expected


def inventory_label(element: str, combo: str) -> str:
    """``<vaccine> | Issued`` or ``<vaccine> | Returned`` for a section H cell."""
    vaccine = dict(INVENTORY).get(element)
    if vaccine is None:
        raise GroundTruthError(f"Unknown inventory data element {element}")
    if combo == ISSUED_COC:
        column = "Issued"
    elif combo == RETURNED_COC:
        column = "Returned"
    else:
        raise GroundTruthError(
            f"Inventory cell {element}|{combo} is not Issued or Returned"
        )
    return f"{vaccine} | {column}"


def section_payloads(data_values: list[dict]) -> dict[str, dict]:
    """Return ``{letter: {section, fields}}`` for one RI sample."""
    if not data_values:
        raise GroundTruthError("dataValues is empty")

    runs = export_runs(data_values)
    expected = expected_runs()
    if len(runs) != len(expected):
        raise GroundTruthError(
            f"Expected {len(expected)} value groups after skipping {UNSCORED}, "
            f"found {len(runs)}"
        )

    fields_by_section: dict[str, dict[str, str]] = defaultdict(dict)
    for (element, values), (expected_element, letter, labels) in zip(runs, expected):
        if element != expected_element or len(values) != len(labels):
            raise GroundTruthError(
                f"Expected {expected_element} × {len(labels)} in section {letter}, "
                f"found {element} × {len(values)}"
            )
        if letter == "H":
            assigned = {
                inventory_label(element, value["categoryOptionCombo"]): str(value["value"])
                for value in values
            }
            if set(assigned) != set(labels):
                raise GroundTruthError(
                    f"Section H {element} did not contain Issued and Returned"
                )
            fields_by_section[letter].update(assigned)
            continue
        for value, label in zip(values, labels):
            fields_by_section[letter][label] = str(value["value"])

    fields_by_section["A"] = {
        "Date": period_to_date(str(data_values[0]["period"])),
        "MFL code": str(data_values[0]["orgUnit"]),
    }

    payloads: dict[str, dict] = {}
    for letter, section_name in SECTION_NAMES.items():
        present = fields_by_section.get(letter, {})
        payloads[letter] = {
            "section": section_name,
            "fields": [
                {"label": label, "value": present[label]}
                for label in RI_SCHEMA.labels_for(section_name)
                if label in present
            ],
        }
    return payloads


def write_sample_ground_truth(
    sample_dir: Path,
    data_path: Path | None = None,
) -> dict[str, dict]:
    """Write ``ground_truth/<photo>.expected.json`` for every photo of one sample.

    ``data_path`` is the sample's DHIS2 ``dataValues`` export. ``None`` uses the
    ``*dataValues.json`` file inside ``sample_dir``.
    """
    if data_path is None:
        data_path = next(sample_dir.glob("*dataValues.json"), None)
        if data_path is None:
            raise GroundTruthError(f"No dataValues file in {sample_dir}")
    try:
        document = json.loads(data_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GroundTruthError(f"Cannot read ground truth {data_path}: {exc}") from exc
    if not isinstance(document, dict) or "dataValues" not in document:
        raise GroundTruthError(f"{data_path} has no dataValues list")
    payloads = section_payloads(document["dataValues"])
    try:
        images = section_images(sample_dir)
    except ValueError as exc:
        raise GroundTruthError(str(exc)) from exc
    for letter, image_path in zip(SECTION_NAMES, images):
        path = expected_json_path(image_path)
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(payloads[letter], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return payloads


def coverage_line(payloads: dict[str, dict]) -> str:
    parts = []
    for letter in SECTION_NAMES:
        present = len(payloads[letter]["fields"])
        total = len(RI_SCHEMA.labels_for(SECTION_NAMES[letter]))
        parts.append(f"{letter} {present}/{total}")
    return ", ".join(parts)


def build_real_ground_truth(
    root: Path | None = None,
    *,
    exports: Sequence[Path] | None = None,
) -> list[str]:
    """Write expected JSON and return one coverage line per sample.

    ``exports`` lists DHIS2 ``dataValues`` files, one per sample. Each file
    belongs to the sample folder it sits in, next to that sample's photos.
    ``None`` uses every ``Sample N`` folder under ``root``.
    """
    if exports is None:
        pairs = [
            (sample_dir, None) for sample_dir in iter_sample_dirs(root or REAL_RI_DIR)
        ]
    else:
        pairs = [(Path(path).parent, Path(path)) for path in exports]
    lines = []
    for sample_dir, data_path in pairs:
        payloads = write_sample_ground_truth(sample_dir, data_path)
        lines.append(f"{sample_dir.name}: {coverage_line(payloads)}")
    return lines


def load_ground_truth(image_path: Path) -> dict | None:
    """The photo's expected JSON, or ``None`` when it has none."""
    path = expected_json_path(image_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fields_without_confidence(fields) -> list[dict]:
    """Keep only ``label`` and ``value``; ignore ``confidence`` and other keys."""
    cleaned: list[dict] = []
    for field in fields or []:
        if not isinstance(field, dict):
            continue
        label = field.get("label")
        if not isinstance(label, str) or not label.strip():
            continue
        cleaned.append({"label": label, "value": field.get("value")})
    return cleaned


def expected_output(ground_truth: dict):
    """Return the scoring payload: ``{section, fields: [{label, value}]}``.

    ``confidence`` and any other key of a field is ignored.
    """
    return {
        "section": ground_truth.get("section"),
        "fields": _fields_without_confidence(ground_truth.get("fields")),
    }


def main() -> None:
    for line in build_real_ground_truth():
        print(line)


if __name__ == "__main__":
    main()
