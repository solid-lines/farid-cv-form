"""Turn canonical section payloads into a DHIS2 ``dataValueSet``.

The canonical files keep one section each, keyed by printed labels. DHIS2
keys values by data set, org unit and period, so one form becomes one
``dataValueSet``: the body ``POST /api/dataValueSets`` accepts.

A DHIS2 metadata export of the data set under ``dhis2/`` supplies everything
that is not on the sheet: the data set id, its period type, the UIDs of the
org units it is assigned to, the data elements it contains, the operands DHIS2
requires before a form can be marked complete, and the option combos its
attribute category combo allows. A label map (``cells`` of data element,
category option combo, section and label) ties each sheet cell to its
operand. The caller gives the day, the org unit UID and the
attributeOptionCombo.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping

_DAY = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})")


class PayloadError(ValueError):
    """A form cannot be turned into a DHIS2 payload."""


@dataclass(frozen=True)
class DataSetMetadata:
    """What a DHIS2 metadata export says about where a data set's values may go."""

    id: str
    name: str
    period_type: str
    data_elements: frozenset[str]
    # UIDs of the org units the data set is assigned to.
    org_units: frozenset[str]
    compulsory: tuple[tuple[str, str], ...]
    # {UID: name} of the option combos of the data set's attribute category combo.
    attribute_option_combos: Mapping[str, str]


def load_data_set(path: Path, data_set_id: str) -> DataSetMetadata:
    """Read data set ``data_set_id`` from a DHIS2 metadata export.

    The export holds the data set, with its org units, data elements and
    compulsory operands, and the category option combos, among them the
    combos of the data set's attribute category combo.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    entry = next(
        (item for item in document.get("dataSets", []) if item["id"] == data_set_id),
        None,
    )
    if entry is None:
        raise PayloadError(f"{path.name} has no data set {data_set_id}")
    category_combo = entry["categoryCombo"]["id"]
    combos = {
        item["id"]: item["name"]
        for item in document.get("categoryOptionCombos", [])
        if item["categoryCombo"]["id"] == category_combo
    }
    if not combos:
        raise PayloadError(
            f"{path.name} lists no option combos for category combo {category_combo}"
        )
    return DataSetMetadata(
        id=entry["id"],
        name=entry.get("name", entry["id"]),
        period_type=entry["periodType"],
        data_elements=frozenset(
            item["dataElement"]["id"] for item in entry.get("dataSetElements", [])
        ),
        org_units=frozenset(unit["id"] for unit in entry.get("organisationUnits", [])),
        compulsory=tuple(
            (operand["dataElement"]["id"], operand["categoryOptionCombo"]["id"])
            for operand in entry.get("compulsoryDataElementOperands", [])
        ),
        attribute_option_combos=dict(
            sorted(combos.items(), key=lambda item: item[1].lower())
        ),
    )


@dataclass(frozen=True)
class Operand:
    data_element: str
    category_option_combo: str


def load_cell_map(path: Path, data_set: DataSetMetadata) -> dict[tuple[str, str], Operand]:
    """Return ``{(section letter, label): operand}`` from a label map file.

    Every data element must belong to the data set, and no operand may be
    claimed by two labels.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    cells: dict[tuple[str, str], Operand] = {}
    seen: dict[Operand, tuple[str, str]] = {}
    for cell in document["cells"]:
        key = (cell["section"], cell["label"])
        operand = Operand(cell["data_element"], cell["category_option_combo"])
        if operand.data_element not in data_set.data_elements:
            raise PayloadError(
                f"{operand.data_element} ({key[0]} {key[1]!r}) is not in data set "
                f"{data_set.id}"
            )
        if key in cells:
            raise PayloadError(f"Label {key[1]!r} in section {key[0]} is mapped twice")
        if operand in seen:
            raise PayloadError(
                f"{operand.data_element}|{operand.category_option_combo} is mapped to "
                f"both {seen[operand]} and {key}"
            )
        cells[key] = operand
        seen[operand] = key
    return cells


def parse_day(text: str) -> date:
    """A day written ``YYYYMMDD`` (a DHIS2 Daily period) or ``YYYY-MM-DD``."""
    match = _DAY.fullmatch(text.strip())
    if match is None:
        raise PayloadError(f"{text!r} is not a day: use YYYYMMDD or YYYY-MM-DD")
    try:
        return date(*(int(part) for part in match.groups()))
    except ValueError as exc:
        raise PayloadError(f"{text!r} is not a day: {exc}") from exc


def period_for_date(day: date, period_type: str) -> str:
    """Return the DHIS2 period of ``period_type`` that holds ``day``."""
    if period_type != "Daily":
        raise PayloadError(f"Period type {period_type} is not supported yet")
    return day.strftime("%Y%m%d")


def resolve_org_unit(value: str, data_set: DataSetMetadata) -> str:
    """``value`` if it is the UID of an org unit ``data_set`` is assigned to."""
    text = value.strip()
    if text in data_set.org_units:
        return text
    raise PayloadError(
        f"{text!r} is not the UID of an org unit of data set {data_set.name} "
        "(MFL codes are not accepted)"
    )


def resolve_attribute_option_combo(value: str, data_set: DataSetMetadata) -> str:
    """The attributeOptionCombo UID for a UID or a name (any case) of ``data_set``."""
    text = value.strip()
    combos = data_set.attribute_option_combos
    if text in combos:
        return text
    by_name = {name.lower(): uid for uid, name in combos.items()}
    if text.lower() in by_name:
        return by_name[text.lower()]
    choices = ", ".join(f"{name} ({uid})" for uid, name in combos.items())
    raise PayloadError(
        f"attributeOptionCombo {text!r} is not one of data set {data_set.name}'s: "
        f"{choices}"
    )


def _count(value: Any) -> str | None:
    """A tally count as DHIS2 wants it, or ``None`` when the cell is unread."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not text.isdigit():
        raise ValueError(text)
    return str(int(text))


@dataclass
class DataValueSet:
    payload: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def _section_letter(payload: Mapping[str, Any]) -> str:
    return str(payload.get("section", "")).split(" - ", 1)[0].strip().upper()


def build_data_value_set(
    sections: Iterable[Mapping[str, Any]],
    *,
    cells: Mapping[tuple[str, str], Operand],
    data_set: DataSetMetadata,
    day: date,
    org_unit: str,
    attribute_option_combo: str | None = None,
) -> DataValueSet:
    """Build one ``dataValueSet`` from a form's canonical section payloads.

    The period is the one that holds ``day``. ``org_unit`` is the UID of one
    of the data set's org units. ``attribute_option_combo`` is a UID or
    name of one of the data set's attribute option combos, written as the UID in
    the header, so it applies to every value; without it DHIS2 uses the default
    combo. Section A holds no data values and is
    skipped. A cell that was not read is left out: an empty value on import can
    delete a value DHIS2 already holds. A cell read as 0 is left out too, so
    the payload carries no zeros. A value that is not a whole number is left
    out with a warning. Values carry no ``comment`` or ``followup``. Values
    follow the label map's order.
    """
    period = period_for_date(day, data_set.period_type)
    org_unit = resolve_org_unit(org_unit, data_set)
    if attribute_option_combo is not None:
        attribute_option_combo = resolve_attribute_option_combo(
            attribute_option_combo, data_set
        )

    warnings: list[str] = []
    read: dict[Operand, str] = {}
    for section in sections:
        letter = _section_letter(section)
        if letter == "A":
            continue
        for item in section.get("fields", []):
            label = str(item.get("label", ""))
            operand = cells.get((letter, label))
            if operand is None:
                warnings.append(f"Section {letter} {label!r} has no DHIS2 operand")
                continue
            try:
                value = _count(item.get("value"))
            except ValueError as exc:
                warnings.append(
                    f"Section {letter} {label!r}: {exc} is not a count, left out"
                )
                continue
            if value is not None and value != "0":
                read[operand] = value

    data_values = [
        {
            "dataElement": operand.data_element,
            "categoryOptionCombo": operand.category_option_combo,
            "value": read[operand],
        }
        for operand in cells.values()
        if operand in read
    ]
    missing = [
        f"{element}|{combo}"
        for element, combo in data_set.compulsory
        if Operand(element, combo) not in read
    ]
    if missing:
        warnings.append(
            f"{len(missing)} compulsory value(s) not sent (unread or 0); DHIS2 "
            f"will not let the form be marked complete: {', '.join(missing)}"
        )
    payload: dict[str, Any] = {
        "dataSet": data_set.id,
        "period": period,
        "orgUnit": org_unit,
    }
    if attribute_option_combo is not None:
        payload["attributeOptionCombo"] = attribute_option_combo
    payload["dataValues"] = data_values
    return DataValueSet(payload=payload, warnings=warnings)
