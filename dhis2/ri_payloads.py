"""RI section payloads as one DHIS2 ``dataValueSet`` per sample.

The label map ``dhis2/ri_label_map.json`` ties each B–H label to its data
element and category option combo in the RI v2 data set. It is built from the
ten sample exports by ``python -m evaluations.label_map``.

Everything else about the data set comes from ``dhis2/metadata-RI.json``, a
DHIS2 metadata export: its period type, data elements, compulsory operands,
the UIDs of its org units, and its attribute option combos. The data set's
attribute category combo is Session type, so those are Fixed/Facility,
Outreach/Mobile and so on.

Section A is not read from the photo yet, so every payload a command writes
gets the same header: ``--dhis-period`` (default today), ``--dhis-org-unit``,
an org unit UID (default u92mAysddAV, 16811-KISMAYO HOSPITAL), and
``--dhis-dataset-aoc``, the attributeOptionCombo (default Not filled, the
Session type for a form with none ticked).

Usage, for the section files of an earlier run:
  pipenv run python -m dhis2.ri_payloads results/ri/<stamp>
  pipenv run python -m dhis2.ri_payloads results/ri/<stamp> \
      --dhis-period 20261001 --dhis-org-unit qaifNR1cHub --dhis-dataset-aoc Fixed/Facility
"""

from __future__ import annotations

import argparse
import functools
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dhis2.data_value_set import (
    PayloadError,
    DataSetMetadata,
    build_data_value_set,
    load_cell_map,
    load_data_set,
    parse_day,
    period_for_date,
    resolve_attribute_option_combo,
    resolve_org_unit,
)

HERE = Path(__file__).resolve().parent
MAP_PATH = HERE / "ri_label_map.json"
METADATA_PATH = HERE / "metadata-RI.json"
DATA_SET_ID = "D8b6NdpAPFv"
PAYLOAD_SUFFIX = ".dataValueSet.json"
# 16811-KISMAYO HOSPITAL. A placeholder until Section A is read from the
# photo: none of the ten samples comes from this facility.
DEFAULT_ORG_UNIT = "u92mAysddAV"
# Session type "Not filled": true while Section A is not read, and valid for
# the data set, unlike DHIS2's default combo.
DEFAULT_ATTRIBUTE_OPTION_COMBO = "YH1rsq0AaX3"

_SAMPLE_FOLDER = re.compile(r"Sample-(\d+)")
_SECTION_FILE = re.compile(r"Sample-(\d+)-([A-H])\.json")


@functools.cache
def load_ri_data_set() -> DataSetMetadata:
    """The RI v2 data set, read from the metadata export."""
    return load_data_set(METADATA_PATH, DATA_SET_ID)


@dataclass(frozen=True)
class PayloadHeader:
    """What every payload a command writes shares, until Section A is read."""

    day: date = field(default_factory=date.today)
    org_unit: str = DEFAULT_ORG_UNIT
    attribute_option_combo: str | None = DEFAULT_ATTRIBUTE_OPTION_COMBO

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> PayloadHeader:
        """The header from ``add_payload_arguments`` flags, today when no ``--dhis-period``."""
        return cls(
            day=args.dhis_period or date.today(),
            org_unit=args.dhis_org_unit,
            attribute_option_combo=args.dhis_dataset_aoc,
        )


@dataclass(frozen=True)
class WrittenPayload:
    path: Path
    values: int
    period: str
    org_unit: str
    attribute_option_combo: str | None
    warnings: tuple[str, ...]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_sample_payloads(
    output_root: Path, header: PayloadHeader | None = None
) -> list[WrittenPayload]:
    """Write ``Sample-<n>.dataValueSet.json`` beside each sample's section files.

    ``output_root`` holds one ``Sample-<n>`` folder per sample, as a run
    writes them. A sample with no B–H section file is skipped. Every payload
    gets the same ``header`` (default: today, ``DEFAULT_ORG_UNIT``,
    ``DEFAULT_ATTRIBUTE_OPTION_COMBO``).
    """
    data_set = load_ri_data_set()
    cells = load_cell_map(MAP_PATH, data_set)
    header = header or PayloadHeader()
    written: list[WrittenPayload] = []
    folders = [
        path
        for path in output_root.iterdir()
        if path.is_dir() and _SAMPLE_FOLDER.fullmatch(path.name)
    ] if output_root.is_dir() else []
    for folder in sorted(folders, key=lambda path: int(path.name.split("-")[1])):
        number = folder.name.split("-")[1]
        sections = []
        for path in sorted(folder.iterdir()):
            match = _SECTION_FILE.fullmatch(path.name)
            if match and match.group(1) == number and match.group(2) != "A":
                sections.append(_read_json(path))
        if not sections:
            continue
        result = build_data_value_set(
            sections,
            cells=cells,
            data_set=data_set,
            day=header.day,
            org_unit=header.org_unit,
            attribute_option_combo=header.attribute_option_combo,
        )
        path = folder / f"Sample-{number}{PAYLOAD_SUFFIX}"
        path.write_text(
            json.dumps(result.payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(
            WrittenPayload(
                path=path,
                values=len(result.payload["dataValues"]),
                period=result.payload["period"],
                org_unit=result.payload["orgUnit"],
                attribute_option_combo=result.payload.get("attributeOptionCombo"),
                warnings=tuple(result.warnings),
            )
        )
    return written


def period_arg(text: str) -> date:
    """``--dhis-period`` for argparse: a day as ``YYYYMMDD`` or ``YYYY-MM-DD``."""
    try:
        day = parse_day(text)
        period_for_date(day, load_ri_data_set().period_type)
    except PayloadError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return day


def org_unit_arg(text: str) -> str:
    """``--dhis-org-unit`` for argparse: the UID of an org unit of the RI data set."""
    try:
        resolve_org_unit(text, load_ri_data_set())
    except PayloadError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text.strip()


def aoc_arg(text: str) -> str:
    """``--dhis-dataset-aoc`` for argparse: an attribute option combo's UID or name."""
    try:
        resolve_attribute_option_combo(text, load_ri_data_set())
    except PayloadError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text.strip()


def add_payload_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the payload header flags used by every RI command that writes payloads.

    They start with ``--dhis-`` because they set the DHIS2 payload only.
    ``PayloadHeader.from_args`` turns the parsed flags into a header.
    """
    parser.add_argument(
        "--dhis-period",
        type=period_arg,
        default=None,
        metavar="YYYYMMDD",
        help=(
            "DHIS2 period for every Sample-<n>.dataValueSet.json, as YYYYMMDD "
            "or YYYY-MM-DD (default: today). Section A is not read yet."
        ),
    )
    parser.add_argument(
        "--dhis-org-unit",
        type=org_unit_arg,
        default=DEFAULT_ORG_UNIT,
        metavar="UID",
        help=(
            "Org unit UID for every Sample-<n>.dataValueSet.json, one the RI "
            f"data set is assigned to in {METADATA_PATH.name}; MFL codes are "
            f"not accepted (default: {DEFAULT_ORG_UNIT}, 16811-KISMAYO HOSPITAL)."
        ),
    )
    combos = load_ri_data_set().attribute_option_combos
    parser.add_argument(
        "--dhis-dataset-aoc",
        type=aoc_arg,
        default=DEFAULT_ATTRIBUTE_OPTION_COMBO,
        metavar="NAME_OR_UID",
        help=(
            "attributeOptionCombo for every Sample-<n>.dataValueSet.json, by "
            f"name or UID from {METADATA_PATH.name}: {', '.join(combos.values())} "
            f"(default: {DEFAULT_ATTRIBUTE_OPTION_COMBO}, "
            f"{combos[DEFAULT_ATTRIBUTE_OPTION_COMBO]})."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write DHIS2 payloads for the section files of earlier runs."
    )
    parser.add_argument(
        "folders",
        nargs="+",
        type=Path,
        help="Folders holding Sample-<n> folders, e.g. results/ri/<stamp>",
    )
    add_payload_arguments(parser)
    args = parser.parse_args()
    header = PayloadHeader.from_args(args)
    for folder in args.folders:
        for item in write_sample_payloads(folder, header):
            details = [f"{item.values} values", item.period, item.org_unit]
            if item.attribute_option_combo:
                details.append(item.attribute_option_combo)
            print(f"{item.path} ({', '.join(details)})")
            for warning in item.warnings:
                print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
