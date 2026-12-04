from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import date
from pathlib import Path

import pytest

from dhis2.data_value_set import (
    Operand,
    PayloadError,
    build_data_value_set,
    load_cell_map,
    load_data_set,
    parse_day,
    period_for_date,
)
from dhis2.ri_payloads import (
    DATA_SET_ID,
    DEFAULT_ORG_UNIT,
    MAP_PATH,
    METADATA_PATH,
    PayloadHeader,
    add_payload_arguments,
    load_ri_data_set,
    write_sample_payloads,
)
from evaluations.ground_truth import section_payloads
from evaluations.label_map import label_map_document
from evaluations.samples import REAL_RI_DIR, iter_sample_dirs
from form.ri import SECTION_NAMES, UNSCORED
from offline_runner import write_sample_outputs

SAMPLES = [path.name for path in iter_sample_dirs(REAL_RI_DIR)]


FIXED_FACILITY = "QW52jBXVOUb"
# Org unit UIDs of 57325-BANADIR HOSPITAL (Sample 1) and 32535 (Sample 2).
BANADIR = "qaifNR1cHub"
SAMPLE_2_ORG_UNIT = "Nmw8yXqiigV"


@pytest.fixture(scope="module")
def data_set():
    return load_ri_data_set()


@pytest.fixture(scope="module")
def cells(data_set):
    return load_cell_map(MAP_PATH, data_set)


def _export(sample: str) -> list[dict]:
    path = next((REAL_RI_DIR / sample).glob("*dataValues.json"))
    return json.loads(path.read_text(encoding="utf-8"))["dataValues"]


def _section(letter: str, name: str, fields: dict[str, str | None]) -> dict:
    return {
        "section": f"{letter} - {name}",
        "fields": [{"label": label, "value": value} for label, value in fields.items()],
    }


DAY = date(2026, 10, 1)


def test_label_map_file_matches_the_exports() -> None:
    document = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    assert document == label_map_document()
    assert len(document["cells"]) == 146


SEX = {"Boys": "Male", "Girls": "Female"}
# Sheet abbreviation -> data element form name in dhis2/metadata-RI.json.
VACCINATED = {
    "BCG": "BCG",
    "OPV": "OPV",
    "IPV": "IPV",
    "Penta": "Pentavalent",
    "PCV": "PCV",
    "Rota": "Rota",
    "MR": "MRI",
}
INVENTORY = {
    "BCG": "Bacillus Calmette-Guérin (BCG) Inventory",
    "OPV": "OPV Inventory",
    "IPV": "IPV Inventory",
    "Penta": "Pentavalent Inventory",
    "PCV": "PCV Inventory",
    "Rota": "Rotavirus Inventory",
    "MR": "Measles/Rubella Inventory",
    "Td": "Td (tetanus+diptheria) Inventory",
}
COLUMN = {"Issued": "Issued", "Returned": "Returned/Remaining"}
# DHIS2 spells this option with a trailing semicolon.
REASON = {"Fear of adverse effect": "Fear of adverse effect;"}


def _months(band: str) -> str:
    return band.removesuffix("m") + " months"


def _sheet_meaning(letter: str, label: str) -> tuple[str, frozenset[str]]:
    """(data element, category options) that a printed label stands for."""
    parts = label.split(" | ")
    if letter == "B":
        _, sex, band = parts
        return "Children vaccinated", frozenset({SEX[sex], _months(band)})
    if letter in "CDEF":
        vaccine, sex = parts
        antigen, _, dose = vaccine.partition(" ")
        band = re.search(r"\((\d+-\d+m)\)", SECTION_NAMES[letter]).group(1)
        options = {f"Dose {dose or 1}", _months(band), SEX[sex]}
        return VACCINATED[antigen], frozenset(options)
    if letter == "G":
        return "Missed opportunities for vaccination", frozenset({REASON.get(label, label)})
    antigen, column = parts
    return INVENTORY[antigen], frozenset({COLUMN[column]})


def test_every_cell_means_what_its_label_says(cells) -> None:
    """The metadata names each cell's data element and options as the sheet prints them."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    options = {
        option["id"]: option.get("formName") or option["name"]
        for option in metadata["categoryOptions"]
    }
    combos = {combo["id"]: combo for combo in metadata["categoryOptionCombos"]}
    elements = {element["id"]: element for element in metadata["dataElements"]}

    mismatches = []
    for (letter, label), operand in cells.items():
        element = elements[operand.data_element]
        combo = combos[operand.category_option_combo]
        assert combo["categoryCombo"] == element["categoryCombo"], (letter, label)
        dhis2 = (
            element["formName"],
            frozenset(options[option["id"]] for option in combo["categoryOptions"]),
        )
        if dhis2 != _sheet_meaning(letter, label):
            mismatches.append((letter, label, dhis2))

    assert mismatches == []
    assert len(cells) == 146


def test_section_h_operands_are_the_data_sets_compulsory_operands(
    data_set, cells
) -> None:
    section_h = {operand for (letter, _label), operand in cells.items() if letter == "H"}
    assert section_h == {Operand(*operand) for operand in data_set.compulsory}
    names = {
        (operand["dataElement"]["id"], operand["categoryOptionCombo"]["id"]): operand["name"]
        for operand in json.loads(METADATA_PATH.read_text(encoding="utf-8"))[
            "dataSets"
        ][0]["compulsoryDataElementOperands"]
    }
    for (letter, label), operand in cells.items():
        if letter != "H":
            continue
        name = names[(operand.data_element, operand.category_option_combo)]
        column = label.split(" | ")[1]
        assert column in name, (label, name)


@pytest.mark.parametrize("sample", SAMPLES)
def test_ground_truth_round_trips_to_the_export(sample: str, data_set, cells) -> None:
    export = _export(sample)
    sections = section_payloads(export).values()

    result = build_data_value_set(
        sections,
        cells=cells,
        data_set=data_set,
        day=parse_day(export[0]["period"]),
        org_unit=DEFAULT_ORG_UNIT,
    )

    assert result.warnings == []
    payload = result.payload
    assert payload["dataSet"] == "D8b6NdpAPFv"
    assert payload["period"] == export[0]["period"]
    assert payload["orgUnit"] == DEFAULT_ORG_UNIT
    built = {
        (value["dataElement"], value["categoryOptionCombo"], value["value"])
        for value in payload["dataValues"]
    }
    expected = {
        (value["dataElement"], value["categoryOptionCombo"], str(value["value"]))
        for value in export
        if value["dataElement"] != UNSCORED
    }
    assert built == expected
    assert len(payload["dataValues"]) == len(expected)


def test_unread_and_zero_cells_are_left_out_and_bad_values_warned(
    data_set, cells
) -> None:
    section_h = _section(
        "H",
        "Vaccine doses",
        {
            "BCG | Issued": "08",
            "BCG | Returned": None,
            "Penta | Issued": "7?",
            "Penta | Returned": "00",
            "OPV | Issued": "0",
        },
    )

    result = build_data_value_set(
        [section_h], cells=cells, data_set=data_set, day=DAY, org_unit=BANADIR
    )

    assert result.payload["dataValues"] == [
        {
            "dataElement": "toqcHuyaz45",
            "categoryOptionCombo": "YqofnU53TDR",
            "value": "8",
        }
    ]
    assert any("'Penta | Issued'" in warning for warning in result.warnings)
    assert any("15 compulsory value(s) not sent" in warning for warning in result.warnings)
    assert all(set(value) == {"dataElement", "categoryOptionCombo", "value"}
               for value in result.payload["dataValues"])


def test_data_set_comes_from_the_metadata_export(data_set) -> None:
    assert data_set.id == DATA_SET_ID
    assert data_set.name == "RI v2"
    assert data_set.period_type == "Daily"
    assert len(data_set.data_elements) == 18
    assert len(data_set.compulsory) == 16
    assert len(data_set.org_units) == 68
    assert {DEFAULT_ORG_UNIT, BANADIR, SAMPLE_2_ORG_UNIT} <= data_set.org_units
    with pytest.raises(PayloadError, match="has no data set"):
        load_data_set(METADATA_PATH, "xxxxxxxxxxx")


def test_header_comes_from_the_day_and_org_unit(data_set, cells) -> None:
    result = build_data_value_set(
        [], cells=cells, data_set=data_set, day=DAY, org_unit=f" {BANADIR} "
    )

    assert result.payload == {
        "dataSet": "D8b6NdpAPFv",
        "period": "20261001",
        "orgUnit": BANADIR,
        "dataValues": [],
    }


def test_attribute_option_combos_are_the_session_types(data_set) -> None:
    assert data_set.attribute_option_combos == {
        "vIP9mHG4qvf": "Campaign",
        FIXED_FACILITY: "Fixed/Facility",
        "wVhYGAXEl7C": "Health camp",
        "YH1rsq0AaX3": "Not filled",
        "W02xtqFXCTW": "Outreach/Mobile",
        "lFEXdSFwk7l": "Transit pt",
        "sDMBdXZMPsB": "Unclear",
    }


@pytest.mark.parametrize("aoc", [FIXED_FACILITY, "Fixed/Facility", " fixed/facility "])
def test_attribute_option_combo_goes_in_the_header(data_set, cells, aoc: str) -> None:
    result = build_data_value_set(
        [], cells=cells, data_set=data_set, day=DAY, org_unit=BANADIR,
        attribute_option_combo=aoc,
    )

    assert list(result.payload) == [
        "dataSet", "period", "orgUnit", "attributeOptionCombo", "dataValues"
    ]
    assert result.payload["attributeOptionCombo"] == FIXED_FACILITY


def test_unknown_org_unit_and_attribute_option_combo_are_refused(data_set, cells) -> None:
    # 57325 is BANADIR HOSPITAL's MFL code: only UIDs are accepted.
    for org_unit in ("57325", "xxxxxxxxxxx"):
        with pytest.raises(PayloadError, match="MFL codes are not accepted"):
            build_data_value_set(
                [], cells=cells, data_set=data_set, day=DAY, org_unit=org_unit
            )
    # HllvX50cXC0 is DHIS2's default combo, not a Session type.
    for aoc in ("HllvX50cXC0", "default", "Outreach"):
        with pytest.raises(PayloadError, match="Fixed/Facility \\(QW52jBXVOUb\\)"):
            build_data_value_set(
                [], cells=cells, data_set=data_set, day=DAY, org_unit=BANADIR,
                attribute_option_combo=aoc,
            )


def test_parse_day_and_period_for_date() -> None:
    assert parse_day("20260729") == parse_day("2026-07-29") == date(2026, 7, 29)
    for text in ("29-07-2026", "20261332", "today"):
        with pytest.raises(PayloadError):
            parse_day(text)
    assert period_for_date(date(2026, 7, 29), "Daily") == "20260729"
    with pytest.raises(PayloadError):
        period_for_date(date(2026, 7, 29), "Monthly")


def _payload_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(exit_on_error=False)
    add_payload_arguments(parser)
    return parser


def test_payload_header_flags() -> None:
    parser = _payload_parser()
    before = date.today()

    defaults = PayloadHeader.from_args(parser.parse_args([]))
    given = PayloadHeader.from_args(
        parser.parse_args(
            [
                "--dhis-period", "2026-10-01",
                "--dhis-org-unit", "qaifNR1cHub",
                "--dhis-dataset-aoc", "Fixed/Facility",
            ]
        )
    )

    assert defaults.day in {before, date.today()}
    assert defaults.org_unit == DEFAULT_ORG_UNIT == "u92mAysddAV"
    assert defaults.attribute_option_combo == "YH1rsq0AaX3"
    assert given == PayloadHeader(DAY, "qaifNR1cHub", "Fixed/Facility")
    for flags in (
        ["--dhis-period", "01-10-2026"],
        ["--dhis-org-unit", "99999"],
        ["--dhis-org-unit", "57325"],
        ["--dhis-dataset-aoc", "default"],
        ["--dhis-dataset-aoc", "HllvX50cXC0"],
    ):
        with pytest.raises(argparse.ArgumentError):
            parser.parse_args(flags)


def test_payload_flags_are_the_three_dhis_options() -> None:
    parser = _payload_parser()
    flags = {
        option
        for action in parser._actions
        for option in action.option_strings
        if option not in ("-h", "--help")
    }
    assert flags == {"--dhis-period", "--dhis-org-unit", "--dhis-dataset-aoc"}


def _run_folder(tmp_path: Path) -> Path:
    truth = REAL_RI_DIR / "Sample 1" / "ground_truth"
    folder = tmp_path / "Sample-1"
    folder.mkdir()
    for letter in "BH":
        shutil.copy(truth / f"Sample-1-{letter}.expected.json", folder / f"Sample-1-{letter}.json")
    (tmp_path / "Sample-2").mkdir()
    return folder


def test_write_sample_payloads_beside_the_section_files(tmp_path: Path) -> None:
    folder = _run_folder(tmp_path)

    written = write_sample_payloads(
        tmp_path, PayloadHeader(date(2026, 9, 6), SAMPLE_2_ORG_UNIT, "Outreach/Mobile")
    )

    assert [item.path.name for item in written] == ["Sample-1.dataValueSet.json"]
    assert written[0].values == 6 + 16
    assert written[0].warnings == ()
    payload = json.loads(written[0].path.read_text(encoding="utf-8"))
    assert payload["period"] == written[0].period == "20260906"
    assert payload["orgUnit"] == written[0].org_unit == SAMPLE_2_ORG_UNIT
    assert payload["attributeOptionCombo"] == written[0].attribute_option_combo == "W02xtqFXCTW"
    assert len(payload["dataValues"]) == 22
    assert (folder / "Sample-1-B.json").exists()


def test_write_sample_payloads_defaults_to_today_and_the_constant(tmp_path: Path) -> None:
    _run_folder(tmp_path)
    before = date.today()

    (item,) = write_sample_payloads(tmp_path)

    assert item.period in {period_for_date(day, "Daily") for day in (before, date.today())}
    assert item.org_unit == "u92mAysddAV"
    assert item.attribute_option_combo == "YH1rsq0AaX3"
    assert json.loads(item.path.read_text(encoding="utf-8"))["attributeOptionCombo"] == "YH1rsq0AaX3"


def test_runner_logs_and_survives_a_failed_writer(tmp_path: Path, caplog) -> None:
    def broken(_root: Path) -> list:
        raise PayloadError("no map")

    write_sample_outputs(broken, tmp_path)

    assert "no map" in caplog.text
