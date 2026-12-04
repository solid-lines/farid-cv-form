"""The FARID RI Smart Tally Sheet v2.1: sections, labels and DHIS2 elements.

Section and field names are the printed ones. Sections C–F and H are built
from the DHIS2 data elements of the RI v2 data set, in the order the sheet
prints them, so the same tables name a cell on paper and in DHIS2.
``RI_SCHEMA`` holds every section's labels; ``form/payload.py`` uses it to
shape each section JSON.
"""

from __future__ import annotations

from form.payload import SectionSchema

SECTION_A_NAME = "A - Meta data"
SECTION_B_NAME = "B - Children vaccinated"
SECTION_C_NAME = "C - Vaccinations (0-5m)"
SECTION_D_NAME = "D - Vaccinations (6-11m)"
SECTION_E_NAME = "E - Vaccinations (12-23m)"
SECTION_F_NAME = "F - Vaccinations (24-59m)"
SECTION_G_NAME = "G - Missed opportunities"
SECTION_H_NAME = "H - Vaccine doses"

SECTION_NAMES: dict[str, str] = {
    "A": SECTION_A_NAME,
    "B": SECTION_B_NAME,
    "C": SECTION_C_NAME,
    "D": SECTION_D_NAME,
    "E": SECTION_E_NAME,
    "F": SECTION_F_NAME,
    "G": SECTION_G_NAME,
    "H": SECTION_H_NAME,
}

# Age bands on sections C–F, in sheet order. Each entry is
# (DHIS2 data element, dose rows printed in that band).
# Export runs follow the printed antigen order: BCG, OPV, IPV, Penta, PCV, Rota, MR.
BCG = "lmjlXdESFpK"
OPV = "kqaoGw8lMNX"
IPV = "EBfASP4Qie2"
PENTA = "I4tn1B0EpY7"
PCV = "YCDtYbxcbyZ"
ROTA = "jmrkvipyuKe"
MR = "jKMk0zR0V5f"
CHILDREN = "K4LB3bxabvR"
MOV = "rJ8fKQzh4mE"
UNSCORED = "yevBm3aRq19"

VACCINE_BANDS: tuple[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], ...] = (
    (
        "C",
        (
            (BCG, ("BCG",)),
            (OPV, ("OPV 0", "OPV 1", "OPV 2", "OPV 3")),
            (IPV, ("IPV 1", "IPV 2")),
            (PENTA, ("Penta 1", "Penta 2", "Penta 3")),
            (PCV, ("PCV 1", "PCV 2", "PCV 3")),
            (ROTA, ("Rota 1", "Rota 2")),
        ),
    ),
    (
        "D",
        (
            (BCG, ("BCG",)),
            (OPV, ("OPV 1", "OPV 2", "OPV 3")),
            (IPV, ("IPV 1", "IPV 2")),
            (PENTA, ("Penta 1", "Penta 2", "Penta 3")),
            (PCV, ("PCV 1", "PCV 2", "PCV 3")),
            (ROTA, ("Rota 1", "Rota 2")),
            (MR, ("MR 1",)),
        ),
    ),
    (
        "E",
        (
            (OPV, ("OPV 1", "OPV 2", "OPV 3")),
            (IPV, ("IPV 1", "IPV 2")),
            (PENTA, ("Penta 1", "Penta 2", "Penta 3")),
            (PCV, ("PCV 1", "PCV 2", "PCV 3")),
            (ROTA, ("Rota 1", "Rota 2")),
            (MR, ("MR 1", "MR 2")),
        ),
    ),
    (
        "F",
        (
            (OPV, ("OPV 1", "OPV 2", "OPV 3")),
            (IPV, ("IPV 1", "IPV 2")),
            (PENTA, ("Penta 1", "Penta 2", "Penta 3")),
            (PCV, ("PCV 1", "PCV 2", "PCV 3")),
            (MR, ("MR 1", "MR 2")),
        ),
    ),
)

CHILDREN_AGES = ("0-11m", "12-23m", "24-59m")
SEXES = ("Boys", "Girls")

# Section G is read across each row: left reason, then the reason beside it.
MOV_LABELS: tuple[str, ...] = (
    "Long waiting times",
    "Unwell child",
    "Vaccine stockouts",
    "Fear of injection",
    "Need to open multi dose vial",
    "Fear of adverse effect",
    "Other",
    "Caregiver refusal",
)
# Section H, sheet order. Category combos are named in the RI data set export.
INVENTORY: tuple[tuple[str, str], ...] = (
    ("toqcHuyaz45", "BCG"),
    ("rwU8QAWxoTv", "Penta"),
    ("OuD4J0IeSvn", "OPV"),
    ("CqOqDOHGznY", "IPV"),
    ("pVeUi7Qy0o5", "MR"),
    ("GhnAXM6c7ky", "PCV"),
    ("W0XnhMv3wTc", "Rota"),
    ("EZ3CFfBUFMS", "Td"),
)
ISSUED_COC = "YqofnU53TDR"
RETURNED_COC = "vgNptm2GXdG"

# Section A, the sheet header. Photos of it are not read; its ground truth
# holds only the Date and MFL code from the DHIS2 export.
SECTION_A_LABELS: tuple[str, ...] = (
    "Date",
    "MFL code",
    "Facility name",
    "Location/Village name",
    "District",
    "Session type",
    "Campaign Day",
    "Region",
    "Reporting officer Name",
    "Reporting officer Signature",
)


def _sex_labels(rows: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{row} | {sex}" for row in rows for sex in SEXES)


def band_rows(letter: str) -> tuple[str, ...]:
    for band, antigens in VACCINE_BANDS:
        if band == letter:
            return tuple(row for _element, rows in antigens for row in rows)
    raise KeyError(letter)


SECTION_B_LABELS = tuple(
    f"Children vaccinated | {sex} | {age}" for age in CHILDREN_AGES for sex in SEXES
)
SECTION_C_LABELS = _sex_labels(band_rows("C"))
SECTION_D_LABELS = _sex_labels(band_rows("D"))
SECTION_E_LABELS = _sex_labels(band_rows("E"))
SECTION_F_LABELS = _sex_labels(band_rows("F"))
SECTION_G_LABELS = MOV_LABELS
SECTION_H_LABELS = tuple(
    f"{vaccine} | {column}"
    for _element, vaccine in INVENTORY
    for column in ("Issued", "Returned")
)

_RI_LABELS = {
    SECTION_A_NAME: SECTION_A_LABELS,
    SECTION_B_NAME: SECTION_B_LABELS,
    SECTION_C_NAME: SECTION_C_LABELS,
    SECTION_D_NAME: SECTION_D_LABELS,
    SECTION_E_NAME: SECTION_E_LABELS,
    SECTION_F_NAME: SECTION_F_LABELS,
    SECTION_G_NAME: SECTION_G_LABELS,
    SECTION_H_NAME: SECTION_H_LABELS,
}
_RI_ALIASES = {
    alias: name
    for letter, name in SECTION_NAMES.items()
    for alias in (letter.casefold(), name.casefold())
}
RI_SCHEMA = SectionSchema("ri", _RI_ALIASES, _RI_LABELS)
