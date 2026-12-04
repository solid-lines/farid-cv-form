"""The ten real samples under ``data/ri/real`` and how their photos are named.

Each sample folder ``Sample N`` has one photo per section, named
``Sample-{n}-{letter}.jpg`` (A–H), the sample's DHIS2 ``dataValues`` export,
and the expected JSON of each photo under ``ground_truth/``.
"""

from __future__ import annotations

import re
from pathlib import Path

from form.ri import SECTION_NAMES

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REAL_RI_DIR = DATA_DIR / "ri" / "real"

_SAMPLE_DIR = re.compile(r"Sample (\d+)$")


def iter_sample_dirs(root: Path | None = None) -> list[Path]:
    folder = root or REAL_RI_DIR
    if not folder.exists():
        return []
    samples = []
    for path in folder.iterdir():
        match = _SAMPLE_DIR.fullmatch(path.name)
        if path.is_dir() and match:
            samples.append((int(match.group(1)), path))
    return [path for _number, path in sorted(samples)]


def section_images(sample_dir: Path) -> list[Path]:
    """Section photos ``Sample-{n}-A.jpg`` … ``Sample-{n}-H.jpg``.

    Duplicate copies such as ``Sample-1-B (1).jpg`` are ignored.
    """
    suffix = sample_dir.name.rsplit(" ", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"Sample folder {sample_dir.name!r} has no number")
    number = int(suffix)
    images: list[Path] = []
    missing: list[str] = []
    for letter in SECTION_NAMES:
        path = sample_dir / f"Sample-{number}-{letter}.jpg"
        if path.exists():
            images.append(path)
        else:
            missing.append(letter)
    if missing:
        raise ValueError(
            f"{sample_dir.name} is missing section photo(s): {', '.join(missing)}"
        )
    return images


def expected_json_path(image_path: Path) -> Path:
    return image_path.parent / "ground_truth" / f"{image_path.stem}.expected.json"
