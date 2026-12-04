from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluations.scoring import compare_to_ground_truth
from processors.opencv_helpers import OpenCVError
from processors.opencv_ri import (
    _decode,
    _digit_box,
    _dose_boxes,
    _draw_dose_box,
    _section_quad,
    _split_dose,
    _warp_section,
    parse_ri_image,
    write_circle_debug,
)
from processors.ri_mnist import _mnist_layout, _stroke, read_mnist_digit

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "data" / "ri" / "template" / "Farid-RI STS-v2.1-20251216.pdf"
REAL = ROOT / "data" / "ri" / "real"
# 200 dpi crops of each section's four corner squares, matching the measured tables.
TEMPLATE_WINDOWS = {
    "B": (1, (972, 539, 1507.5, 854)),
    "C": (1, (224, 1168.5, 759.5, 1700.5)),
    "D": (1, (972, 1168.5, 1507.5, 1704.5)),
    "E": (2, (224, 460, 759.5, 987.5)),
    "F": (2, (972, 460, 1507.5, 924.5)),
    "G": (2, (342, 1405, 641.5, 1696.5)),
}
MARGIN = 36


def _pages(tmp_path: Path) -> dict[int, Path]:
    subprocess.run(
        ["pdftoppm", "-png", "-r", "200", str(TEMPLATE), str(tmp_path / "page")],
        check=True,
    )
    return {1: tmp_path / "page-1.png", 2: tmp_path / "page-2.png"}


def _blank_bytes(pages: dict[int, Path], letter: str) -> bytes:
    page_number, (x0, y0, x1, y1) = TEMPLATE_WINDOWS[letter]
    image = cv2.imread(str(pages[page_number]))
    crop = image[
        int(round(y0)) - MARGIN : int(round(y1)) + MARGIN,
        int(round(x0)) - MARGIN : int(round(x1)) + MARGIN,
    ]
    ok, encoded = cv2.imencode(".png", crop)
    assert ok
    return encoded.tobytes()


def _photo(sample: int, letter: str) -> bytes:
    path = REAL / f"Sample {sample}" / f"Sample-{sample}-{letter}.jpg"
    return path.read_bytes()


def _expected(sample: int, letter: str) -> dict:
    path = (
        REAL
        / f"Sample {sample}"
        / "ground_truth"
        / f"Sample-{sample}-{letter}.expected.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _values(payload: dict) -> dict[str, str | None]:
    return {field["label"]: field["value"] for field in payload["fields"]}


def test_blank_template_tallies_are_zero(tmp_path: Path) -> None:
    pages = _pages(tmp_path)
    for letter in "BCDEFG":
        payload = parse_ri_image(_blank_bytes(pages, letter), letter)
        numeric = [
            int(value)
            for value in _values(payload).values()
            if isinstance(value, str) and value.isdigit()
        ]
        assert numeric, letter
        assert set(numeric) == {0}, letter


def test_sample_1_section_b_counts() -> None:
    payload = parse_ri_image(_photo(1, "B"), "B - Children vaccinated")
    assert _values(payload) == {
        "Children vaccinated | Boys | 0-11m": "3",
        "Children vaccinated | Girls | 0-11m": "1",
        "Children vaccinated | Boys | 12-23m": "5",
        "Children vaccinated | Girls | 12-23m": "10",
        "Children vaccinated | Boys | 24-59m": "3",
        "Children vaccinated | Girls | 24-59m": "10",
    }


def test_sample_1_section_g_counts() -> None:
    payload = parse_ri_image(_photo(1, "G"), "G")
    assert _values(payload) == {
        "Long waiting times": "7",
        "Unwell child": "3",
        "Vaccine stockouts": "9",
        "Fear of injection": "1",
        "Need to open multi dose vial": "9",
        "Fear of adverse effect": "4",
        "Other": "8",
        "Caregiver refusal": "8",
    }


def test_section_a_is_not_processed() -> None:
    with pytest.raises(OpenCVError, match="supports"):
        parse_ri_image(_photo(1, "A"), "A")


def test_sample_1_section_h_doses() -> None:
    """Every value here is what the sheet says, not what the model returns."""
    payload = parse_ri_image(_photo(1, "H"), "H")
    values = _values(payload)
    assert len(values) == 16
    assert values["BCG | Returned"] == "2"
    assert values["Penta | Issued"] == "8"
    assert values["OPV | Issued"] == "5"
    assert values["OPV | Returned"] == "1"
    assert values["Rota | Issued"] == "10"
    assert values["Rota | Returned"] == "10"
    assert values["Td | Returned"] == "1"
    assert values["PCV | Issued"] == "10"


def test_section_h_finds_ink_only_in_written_cells() -> None:
    """A blank cell stays empty, and no written digit is dropped."""
    for sample in range(1, 11):
        sheet = _warp_section(_decode(_photo(sample, "H")), "H")
        doses = _values(_expected(sample, "H"))
        for index, (label, cell) in enumerate(_dose_boxes()):
            position = index % 2
            written = doses[label].rjust(2)[position] != " "
            x1, y1, x2, y2 = _digit_box(*cell)
            found = _stroke(sheet[y1:y2, x1:x2]) is not None
            assert found == written, (sample, label, ("tens", "units")[position])


def test_section_h_ink_survives_a_dim_photo() -> None:
    """Half the exposure must not turn a written cell into a blank one."""
    for sample in range(1, 11):
        photo = _decode(_photo(sample, "H"))
        sheet = _warp_section((photo * 0.5).astype(np.uint8), "H")
        doses = _values(_expected(sample, "H"))
        for index, (label, cell) in enumerate(_dose_boxes()):
            written = doses[label].rjust(2)[index % 2] != " "
            x1, y1, x2, y2 = _digit_box(*cell)
            found = _stroke(sheet[y1:y2, x1:x2]) is not None
            assert found == written, (sample, label, index % 2)


@pytest.mark.parametrize("damage", ["dark", "covered corner"])
def test_section_h_refuses_a_photo_without_its_corners(damage: str) -> None:
    """Doses must never be read from a sheet that could not be aligned."""
    photo = _decode(_photo(1, "H"))
    if damage == "dark":
        photo = (photo * 0.35).astype(np.uint8)
    else:
        x, y = (int(value) for value in _section_quad(photo)[0])
        cv2.rectangle(photo, (x - 130, y - 130), (x + 130, y + 130), (205, 205, 205), -1)
    ok, encoded = cv2.imencode(".png", photo)
    assert ok
    with pytest.raises(OpenCVError, match="corner squares"):
        parse_ri_image(encoded.tobytes(), "H")


@pytest.mark.parametrize("letter", "BCDEFGH")
def test_every_section_refuses_a_photo_without_its_corners(letter: str) -> None:
    """A washed-out photo hides the corner squares, so nothing may be read from it."""
    photo = _decode(_photo(1, letter))
    washed_out = np.clip(photo * 0.6 + 90, 0, 255).astype(np.uint8)
    assert _section_quad(washed_out) is None
    ok, encoded = cv2.imencode(".png", washed_out)
    assert ok
    with pytest.raises(OpenCVError, match=f"Section {letter} corner squares"):
        parse_ri_image(encoded.tobytes(), letter)


def test_every_real_photo_finds_its_corners() -> None:
    """The refusal above must never reach one of the real photos."""
    for sample in range(1, 11):
        for letter in "BCDEFGH":
            corners = _section_quad(_decode(_photo(sample, letter)))
            assert corners is not None, (sample, letter)


def test_stroke_keeps_a_digit_written_in_two_pieces() -> None:
    cell = np.full((188, 188, 3), 200, np.uint8)
    cell[40:52, 60:130] = 40
    cell[70:150, 60:72] = 40
    ink = _stroke(cell)
    assert ink is not None
    assert ink[46, 100] > 0
    assert ink[110, 66] > 0


def test_mnist_layout_fits_the_box_and_centers_the_mass() -> None:
    ink = np.zeros((188, 188), np.float32)
    ink[20:140, 30:40] = 100.0
    ink[130:140, 30:90] = 100.0
    canvas = _mnist_layout(ink)
    assert canvas.shape == (28, 28)
    moments = cv2.moments(canvas)
    assert moments["m10"] / moments["m00"] == pytest.approx(13.5, abs=0.1)
    assert moments["m01"] / moments["m00"] == pytest.approx(13.5, abs=0.1)
    rows = np.where(canvas.max(axis=1) > 0.2)[0]
    assert 19 <= rows[-1] - rows[0] + 1 <= 21


def test_real_samples_keep_section_h_accuracy() -> None:
    """The ten sheets read 140 of 160 doses correctly with the MNIST model."""
    matched = total = 0
    for sample in range(1, 11):
        comparison = compare_to_ground_truth(
            model_output=json.dumps(parse_ri_image(_photo(sample, "H"), "H")),
            ground_truth=_expected(sample, "H"),
        )
        matched += int(comparison["matched"])
        total += int(comparison["total"])
    assert total == 160
    assert matched / total >= 0.85, f"H {matched}/{total}"


def test_mnist_reads_are_the_same_from_several_threads() -> None:
    """The runner reads two photos at a time, and the reader is shared.

    LiteRT allows one caller at a time. Without the lock in
    ``read_mnist_digit``, parallel reads raised "There is at least 1
    reference to internal data in the interpreter".
    """
    cells = []
    for sample in range(1, 5):
        warped = _warp_section(_decode(_photo(sample, "H")), "H")
        cells.extend((warped, _digit_box(*box)) for _label, box in _dose_boxes())
    sequential = [read_mnist_digit(image, box) for image, box in cells]

    for _trial in range(3):
        with ThreadPoolExecutor(max_workers=8) as pool:
            parallel = list(pool.map(lambda cell: read_mnist_digit(*cell), cells))
        assert parallel == sequential


def test_real_samples_keep_high_tally_accuracy() -> None:
    """Every real photo is scored. Tallies should stay near the DHIS2 values."""
    totals = {letter: [0, 0] for letter in "BCDEFG"}
    for sample in range(1, 11):
        for letter in "BCDEFG":
            payload = parse_ri_image(_photo(sample, letter), letter)
            comparison = compare_to_ground_truth(
                model_output=json.dumps(payload),
                ground_truth=_expected(sample, letter),
            )
            totals[letter][0] += int(comparison["matched"])
            totals[letter][1] += int(comparison["total"])
    for letter, (matched, total) in totals.items():
        assert total
        assert matched / total >= 0.9, f"{letter} {matched}/{total}"


def test_circle_debug_paints_counted_circles_green(tmp_path: Path) -> None:
    dest = tmp_path / "Sample-1-B-circles.png"
    assert write_circle_debug(_photo(1, "B"), "B", dest) == dest
    image = cv2.imread(str(dest))
    green = (image[:, :, 1] > 140) & (image[:, :, 2] < 80) & (image[:, :, 0] < 80)
    red = (image[:, :, 2] > 180) & (image[:, :, 1] < 80) & (image[:, :, 0] < 80)
    assert int(green.sum()) > 100
    assert int(red.sum()) > 100


def _painted(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    green = (image[:, :, 1] > 140) & (image[:, :, 2] < 80) & (image[:, :, 0] < 80)
    red = (image[:, :, 2] > 180) & (image[:, :, 1] < 80) & (image[:, :, 0] < 80)
    return green, red


def test_split_dose_keeps_a_single_digit_in_the_units_cell() -> None:
    assert _split_dose("4") == ("", "4")
    assert _split_dose("10") == ("1", "0")
    assert _split_dose(None) == ("", "")


def test_dose_box_is_green_on_a_match_and_red_on_a_miss() -> None:
    """The MNIST digit is on the left and the expected digit is on the right."""
    agree = np.full((90, 160, 3), 255, np.uint8)
    _draw_dose_box(agree, (4, 4, 70, 36), "4", "4")
    green, red = _painted(agree)
    assert int(green[10:28, 12:28].sum()) > 5
    assert int(green[10:28, 120:138].sum()) > 5
    assert int(red.sum()) == 0

    miss = np.full((90, 160, 3), 255, np.uint8)
    _draw_dose_box(miss, (4, 4, 70, 36), "4", "9")
    green, red = _painted(miss)
    assert int(red[10:28, 12:28].sum()) > 5
    assert int(red[10:28, 120:138].sum()) > 5
    assert int(green.sum()) == 0

    blank = np.full((90, 160, 3), 255, np.uint8)
    _draw_dose_box(blank, (4, 4, 70, 36), "4", "")
    _green, red = _painted(blank)
    assert int(red[10:28, 12:28].sum()) > 5
    assert int(red[10:28, 120:138].sum()) == 0


def test_section_h_debug_colors_a_cell_by_its_expected_digit(tmp_path: Path) -> None:
    doses = {field["label"]: field["value"] for field in _expected(1, "H")["fields"]}
    sheet = _warp_section(_decode(_photo(1, "H")), "H")
    seen: dict[str, int] = {}
    target: tuple[str, int, tuple[int, int, int, int]] | None = None
    for label, box in _dose_boxes():
        place = seen.get(label, 0)
        seen[label] = place + 1
        tens, units = _split_dose(doses[label])
        expected = (tens, units)[place]
        read = read_mnist_digit(sheet, _digit_box(*box)) or ""
        # A tens digit can be written back only when the units digit is present.
        if read == expected and read and (place == 1 or units):
            target = (label, place, box)
            break
    assert target is not None
    label, place, box = target

    dest = tmp_path / "Sample-1-H-boxes.png"
    assert write_circle_debug(_photo(1, "H"), "H", dest, doses=doses) == dest
    image = cv2.imread(str(dest))
    x1, y1, x2, y2 = (value * 2 for value in box)
    cell = image[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3]
    mid = cell.shape[1] // 2
    left_green, left_red = _painted(cell[:, :mid])
    right_green, right_red = _painted(cell[:, mid:])
    assert int(left_green.sum()) > 5
    assert int(right_green.sum()) > 5
    assert int(left_red.sum()) == 0
    assert int(right_red.sum()) == 0

    pair = list(_split_dose(doses[label]))
    pair[place] = "9" if pair[place] != "9" else "8"
    missed = dict(doses)
    missed[label] = f"{pair[0]}{pair[1]}"
    wrong = tmp_path / "miss.png"
    write_circle_debug(_photo(1, "H"), "H", wrong, doses=missed)
    missed_image = cv2.imread(str(wrong))
    cell = missed_image[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3]
    left_green, left_red = _painted(cell[:, :mid])
    right_green, right_red = _painted(cell[:, mid:])
    assert int(left_red.sum()) > 5
    assert int(right_red.sum()) > 5
    assert int(left_green.sum()) == 0
    assert int(right_green.sum()) == 0


def test_section_h_debug_without_doses_draws_blue_boxes(tmp_path: Path) -> None:
    dest = write_circle_debug(_photo(1, "H"), "H", tmp_path / "read-only.png")
    image = cv2.imread(str(dest))
    for _label, box in _dose_boxes():
        x1, y1, x2, y2 = (value * 2 for value in box)
        cell = image[y1 + 3 : y2 - 3, x1 + 3 : x2 - 3]
        green, red = _painted(cell)
        assert int(green.sum()) == 0
        assert int(red.sum()) == 0
    x1, y1, x2, y2 = (value * 2 for value in _dose_boxes()[0][1])
    edge = image[y1 - 1 : y1 + 2, x1:x2]
    blue = (edge[:, :, 0] > 180) & (edge[:, :, 1] > 80) & (edge[:, :, 2] < 80)
    assert int(blue.sum()) > 10
