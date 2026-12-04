"""Local extraction for FARID RI Smart Tally Sheet sections B–H.

Circle centers and text boxes were measured on the blank v2.1 PDF after the
same four-square warp the filled photos use.

Section A is not processed. Sections B–G count filled circles with OpenCV.
Section H vaccine doses are handwritten digits: each cell is classified by
the MNIST model in ``ri_mnist.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from form.ri import (
    CHILDREN_AGES,
    INVENTORY,
    MOV_LABELS,
    RI_SCHEMA,
    SECTION_NAMES,
    SEXES,
    band_rows,
)
from processors.opencv_helpers import (
    DEFAULT_SAMPLE_RATIO_THRESHOLD,
    OpenCVError,
    _blue_excess_at,
    _dark_ratio_at,
    _detect_inner_fiducials,
    _field,
    _normalize_image,
    _pencil_mark_at,
    _snap_to_printed_circle,
)
from processors.ri_mnist import read_mnist_digit

TALLY_RADIUS = 6
# A pale blue fill can leave the sample disk in the light center. Those marks
# measure about 9, while empty circles on these sheets stay at or below 6.
RI_BLUE_MARK_EXCESS = 9.0
# Some pen strokes sit a few pixels off that center. Search only when the
# center is already blue, and accept a nearby disk that is both dark and blue.
NUDGE_REACH = 8
NUDGE_CENTER_BLUE = 5.0
# Ten circle centers shared by sections B–F. Measured on the 200 dpi template.
BOYS_X = [28, 56, 83, 111, 139, 170, 197, 225, 253, 280]
GIRLS_X = [327, 355, 382, 410, 437, 469, 496, 524, 551, 579]
G_LEFT_X = [28, 56, 83, 111, 139, 166]
G_RIGHT_X = [206, 233, 261, 288, 315, 343]

# y of each circle line. B and G group consecutive lines into one cell.
TALLY_YS: dict[str, tuple[int, ...]] = {
    "B": (79, 106, 134, 166, 194, 221, 253, 280, 308),
    "C": (84, 116, 147, 178, 210, 242, 273, 304, 337, 368, 399, 430, 462, 494, 525),
    "D": (84, 116, 147, 178, 210, 242, 273, 304, 336, 368, 399, 430, 462, 494, 525),
    "E": (80, 111, 142, 173, 206, 237, 268, 299, 332, 363, 394, 425, 458, 489, 520),
    "F": (80, 111, 142, 173, 206, 237, 268, 299, 332, 363, 394, 425, 458),
    "G": (80, 107, 139, 166, 197, 225, 256, 284),
}
LINES_PER_CELL = {"B": 3, "C": 1, "D": 1, "E": 1, "F": 1, "G": 2}

# Canonical canvas and corner-square targets, from the blank template crop.
RI_CANON: dict[str, tuple[int, int]] = {
    "B": (608, 387),
    "C": (608, 604),
    "D": (608, 608),
    "E": (608, 600),
    "F": (608, 536),
    "G": (372, 363),
    "H": (512, 379),
}
RI_FIDUCIALS: dict[str, np.ndarray] = {
    "B": np.float32([[36.0, 36.0], [571.5, 36.0], [36.0, 351.0], [571.5, 351.0]]),
    "C": np.float32([[36.0, 36.5], [571.5, 36.5], [36.0, 568.5], [571.5, 568.5]]),
    "D": np.float32([[36.0, 36.5], [571.5, 36.5], [36.0, 572.5], [571.5, 572.5]]),
    "E": np.float32([[36.0, 36.0], [571.5, 36.0], [36.0, 563.5], [571.5, 563.5]]),
    "F": np.float32([[36.0, 36.0], [571.5, 36.0], [36.0, 500.5], [571.5, 500.5]]),
    "G": np.float32([[36.0, 36.0], [335.5, 36.0], [36.0, 327.5], [335.5, 327.5]]),
    "H": np.float32([[35.5, 36.0], [476.5, 36.0], [35.5, 343.0], [476.5, 343.0]]),
}

# Section H rows, measured on the warped blank template. Each row holds eight
# digit cells: tens and units for left Issued, left Returned, right Issued,
# then right Returned. A value is those two digits joined.
H_ROW_Y = ((95, 150), (150, 205), (205, 260), (260, 315))
H_DIGIT_X = (
    (8, 63),
    (63, 118),
    (126, 181),
    (181, 236),
    (275, 330),
    (330, 386),
    (393, 449),
    (449, 504),
)
# Stay inside the printed line so the border is not read as a stroke.
H_CELL_INSET = 4
# Section H is warped larger than the other sections. A digit cell is about
# 218 px wide in the photos, and pen strokes break up at its 55 px canonical size.
H_SCALE = 4


def _square_candidates(image: np.ndarray) -> tuple[list[tuple[float, float, float]], int, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    height, width = gray.shape
    min_side = max(14, int(min(width, height) * 0.012))
    max_side = int(min(width, height) * 0.08)
    found: list[tuple[float, float, float]] = []
    for index in range(1, count):
        _, _, component_width, component_height, area = stats[index]
        if not (
            min_side <= component_width <= max_side
            and min_side <= component_height <= max_side
        ):
            continue
        ratio = component_width / float(component_height or 1)
        density = area / float(component_width * component_height or 1)
        if 0.7 <= ratio <= 1.4 and density >= 0.5:
            found.append(
                (
                    float(centroids[index][0]),
                    float(centroids[index][1]),
                    (component_width + component_height) / 2,
                )
            )
    return found, width, height


def _rectangle_quad(image: np.ndarray) -> np.ndarray | None:
    """Largest pair of horizontal square-edges that form the section frame."""
    candidates, width, height = _square_candidates(image)
    pairs: list[tuple[tuple, tuple, float]] = []
    for index, (x1, y1, size1) in enumerate(candidates):
        for x2, y2, size2 in candidates[index + 1 :]:
            left, right = (
                ((x1, y1, size1), (x2, y2, size2))
                if x1 < x2
                else ((x2, y2, size2), (x1, y1, size1))
            )
            span = right[0] - left[0]
            if span < 0.32 * width or abs(left[1] - right[1]) > 0.1 * span:
                continue
            if abs(left[2] - right[2]) > 0.55 * max(left[2], right[2]):
                continue
            pairs.append((left, right, span))
    best: tuple[float, np.ndarray] | None = None
    for index, (left1, right1, span1) in enumerate(pairs):
        for left2, right2, _span2 in pairs[index + 1 :]:
            top, bottom = (
                ((left1, right1), (left2, right2))
                if left1[1] < left2[1]
                else ((left2, right2), (left1, right1))
            )
            vertical = (
                (bottom[0][1] - top[0][1]) + (bottom[1][1] - top[1][1])
            ) / 2
            if vertical < 0.28 * height:
                continue
            if abs(top[0][0] - bottom[0][0]) > 0.08 * span1:
                continue
            if abs(top[1][0] - bottom[1][0]) > 0.08 * span1:
                continue
            area = span1 * vertical
            if best is None or area > best[0]:
                best = (
                    area,
                    np.float32(
                        [
                            top[0][:2],
                            top[1][:2],
                            bottom[0][:2],
                            bottom[1][:2],
                        ]
                    ),
                )
    return None if best is None else best[1]


def _section_quad(image: np.ndarray) -> np.ndarray | None:
    """Four section corners. Fall back when the nearest-corner marks are skewed."""
    corners = _detect_inner_fiducials(image)
    if corners is None:
        return _rectangle_quad(image)
    top_left, top_right, bottom_left, _bottom_right = corners
    span = float(top_right[0] - top_left[0])
    left_skew = abs(float(top_left[0] - bottom_left[0])) / span if span else 1
    top_slope = abs(float(top_right[1] - top_left[1])) / span if span else 1
    if span > 50 and (left_skew > 0.07 or top_slope > 0.08):
        alt = _rectangle_quad(image)
        return alt if alt is not None else corners
    return corners


def _warp_section(image: np.ndarray, letter: str) -> np.ndarray:
    source = _section_quad(image)
    if source is None:
        # Without the corners no circle, digit cell or text line can be located.
        # Reading the whole photo as the section would report numbers that are
        # not on the sheet, so the photo is refused instead.
        raise OpenCVError(f"Section {letter} corner squares were not found")
    scale = H_SCALE if letter == "H" else 1
    width, height = RI_CANON[letter]
    return _normalize_image(
        image,
        size=(width * scale, height * scale),
        targets=RI_FIDUCIALS[letter] * scale,
        source_points=source,
    )


def _decode(image_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise OpenCVError("Image bytes could not be decoded")
    return image


def _circle_counted(
    image: np.ndarray,
    gray: np.ndarray,
    x: int,
    y: int,
    *,
    threshold: float,
) -> bool:
    """Count a bubble, including a pale mark whose ink sits just off the center."""
    dark = _dark_ratio_at(image, x, y, radius=TALLY_RADIUS, black_threshold=110)
    blue = _blue_excess_at(image, x, y)
    if (
        dark >= threshold
        or blue >= RI_BLUE_MARK_EXCESS
        or _pencil_mark_at(gray, x, y, radius=TALLY_RADIUS)
    ):
        return True
    if blue < NUDGE_CENTER_BLUE:
        return False
    for dy in range(-NUDGE_REACH, NUDGE_REACH + 1):
        for dx in range(-NUDGE_REACH, NUDGE_REACH + 1):
            if dx * dx + dy * dy > NUDGE_REACH * NUDGE_REACH:
                continue
            shifted_dark = _dark_ratio_at(
                image, x + dx, y + dy, radius=TALLY_RADIUS, black_threshold=110
            )
            shifted_blue = _blue_excess_at(image, x + dx, y + dy)
            if shifted_dark >= threshold and shifted_blue >= RI_BLUE_MARK_EXCESS:
                return True
    return False


def _tally_value(
    image: np.ndarray,
    ys: list[int],
    xs: list[int],
    *,
    threshold: float,
) -> int:
    return sum(sum(_line_counted(image, xs, y, threshold=threshold)) for y in ys)


def _parse_tally(image: np.ndarray, letter: str, *, threshold: float) -> dict[str, Any]:
    section_name = SECTION_NAMES[letter]
    ys = TALLY_YS[letter]
    per_cell = LINES_PER_CELL[letter]
    if letter == "G":
        left_x, right_x = G_LEFT_X, G_RIGHT_X
    else:
        left_x, right_x = BOYS_X, GIRLS_X
    cells = [
        list(ys[start : start + per_cell])
        for start in range(0, len(ys), per_cell)
    ]
    values: dict[str, Any] = {}
    if letter == "B":
        for age, line_ys in zip(CHILDREN_AGES, cells):
            for sex, xs in zip(SEXES, (left_x, right_x)):
                values[f"Children vaccinated | {sex} | {age}"] = _tally_value(
                    image, line_ys, xs, threshold=threshold
                )
    elif letter == "G":
        for index, line_ys in enumerate(cells):
            left_label = MOV_LABELS[index * 2]
            right_label = MOV_LABELS[index * 2 + 1]
            values[left_label] = _tally_value(image, line_ys, left_x, threshold=threshold)
            values[right_label] = _tally_value(
                image, line_ys, right_x, threshold=threshold
            )
    else:
        for row_name, line_ys in zip(band_rows(letter), cells):
            for sex, xs in zip(SEXES, (left_x, right_x)):
                values[f"{row_name} | {sex}"] = _tally_value(
                    image, line_ys, xs, threshold=threshold
                )
    labels = RI_SCHEMA.labels_for(section_name)
    return {
        "section": section_name,
        "fields": [_field(label, values.get(label)) for label in labels],
    }


def _join_digits(tens: str | None, units: str | None) -> str | None:
    """Join the tens cell and the units cell. A blank tens cell is omitted."""
    if tens is None and units is None:
        return None
    return f"{tens or ''}{units or ''}"


def _digit_box(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """The cell inside its printed lines, in pixels of the section H warp."""
    pad = H_CELL_INSET
    return (
        (x1 + pad) * H_SCALE,
        (y1 + pad) * H_SCALE,
        (x2 - pad) * H_SCALE,
        (y2 - pad) * H_SCALE,
    )


def _parse_section_h(image: np.ndarray) -> dict[str, Any]:
    # Left column vaccines, then the right column, matching the sheet.
    left = [name for _element, name in INVENTORY[:4]]
    right = [name for _element, name in INVENTORY[4:]]
    values: dict[str, Any] = {}
    for row_index, (y1, y2) in enumerate(H_ROW_Y):
        for column, vaccine in ((0, left[row_index]), (1, right[row_index])):
            cells = H_DIGIT_X[column * 4 : column * 4 + 4]
            digits = [
                read_mnist_digit(image, _digit_box(x1, y1, x2, y2)) for x1, x2 in cells
            ]
            values[f"{vaccine} | Issued"] = _join_digits(digits[0], digits[1])
            values[f"{vaccine} | Returned"] = _join_digits(digits[2], digits[3])
    section_name = SECTION_NAMES["H"]
    return {
        "section": section_name,
        "fields": [
            _field(label, values.get(label)) for label in RI_SCHEMA.labels_for(section_name)
        ],
    }


# Drawn ring radius on the warped sheet. Green means the parser counted that circle.
TALLY_RING = 13
_COUNTED_COLOR = (0, 170, 0)
_EMPTY_COLOR = (0, 0, 220)
_READ_COLOR = (220, 120, 0)


def _tally_lines(letter: str) -> list[tuple[list[int], int]]:
    columns = (G_LEFT_X, G_RIGHT_X) if letter == "G" else (BOYS_X, GIRLS_X)
    return [(list(xs), y) for y in TALLY_YS[letter] for xs in columns]


def _line_counted(
    image: np.ndarray,
    xs: list[int],
    y: int,
    *,
    threshold: float = DEFAULT_SAMPLE_RATIO_THRESHOLD,
) -> list[bool]:
    """Same mark test the tally uses, one flag per circle on the line."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    centers = [(int(x), int(y)) for x in xs]
    counted: list[bool] = []
    for index, (x, anchor_y) in enumerate(centers):
        neighbors = centers[index - 1 : index] + centers[index + 1 : index + 2]
        center_x, center_y = _snap_to_printed_circle(
            gray, x, anchor_y, radius=TALLY_RADIUS, neighbors=neighbors
        )
        counted.append(
            _circle_counted(image, gray, center_x, center_y, threshold=threshold)
        )
    return counted


def _draw_ring(canvas: np.ndarray, x: int, y: int, radius: int, counted: bool) -> None:
    scale = 2
    cv2.circle(
        canvas,
        (x * scale, y * scale),
        radius * scale,
        _COUNTED_COLOR if counted else _EMPTY_COLOR,
        2,
    )


def _split_dose(value: str | None) -> tuple[str, str]:
    """Tens digit and units digit. A one-digit dose leaves the tens cell blank."""
    if not value:
        return "", ""
    if len(value) == 1:
        return "", value
    return value[0], value[1]


def _expected_digits(doses: dict[str, str | None]) -> list[str]:
    """One expected digit per cell, in the same order as ``_dose_boxes``."""
    cells: dict[str, tuple[str, str]] = {}
    digits: list[str] = []
    for label, _box in _dose_boxes():
        if label not in cells:
            cells[label] = _split_dose(doses.get(label))
            digits.append(cells[label][0])
        else:
            digits.append(cells[label][1])
    return digits


def _dose_boxes() -> list[tuple[str, tuple[int, int, int, int]]]:
    """One box per digit cell, in the same order the section H reader uses."""
    left = [name for _element, name in INVENTORY[:4]]
    right = [name for _element, name in INVENTORY[4:]]
    roles = ("Issued", "Issued", "Returned", "Returned")
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for row_index, (y1, y2) in enumerate(H_ROW_Y):
        for column, vaccine in ((0, left[row_index]), (1, right[row_index])):
            cells = H_DIGIT_X[column * 4 : column * 4 + 4]
            for (x1, x2), role in zip(cells, roles):
                boxes.append((f"{vaccine} | {role}", (x1, y1, x2, y2)))
    return boxes


def _draw_corner_text(
    canvas: np.ndarray,
    origin: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
) -> None:
    if not text:
        return
    for thickness, shade in ((3, (255, 255, 255)), (2, color)):
        cv2.putText(
            canvas,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            shade,
            thickness,
            cv2.LINE_AA,
        )


def _draw_dose_box(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    read: str,
    expected: str | None,
) -> None:
    """Green when the MNIST digit matches the expected digit, red otherwise.

    The read sits in the top-left corner and the expected digit in the top-right.
    With no ground truth (``expected`` is ``None``) the box and the read are blue.
    """
    scale = 2
    x1, y1, x2, y2 = (value * scale for value in box)
    if expected is None:
        color = _READ_COLOR
    else:
        color = _COUNTED_COLOR if read == expected else _EMPTY_COLOR
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    _draw_corner_text(canvas, (x1 + 4, y1 + 18), read, color)
    if not expected:
        return
    width = cv2.getTextSize(expected, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0]
    _draw_corner_text(canvas, (x2 - width - 4, y1 + 18), expected, color)


def render_circle_debug(
    image_bytes: bytes,
    section: str,
    *,
    doses: dict[str, str | None] | None = None,
) -> np.ndarray:
    """Warped photo with the marks this parser uses drawn on top.

    Tallies get a green ring on each counted circle and a red ring on the rest.
    Section H gets a box on each digit cell. The box is green when the MNIST
    digit matches the expected digit and red when it does not. The read is in
    the top-left corner and the expected digit is in the top-right. ``doses``
    maps each Issued or Returned label to its ground-truth string. Without
    ``doses`` every box is blue and shows only the read.
    """
    section_name = RI_SCHEMA.canonical_name(section)
    letter = section_name.split(" - ", 1)[0]
    if letter not in RI_CANON:
        known = ", ".join(RI_CANON)
        raise OpenCVError(
            f"Unsupported RI section {section!r}; the local processor supports {known}"
        )
    image = _warp_section(_decode(image_bytes), letter)
    width, height = RI_CANON[letter]
    canvas = cv2.resize(
        image,
        (width * 2, height * 2),
        interpolation=cv2.INTER_AREA if letter == "H" else cv2.INTER_CUBIC,
    )
    if letter == "H":
        boxes = _dose_boxes()
        expected: list[str | None] = (
            list(_expected_digits(doses)) if doses is not None else [None] * len(boxes)
        )
        for (_name, (x1, y1, x2, y2)), digit in zip(boxes, expected):
            read = read_mnist_digit(image, _digit_box(x1, y1, x2, y2)) or ""
            _draw_dose_box(canvas, (x1, y1, x2, y2), read, digit)
        return canvas
    for xs, y in _tally_lines(letter):
        for x, counted in zip(xs, _line_counted(image, xs, y)):
            _draw_ring(canvas, x, y, TALLY_RING, counted)
    return canvas


def write_circle_debug(
    image_bytes: bytes,
    section: str,
    dest: Path,
    *,
    doses: dict[str, str | None] | None = None,
) -> Path:
    """Write one debug overlay and return its path."""
    canvas = render_circle_debug(image_bytes, section, doses=doses)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), canvas):
        raise OpenCVError(f"Could not write circle debug image to {dest}")
    return dest


def parse_ri_image(
    image_bytes: bytes,
    section: str,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Convert one RI section photo into the shared evaluation payload.

    Section A is not processed. Section H classifies each digit cell with the
    MNIST model in ``ri_mnist.py``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise OpenCVError("Bubble threshold must be between 0 and 1")
    section_name = RI_SCHEMA.canonical_name(section)
    letter = section_name.split(" - ", 1)[0]
    if letter not in RI_CANON:
        known = ", ".join(RI_CANON)
        raise OpenCVError(
            f"Unsupported RI section {section!r}; the local processor supports {known}"
        )
    image = _warp_section(_decode(image_bytes), letter)
    if letter == "H":
        return _parse_section_h(image)
    return _parse_tally(image, letter, threshold=threshold)
