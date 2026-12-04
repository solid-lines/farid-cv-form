"""OpenCV helpers used by the RI section reader.

Corner-square detection, the four-point warp onto the RI canvas, and the
dark, blue and pencil tests for one circle.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DEFAULT_SAMPLE_RATIO_THRESHOLD = 0.5
# Mean(B - R) inside this disk separates blue ballpoint from the printed ring.
BLUE_MARK_RADIUS = 5
# Pencil is a mass of mid-gray, darker than the surrounding paper and lighter
# than the printed ring. The 40th percentile skips both white paper and a
# near-black ring that only clips the sample disk.
PENCIL_P40_MIN = 60
PENCIL_P40_MAX = 115
PENCIL_DROP_MIN = 60
PENCIL_BAND_MIN = 70
PENCIL_BAND_MAX = 150
PENCIL_BAND_MIN_FRACTION = 0.12


class OpenCVError(RuntimeError):
    """Raised when a local computer-vision extraction cannot be completed."""


def _detect_inner_fiducials(image: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
    component_count, _, stats, centroids = cv2.connectedComponentsWithStats(
        binary, 8
    )
    height, width = gray.shape[:2]
    # 2.2% rather than 2.5%: on a 3024px photo the corner marks are about 75px,
    # and Sample 5's top-left square is 72px because the sheet sits slightly
    # smaller in the frame. Scaling the photo up does not help, because this
    # cutoff grows with the frame.
    min_side = max(8, int(min(width, height) * 0.022))
    max_side = max(45, int(min(width, height) * 0.09))
    candidates: list[tuple[float, float]] = []

    for index in range(1, component_count):
        _, _, component_width, component_height, area = stats[index]
        if not (
            min_side <= component_width <= max_side
            and min_side <= component_height <= max_side
        ):
            continue
        ratio = component_width / float(component_height or 1)
        density = area / float(component_width * component_height or 1)
        # 0.58 keeps a lightly printed corner square, such as Sample 1
        # section C's bottom-left mark. Below that, filled tally bubbles
        # start winning the corner search.
        if 0.72 <= ratio <= 1.38 and density >= 0.58:
            center_x, center_y = centroids[index]
            candidates.append((float(center_x), float(center_y)))

    if len(candidates) < 4:
        return None

    chosen: list[tuple[float, float]] = []
    used: set[int] = set()
    for target_x, target_y in ((0, 0), (width, 0), (0, height), (width, height)):
        ranked = sorted(
            enumerate(candidates),
            key=lambda candidate: (candidate[1][0] - target_x) ** 2
            + (candidate[1][1] - target_y) ** 2,
        )
        for index, candidate in ranked:
            if index not in used:
                used.add(index)
                chosen.append(candidate)
                break

    return np.float32(chosen) if len(chosen) == 4 else None


def _normalize_image(
    image: np.ndarray,
    *,
    size: tuple[int, int],
    targets: np.ndarray,
    source_points: np.ndarray,
) -> np.ndarray:
    """Warp the four corner squares at ``source_points`` onto ``targets``."""
    width, height = size
    transform = cv2.getPerspectiveTransform(source_points, targets)
    return cv2.warpPerspective(
        image, transform, (width, height), borderValue=(255, 255, 255)
    )


def _dark_ratio_at(
    image: np.ndarray,
    x: int,
    y: int,
    *,
    radius: int = 7,
    black_threshold: int = 90,
) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(mask, (int(x), int(y)), int(radius), 255, -1)
    dark = (gray < black_threshold).astype("uint8") * 255
    area = cv2.countNonZero(mask)
    if area == 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(dark, dark, mask=mask)) / float(area)


def _blue_excess_at(
    image: np.ndarray,
    x: int,
    y: int,
    *,
    radius: int = BLUE_MARK_RADIUS,
) -> float:
    """Mean blue-minus-red inside a disk. Printed black and empty rings stay near 0."""
    height, width = image.shape[:2]
    center_x = int(x)
    center_y = int(y)
    x0 = max(0, center_x - radius)
    x1 = min(width, center_x + radius + 1)
    y0 = max(0, center_y - radius)
    y1 = min(height, center_y + radius + 1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    mask = (xx - (center_x - x0)) ** 2 + (yy - (center_y - y0)) ** 2 <= radius ** 2
    pixels = patch[mask]
    if pixels.size == 0:
        return 0.0
    blue = pixels[:, 0].astype(np.int16)
    red = pixels[:, 2].astype(np.int16)
    return float(blue.mean() - red.mean())


def _disk_pixels(gray: np.ndarray, x: int, y: int, radius: int) -> np.ndarray:
    height, width = gray.shape[:2]
    center_x = int(x)
    center_y = int(y)
    x0 = max(0, center_x - radius)
    x1 = min(width, center_x + radius + 1)
    y0 = max(0, center_y - radius)
    y1 = min(height, center_y + radius + 1)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return patch.reshape(-1)
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    mask = (xx - (center_x - x0)) ** 2 + (yy - (center_y - y0)) ** 2 <= radius ** 2
    return patch[mask]


def _pencil_mark_at(gray: np.ndarray, x: int, y: int, *, radius: int) -> bool:
    """True when the disk holds pencil gray rather than a printed ring or blank paper."""
    pixels = _disk_pixels(gray, x, y, radius)
    if pixels.size == 0:
        return False
    p40 = float(np.percentile(pixels, 40))
    if not PENCIL_P40_MIN <= p40 < PENCIL_P40_MAX:
        return False
    paper = _disk_pixels(gray, x, y, radius + 10)
    if paper.size == 0:
        return False
    if float(np.percentile(paper, 85)) - p40 < PENCIL_DROP_MIN:
        return False
    band = float(((pixels >= PENCIL_BAND_MIN) & (pixels < PENCIL_BAND_MAX)).mean())
    return band >= PENCIL_BAND_MIN_FRACTION


def _interior_is_ink(gray: np.ndarray, x: int, y: int) -> bool:
    """True when the middle of the disk is ink, not the printed ring or the gap."""
    height, width = gray.shape
    if not (3 <= x < width - 3 and 3 <= y < height - 3):
        return False
    patch = gray[y - 3 : y + 4, x - 3 : x + 4]
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    interior = (xx - 3) ** 2 + (yy - 3) ** 2 <= 9
    pixels = patch[interior]
    return bool(pixels.size) and float(pixels.mean()) < 80.0


def _snap_to_printed_circle(
    gray: np.ndarray,
    x: int,
    y: int,
    *,
    radius: int,
    neighbors: list[tuple[int, int]],
) -> tuple[int, int]:
    """Move a missed template point a few pixels right, onto its own ink.

    On the real photos the printed circle sits just to the right of the template
    point, so the sample disk lands in the gap. Three pixels is enough to reach
    that ink and stays well short of the next circle, whose center is at least
    27 pixels away on the RI grid.
    """
    own_x = int(x)
    own_y = int(y)
    if _interior_is_ink(gray, own_x, own_y):
        return own_x, own_y
    covered = _disk_pixels(gray, own_x, own_y, radius)
    if covered.size == 0:
        return own_x, own_y
    # Only a disk that is already almost half ink is sitting in the gap beside
    # its own mark. Emptier disks are the printed ring of a blank circle.
    dark_fraction = float((covered < 110).mean())
    if not 0.40 <= dark_fraction < 0.50:
        return own_x, own_y
    room = min(3, radius)
    next_x = min(
        (other_x for other_x, _other_y in neighbors if other_x > own_x),
        default=None,
    )
    for dy in (0, -1, 1):
        for dx in range(1, room + 1):
            candidate_x = own_x + dx
            candidate_y = own_y + dy
            if not _interior_is_ink(gray, candidate_x, candidate_y):
                continue
            if next_x is not None:
                gap = gray[own_y, candidate_x + 1 : candidate_x + 5]
                # The next few pixels have to lighten before the next circle.
                # A dark run here is that circle's ink, already sampled.
                if gap.size == 0 or int(gap.max()) < 90:
                    continue
            return candidate_x, candidate_y
    return own_x, own_y


def _field(label: str, value: Any) -> dict[str, Any]:
    if value is not None and not isinstance(value, str):
        value = str(value)
    return {"label": label, "value": value}
