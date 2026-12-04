"""Read one handwritten digit from a section H cell.

The ink is taken from the warped photo at close to the photo's own resolution,
then laid out the way MNIST images are. Google's pretrained MNIST model
classifies it. A cell without ink stays empty, so the shaded background is not
sent to the model.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODEL_PATH = Path(__file__).with_name("mnist.tflite")
# MNIST layout: the digit fits a 20 px box, and its center of mass sits at the
# center of a 28 px square.
_MNIST = 28
_FIT = 20

# Sizes below are pixels of the section H warp, where a cell is about 190 px wide.
# Enough blur to hide the printed shading dots. Pen strokes are wider than them.
_HALFTONE_SIGMA = 2.6
# Median window for the local paper level. Wider than any stroke.
_PAPER_WINDOW = 101
# How much darker than the paper the ink must be, as a share of the paper level,
# so a dim photo is read like a bright one. On the ten real sheets the faintest
# written digit reaches 0.42, and blank cells stay under 0.17.
_MIN_INK = 0.26
# Ink is followed outward from its strong core down to the weaker stroke edge.
_STRONG_SHARE = 0.45
_WEAK_SHARE = 0.55
_MIN_WEAK = 0.07
_MIN_STRONG_PIXELS = 20
_MIN_PIECE_AREA = 120
# A piece this thin on the crop edge is a leftover printed line.
_RULE_WIDTH = 12
# A stroke can break into pieces. Keep every piece that is not a speck.
_MIN_PIECE_SHARE = 0.06
_MIN_DIGIT_HEIGHT = 40

_interpreter: Interpreter | None = None
# One interpreter serves every thread, but LiteRT allows one caller at a time:
# a second thread inside invoke() raises "There is at least 1 reference to
# internal data in the interpreter". Loading the model and each classification
# hold this lock. The ink extraction before it still runs in parallel.
_interpreter_lock = threading.Lock()


def _ink_contrast(cell: np.ndarray) -> np.ndarray:
    """How much darker each pixel is than the paper around it, from 0 to 1."""
    darkest = cell.min(axis=2).astype(np.float32)
    smooth = cv2.GaussianBlur(darkest, (0, 0), _HALFTONE_SIGMA)
    paper = cv2.medianBlur(smooth.astype(np.uint8), _PAPER_WINDOW)
    paper = np.maximum(paper.astype(np.float32), 1)
    return np.clip(1 - smooth / paper, 0, 1)


def _stroke(cell: np.ndarray) -> np.ndarray | None:
    """Ink of the handwritten digit, or None when the cell is blank."""
    if cell.size == 0:
        return None
    contrast = _ink_contrast(cell)
    peak = float(np.percentile(contrast, 99.5))
    if peak < _MIN_INK:
        return None
    strong = max(_MIN_INK, _STRONG_SHARE * peak)
    weak = max(_WEAK_SHARE * strong, _MIN_WEAK)
    height, width = contrast.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (contrast > weak).astype(np.uint8), 8
    )
    pieces: list[tuple[int, int]] = []
    for index in range(1, count):
        x, y, piece_width, piece_height, area = (
            int(stats[index, column]) for column in range(5)
        )
        if area < _MIN_PIECE_AREA:
            continue
        if int((contrast[labels == index] > strong).sum()) < _MIN_STRONG_PIXELS:
            continue
        on_edge = (
            x <= 1 or y <= 1 or x + piece_width >= width - 1 or y + piece_height >= height - 1
        )
        if on_edge and min(piece_width, piece_height) < _RULE_WIDTH:
            continue
        pieces.append((area, index))
    if not pieces:
        return None
    largest = max(pieces)[0]
    kept = [index for area, index in pieces if area >= _MIN_PIECE_SHARE * largest]
    ink = np.where(np.isin(labels, kept), contrast, 0).astype(np.float32)
    rows = np.where(ink.any(axis=1))[0]
    if int(rows[-1] - rows[0]) < _MIN_DIGIT_HEIGHT:
        return None
    return ink


def _mnist_layout(ink: np.ndarray) -> np.ndarray:
    """White digit on black, scaled and placed the way MNIST images are."""
    rows, columns = np.where(ink > 0)
    glyph = ink[int(rows.min()) : int(rows.max()) + 1, int(columns.min()) : int(columns.max()) + 1]
    glyph = np.clip(glyph / np.percentile(glyph[glyph > 0], 70), 0, 1)
    height, width = glyph.shape
    scale = _FIT / max(height, width)
    fitted_width = max(1, int(round(width * scale)))
    fitted_height = max(1, int(round(height * scale)))
    small = cv2.resize(glyph, (fitted_width, fitted_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((_MNIST, _MNIST), np.float32)
    top = (_MNIST - fitted_height) // 2
    left = (_MNIST - fitted_width) // 2
    canvas[top : top + fitted_height, left : left + fitted_width] = small
    moments = cv2.moments(canvas)
    middle = (_MNIST - 1) / 2
    shift = np.float32(
        [
            [1, 0, middle - moments["m10"] / moments["m00"]],
            [0, 1, middle - moments["m01"] / moments["m00"]],
        ]
    )
    canvas = cv2.warpAffine(canvas, shift, (_MNIST, _MNIST))
    return canvas / canvas.max()


def _model_input(canvas: np.ndarray, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Match the loaded model's rank and channel count."""
    image: np.ndarray = canvas
    if len(shape) == 4 and int(shape[-1]) == 3:
        image = np.stack((canvas, canvas, canvas), axis=-1)
    elif len(shape) == 4 and int(shape[-1]) == 1:
        image = canvas[..., None]
    return np.expand_dims(image, 0).astype(dtype)


def _load_interpreter() -> Interpreter:
    """The shared interpreter. Call it with ``_interpreter_lock`` held."""
    global _interpreter
    if _interpreter is None:
        _interpreter = Interpreter(model_path=str(MODEL_PATH))
        _interpreter.allocate_tensors()
    return _interpreter


def read_mnist_digit(image: np.ndarray, box: tuple[int, int, int, int]) -> str | None:
    """Classify one digit cell with the MNIST model.

    A cell without a stroke contributes no digit, so a shaded blank is not
    sent to the model. Safe to call from several threads.
    """
    x1, y1, x2, y2 = box
    ink = _stroke(image[y1:y2, x1:x2])
    if ink is None:
        return None
    canvas = _mnist_layout(ink)
    with _interpreter_lock:
        interpreter = _load_interpreter()
        details = interpreter.get_input_details()[0]
        shape = tuple(int(value) for value in details["shape"])
        interpreter.set_tensor(details["index"], _model_input(canvas, shape, details["dtype"]))
        interpreter.invoke()
        scores = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]
        digit = int(np.argmax(scores))
    return str(digit)
