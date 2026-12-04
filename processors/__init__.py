"""Local, deterministic OpenCV reader for the RI tally sheet."""

from .opencv_helpers import OpenCVError
from .opencv_ri import parse_ri_image

__all__ = ["OpenCVError", "parse_ri_image"]
