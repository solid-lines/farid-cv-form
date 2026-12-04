"""Read RI section photos with OpenCV: JSON, DHIS2 payloads, scores and images.

Everything runs on this machine. Everything about one sample goes in that
sample's folder:

    results/ri/<UTC stamp>/
      Sample-1/Sample-1-B.json             one per photo
      Sample-1/Sample-1-B-processed.png    one per photo, when asked
      Sample-1/Sample-1.dataValueSet.json  one per sample
      metrics.csv                          when scoring
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from dhis2.ri_payloads import PayloadHeader, write_sample_payloads
from evaluations.ground_truth import build_real_ground_truth, expected_output, load_ground_truth
from evaluations.samples import expected_json_path
from evaluations.scoring import compare_field_f1, compare_ganted, compare_to_ground_truth
from form.payload import dumps_payload, empty_payload, to_canonical_payload
from form.ri import RI_SCHEMA
from logging_setup import setup_logging
from processors.opencv_helpers import DEFAULT_SAMPLE_RATIO_THRESHOLD, OpenCVError
from processors.opencv_ri import parse_ri_image, write_circle_debug

logger = setup_logging(__name__)

# A run writes under RESULTS_DIR / "ri" / <UTC stamp>. Tests point it elsewhere.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
METRIC_CSV_COLUMNS = (
    "photo",
    "sample",
    "section",
    "accuracy",
    "field_f1",
    "ganted",
)


@dataclass(frozen=True)
class OfflineRun:
    """What one run wrote, and the scores when it scored."""

    run_dir: Path
    paths: list[Path]
    metric_rows: list[dict[str, str]]
    failed: int = 0


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_dir(stamp: str) -> Path:
    return RESULTS_DIR / "ri" / stamp


def sample_dir_name(stem: str) -> str:
    """Folder for one photo, such as ``Sample-1`` from ``Sample-1-B``."""
    sample, _, letter = stem.rpartition("-")
    if sample and len(letter) == 1 and letter.isalpha():
        return sample
    return stem


def section_json_path(image_path: Path, stamp: str) -> Path:
    """``results/ri/<stamp>/<sample>/<photo stem>.json``."""
    stem = image_path.stem
    if not stem or stem in {".", ".."}:
        stem = "item"
    return run_dir(stamp) / sample_dir_name(stem) / f"{stem}.json"


def debugging_image_path(image_path: Path, stamp: str) -> Path:
    """``results/ri/<stamp>/<sample>/<photo stem>-processed.png``."""
    return (
        run_dir(stamp)
        / sample_dir_name(image_path.stem)
        / f"{image_path.stem}-processed.png"
    )


def metrics_csv_path(stamp: str) -> Path:
    return run_dir(stamp) / "metrics.csv"


def write_extraction_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one canonical payload as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_metrics_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write one row per scored photo. An empty run still writes the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METRIC_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Metrics CSV: %s", path)


def section_letter(section_name: str) -> str:
    return section_name.split(" - ", 1)[0]


def read_photo(section_name: str, image_path: Path, *, keep_unread: bool) -> dict[str, Any]:
    """The canonical payload of one photo.

    When OpenCV cannot read the photo, for example because its corner squares
    are not found, ``keep_unread`` decides what happens. ``False`` raises
    ``OpenCVError``, so no JSON is written and the photo is never mistaken for a
    blank sheet. ``True`` logs a warning and returns the all-empty payload, so
    in a scored run the photo counts against the scores instead of dropping out
    of them.
    """
    image_bytes = image_path.read_bytes()
    try:
        raw = parse_ri_image(
            image_bytes, section_name, threshold=DEFAULT_SAMPLE_RATIO_THRESHOLD
        )
        return to_canonical_payload(section_name, raw, RI_SCHEMA)
    except Exception as exc:
        if not keep_unread:
            raise OpenCVError(str(exc)) from exc
        logger.warning(
            "OpenCV could not read %s: %s. It is scored as empty.", image_path.name, exc
        )
        return empty_payload(section_name, RI_SCHEMA)


def score_photo(payload: dict[str, Any], expected: Any, image_path: Path) -> dict[str, str]:
    """accuracy, field_f1 and ganted of one payload, as ``metrics.csv`` cells.

    A score that fails is logged and left blank.
    """
    output = dumps_payload(payload)
    scorers: dict[str, Callable[[], float]] = {
        "accuracy": lambda: float(
            compare_to_ground_truth(model_output=output, ground_truth=expected)["accuracy"]
        ),
        "field_f1": lambda: float(
            compare_field_f1(model_output=output, ground_truth=expected)["value"]
        ),
        "ganted": lambda: float(
            compare_ganted(model_output=output, ground_truth=expected)["value"]
        ),
    }
    cells: dict[str, str] = {}
    for name, scorer in scorers.items():
        try:
            cells[name] = str(scorer())
        except Exception as exc:
            logger.warning("%s failed on %s: %s", name, image_path.name, exc)
            cells[name] = ""
    return cells


def metric_row(section_name: str, image_path: Path, scores: dict[str, str]) -> dict[str, str]:
    row = {
        "photo": image_path.name,
        "sample": sample_dir_name(image_path.stem),
        "section": section_name,
        "accuracy": scores.get("accuracy", ""),
        "field_f1": scores.get("field_f1", ""),
        "ganted": scores.get("ganted", ""),
    }
    logger.info(
        "%s: accuracy=%s, field_f1=%s, ganted=%s",
        image_path.name,
        row["accuracy"] or "n/a",
        row["field_f1"] or "n/a",
        row["ganted"] or "n/a",
    )
    return row


def section_h_doses(image_path: Path) -> dict[str, str | None]:
    """Expected Issued and Returned doses for one section H photo."""
    path = expected_json_path(image_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OpenCVError(f"No ground truth for {image_path.name}: {exc}") from exc
    return {field["label"]: field["value"] for field in payload["fields"]}


def write_debugging_images(
    photos: Sequence[tuple[str, Path]], stamp: str, *, compare: bool
) -> None:
    """One debugging image per photo: the warped photo with the reads drawn on it.

    A photo the parser refuses, such as one whose corner squares are not found,
    gets no image. It is named in the log and the other photos still get theirs.
    With ``compare``, a section H box is green when the MNIST digit matches the
    expected digit and red when it does not. Without it the boxes are blue and
    show only the read.
    """
    for section_name, image_path in photos:
        letter = section_letter(section_name)
        try:
            doses = section_h_doses(image_path) if compare and letter == "H" else None
            dest = write_circle_debug(
                image_path.read_bytes(),
                letter,
                debugging_image_path(image_path, stamp),
                doses=doses,
            )
        except OpenCVError as exc:
            logger.warning("No debug image for %s: %s", image_path, exc)
            continue
        logger.info("Debug image: %s", dest)


def write_sample_outputs(writer: Callable[[Path], list[Any]], output_root: Path) -> None:
    """Write the per-sample DHIS2 payloads, and log them.

    A failure is logged and does not stop the run: the section files are
    already saved.
    """
    try:
        written = writer(output_root)
    except (OSError, ValueError) as exc:
        logger.warning("No per-sample payloads under %s: %s", output_root, exc)
        return
    for item in written:
        logger.info(
            "DHIS2 payload: %s (%s values, period %s, org unit %s, "
            "attributeOptionCombo %s)",
            item.path,
            item.values,
            item.period,
            item.org_unit,
            item.attribute_option_combo or "left out",
        )
        for warning in item.warnings:
            logger.warning("  %s: %s", item.path.name, warning)


def run(
    photos: Sequence[tuple[str, Path]],
    *,
    stamp: str | None = None,
    evaluate: bool = False,
    exports: Sequence[Path] = (),
    payload_header: PayloadHeader | None = None,
    debugging_images: bool = False,
    max_workers: int = 2,
) -> OfflineRun:
    """Read every photo and write its JSON, then the payloads, scores and images.

    ``photos`` pairs each photo with its section name. With ``evaluate`` the
    expected JSON is first built from ``exports`` (DHIS2 ``dataValues`` files,
    one per sample), and each photo is scored against it. A photo that fails is
    logged and the others go on.
    """
    stamp = stamp or utc_stamp()
    photos = list(photos)
    if evaluate:
        lines = build_real_ground_truth(exports=tuple(exports) or None)
        if lines:
            logger.info("Writing real-sample ground truth…")
            for line in lines:
                logger.info("  %s", line)

    if evaluate:
        logger.info("Local run: scored on this machine, nothing is sent anywhere")
    else:
        logger.info("Extraction only: no scoring, nothing is sent anywhere")
    logger.info("Photos to read (%d):", len(photos))
    for name, path in photos:
        logger.info("  - %s: %s", name, path)

    if debugging_images:
        write_debugging_images(photos, stamp, compare=evaluate)

    written: list[tuple[int, Path]] = []
    scored: list[tuple[int, dict[str, str]]] = []
    failed = 0

    def read_one(index: int, section_name: str, image_path: Path) -> None:
        payload = read_photo(section_name, image_path, keep_unread=evaluate)
        path = section_json_path(image_path, stamp)
        write_extraction_json(path, payload)
        written.append((index, path))
        if not evaluate:
            return
        ground_truth = load_ground_truth(image_path)
        if ground_truth is None:
            logger.warning("No ground truth for %s, so it is not scored", image_path)
            return
        scores = score_photo(payload, expected_output(ground_truth), image_path)
        scored.append((index, metric_row(section_name, image_path, scores)))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(read_one, index, section_name, image_path): image_path
            for index, (section_name, image_path) in enumerate(photos)
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failed += 1
                logger.warning("No JSON for %s: %s", futures[future], exc)

    paths = [path for _index, path in sorted(written)]
    if paths:
        logger.info("Wrote extraction JSON under %s", run_dir(stamp))
        write_sample_outputs(
            lambda root: write_sample_payloads(root, payload_header),
            run_dir(stamp),
        )

    rows: list[dict[str, str]] = []
    if evaluate:
        # In the order the photos were given.
        rows = [row for _index, row in sorted(scored, key=lambda pair: pair[0])]
        write_metrics_csv(metrics_csv_path(stamp), rows)

    summary = f"{len(paths)} JSON files written"
    if evaluate:
        summary += f", {len(rows)} photos scored"
    if failed:
        plural = "" if failed == 1 else "s"
        summary += f", {failed} photo{plural} failed (see the warnings above)"
    logger.info("Extraction complete: %s", summary)
    return OfflineRun(run_dir=run_dir(stamp), paths=paths, metric_rows=rows, failed=failed)
