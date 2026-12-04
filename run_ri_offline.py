"""RI offline run: read photos with the local OpenCV processor.

Everything runs on this machine, and nothing is sent anywhere. Each
--input-image is read by processors/opencv_ri.py (MNIST on section H) and
written as canonical JSON,
such as results/ri/<UTC stamp>/Sample-1/Sample-1-B.json. Photos named
Sample-<n>-<letter>.jpg are also grouped into that sample's DHIS2 payload,
Sample-1.dataValueSet.json, with --dhis-period, --dhis-org-unit and
--dhis-dataset-aoc.

The processor does not detect the section. It needs the letter to pick that
section's template (size, corner squares, circle and cell positions), so the
letter comes from the file name (Sample-1-B.jpg is section B). --section-type
sets it for photos named differently. Section A is not processed.

--evaluation true also scores the photos on this machine against
--ground-truth: one DHIS2 dataValues export per sample, inside that sample's
photo folder. Every input image must be in one of those folders. The scores go
to results/ri/<UTC stamp>/metrics.csv.

The command exits with status 1 when a photo could not be read.

Usage:
  pipenv run python run_ri_offline.py --input-image data/ri/real/Sample*/Sample-*-[B-H].jpg

README.md has more examples; docs/technical-reference.md explains every option.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


def load_local_env() -> None:
    """Load the gitignored .env file without overriding shell variables.

    Only LOG_LEVEL and LOG_FILE are read from it, by logging_setup.py.
    """
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Logging reads LOG_LEVEL and LOG_FILE when the modules below are imported.
load_local_env()

import offline_runner  # noqa: E402
from dhis2.ri_payloads import PayloadHeader, add_payload_arguments  # noqa: E402
from form.ri import SECTION_NAMES  # noqa: E402
from logging_setup import setup_logging  # noqa: E402

logger = setup_logging(__name__)

# Sections the OpenCV processor reads. Section A is not processed.
READABLE_SECTIONS = tuple(letter for letter in SECTION_NAMES if letter != "A")
# Sample-1-B.jpg shows section B: the letter is the last part of the name.
_LETTER_IN_NAME = re.compile(r"-([A-Ha-h])$")
# Only these photos are grouped into a sample's DHIS2 payload.
_SAMPLE_PHOTO = re.compile(r"Sample-\d+-[A-H]")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class OfflineOptions:
    """What one offline command was asked to do."""

    photos: tuple[tuple[str, Path], ...]
    generate_debugging_image: bool
    payload_header: PayloadHeader
    evaluation: bool
    ground_truth: tuple[Path, ...]


def parse_bool(text: str) -> bool:
    """``true``/``false`` (also yes/no and 1/0, in any case) for --evaluation."""
    value = text.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def check_evaluation_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[Path, ...]:
    """Check --evaluation and --ground-truth and return the exports to score with."""
    ground_truth = tuple(args.ground_truth)
    if not args.evaluation:
        if ground_truth:
            parser.error("--ground-truth only applies with --evaluation true")
        return ()
    if not ground_truth:
        parser.error("--evaluation true needs --ground-truth")
    missing = [str(path) for path in ground_truth if not path.is_file()]
    if missing:
        parser.error(f"--ground-truth file not found: {', '.join(missing)}")
    folders: dict[Path, Path] = {}
    for path in ground_truth:
        resolved = path.resolve()
        earlier = folders.setdefault(resolved.parent, resolved)
        if earlier != resolved:
            parser.error(
                f"--ground-truth has two files for {resolved.parent.name}: "
                f"{earlier.name} and {resolved.name}"
            )
    return ground_truth


def section_from_name(image_path: Path) -> str | None:
    """The section letter in a photo name such as ``Sample-1-B.jpg``, if any."""
    match = _LETTER_IN_NAME.search(image_path.stem)
    return match.group(1).upper() if match else None


def section_type_arg(text: str) -> str:
    """A section letter the processor reads, B to H, in any case."""
    letter = text.strip().upper()
    if letter == "A":
        raise argparse.ArgumentTypeError("section A is not processed")
    if letter not in READABLE_SECTIONS:
        raise argparse.ArgumentTypeError(
            f"expected one of {', '.join(READABLE_SECTIONS)}, got {text!r}"
        )
    return letter


def resolve_photos(
    parser: argparse.ArgumentParser,
    images: list[Path],
    section_type: str | None,
) -> tuple[tuple[str, Path], ...]:
    """Pair every input image with the section it shows.

    A photo given twice, for example by two overlapping globs, is read once.
    Two different photos with the same file name are refused, because they
    would write the same JSON file.
    """
    photos: list[tuple[str, Path]] = []
    by_stem: dict[str, Path] = {}
    for image in images:
        if not image.is_file():
            parser.error(f"--input-image not found: {image}")
        resolved = image.resolve()
        earlier = by_stem.setdefault(image.stem, resolved)
        if earlier != resolved:
            parser.error(
                f"{earlier} and {resolved} have the same name, so they would "
                "write the same JSON file"
            )
        if any(path.resolve() == resolved for _name, path in photos):
            continue
        named = section_from_name(image)
        if section_type and named and named != section_type:
            # The wrong template aligns to the wrong squares and reads numbers
            # that are not on the sheet, so a mismatch stops the command.
            parser.error(
                f"{image.name} is named as section {named}, but --section-type "
                f"is {section_type}"
            )
        letter = section_type or named
        if letter is None:
            parser.error(
                f"cannot tell which section {image.name} shows: name it like "
                "Sample-1-B.jpg or pass --section-type"
            )
        if letter not in READABLE_SECTIONS:
            parser.error(f"{image.name} is section {letter}, which is not processed")
        photos.append((SECTION_NAMES[letter], image))
    return tuple(photos)


def parse_args(argv: list[str] | None = None) -> OfflineOptions:
    parser = argparse.ArgumentParser(
        description=(
            "Read RI section photos on this machine and write JSON and DHIS2 "
            "payloads. Nothing is sent anywhere. With --evaluation true, also "
            "score them."
        ),
        # Otherwise --section would be taken as --section-type.
        allow_abbrev=False,
    )
    parser.add_argument(
        "--input-image",
        nargs="+",
        type=Path,
        required=True,
        metavar="PHOTO",
        help=(
            "One or more section photos. The section letter comes from the "
            "name (Sample-1-B.jpg is section B) unless --section-type is given."
        ),
    )
    parser.add_argument(
        "--section-type",
        type=section_type_arg,
        default=None,
        metavar="LETTER",
        help=(
            "Section shown by every --input-image, B to H. Needed only when a "
            "file name does not end in -<letter>."
        ),
    )
    parser.add_argument(
        "--generate-debugging-image",
        action="store_true",
        help=(
            "Also write a debugging image for each photo, beside its JSON as "
            "<photo name>-processed.png: the warped photo with what the "
            "processor read drawn on it. Tallies get a green ring on every counted circle and a red "
            "ring on every empty one. Section H boxes are blue and show the "
            "MNIST read; with --evaluation true they are green where the read "
            "matches the expected digit and red where it does not."
        ),
    )
    parser.add_argument(
        "--evaluation",
        type=parse_bool,
        default=False,
        metavar="true|false",
        help=(
            "true: score the photos against --ground-truth on this machine and "
            "write metrics.csv. false (default): only read the photos and "
            "write the JSON files."
        ),
    )
    parser.add_argument(
        "--ground-truth",
        nargs="+",
        type=Path,
        default=[],
        metavar="DATAVALUES_JSON",
        help=(
            "Required with --evaluation true. One DHIS2 dataValues export per "
            "sample, inside that sample's photo folder, e.g. "
            "'data/ri/real/Sample 1/RI21-01_dataValues.json'. The expected "
            "JSON is built from these files. Every --input-image must be in "
            "one of their folders."
        ),
    )
    add_payload_arguments(parser)
    args = parser.parse_args(argv)

    ground_truth = check_evaluation_arguments(parser, args)
    photos = resolve_photos(parser, args.input_image, args.section_type)
    if ground_truth:
        folders = {path.resolve().parent for path in ground_truth}
        outside = [
            str(image) for _name, image in photos if image.resolve().parent not in folders
        ]
        if outside:
            parser.error(
                "--evaluation true scores only photos in the folders of the "
                f"--ground-truth exports; not in them: {', '.join(outside)}"
            )

    return OfflineOptions(
        photos=photos,
        generate_debugging_image=args.generate_debugging_image,
        payload_header=PayloadHeader.from_args(args),
        evaluation=args.evaluation,
        ground_truth=ground_truth,
    )


def main(argv: list[str] | None = None) -> int:
    options = parse_args(argv)
    for _name, image in options.photos:
        if not _SAMPLE_PHOTO.fullmatch(image.stem):
            logger.info(
                "No DHIS2 payload for %s: only photos named "
                "Sample-<n>-<letter>.jpg are grouped into a sample payload",
                image.name,
            )
    run = offline_runner.run(
        options.photos,
        evaluate=options.evaluation,
        exports=options.ground_truth,
        payload_header=options.payload_header,
        debugging_images=options.generate_debugging_image,
    )
    return 1 if run.failed else 0


if __name__ == "__main__":
    sys.exit(main())
