# RI offline reader: technical reference

The reader takes photos of the FARID RI Smart Tally Sheet v2.1 (sections B–H) and reads them with OpenCV and a local MNIST model. It writes one canonical JSON file per photo and one DHIS2 payload per sample. Everything runs on this machine, and nothing is sent anywhere. With `--evaluation true` it also scores the photos.

This page describes how the code works inside. For setup, the commands and the tests, see the [README](../README.md).

## Contents

1. [Architecture](#1-architecture)
2. [Command line](#2-command-line)
3. [Which section a photo shows](#3-which-section-a-photo-shows)
4. [Reading one photo](#4-reading-one-photo)
5. [Outputs](#5-outputs)
6. [Scores (`--evaluation true`)](#6-scores---evaluation-true)
7. [Errors, logs and exit status](#7-errors-logs-and-exit-status)
8. [Concurrency, determinism and speed](#8-concurrency-determinism-and-speed)
9. [Dependencies and isolation](#9-dependencies-and-isolation)
10. [Current results](#10-current-results)
11. [Limitations](#11-limitations)
12. [Tests](#12-tests)

## 1. Architecture

`run_ri_offline.py` reads the command line and pairs each photo with its section. `offline_runner.run` does the rest: ground truth, debugging images, reading, payloads and scores.

```mermaid
flowchart TD
    MAIN["run_ri_offline.main(argv)"] --> ARGS["parse_args: photos, sections, exports"]
    ARGS --> RUN["offline_runner.run(photos, ...)"]
    RUN --> GT{"--evaluation true?"}
    GT -- yes --> BUILD["build_real_ground_truth: expected JSON from the exports"]
    GT -- no --> DEBUG
    BUILD --> DEBUG{"--generate-debugging-image?"}
    DEBUG -- yes --> IMAGES["write_debugging_images: one PNG per photo"]
    DEBUG -- no --> POOL
    IMAGES --> POOL["2 worker threads, one photo each"]
    POOL --> READ["read_photo: parse_ri_image, then to_canonical_payload"]
    READ --> JSON["write_extraction_json: Sample-N-X.json"]
    READ --> SCORE["score_photo (with --evaluation true)"]
    JSON --> DHIS2["write_sample_payloads: Sample-N.dataValueSet.json"]
    SCORE --> CSV["write_metrics_csv: metrics.csv"]
```

| Step | Code |
|---|---|
| Command line, photos and their sections | `run_ri_offline.py`: `parse_args`, `resolve_photos`, `section_from_name`, `check_evaluation_arguments`, `main` |
| The run: reading, payloads, scores, debugging images, file layout | `offline_runner.py`: `run`, `read_photo`, `score_photo`, `write_debugging_images`, `write_sample_outputs`, `section_json_path` |
| RI form: sections, labels | `form/ri.py`: `RI_SCHEMA`, `SECTION_NAMES`, `VACCINE_BANDS`, `INVENTORY` |
| Warp, tallies, section H cells | `processors/opencv_ri.py`: `parse_ri_image`, `_warp_section`, `_parse_tally`, `_parse_section_h`; shared helpers in `processors/opencv_helpers.py` |
| Handwritten digits | `processors/ri_mnist.py`: `read_mnist_digit`, model `processors/mnist.tflite` |
| Canonical JSON | `form/payload.py`: `to_canonical_payload` |
| DHIS2 payload | `dhis2/ri_payloads.py`: `write_sample_payloads`; rules in `dhis2/data_value_set.py`: `build_data_value_set` |
| Sample folders, photo pairing | `evaluations/samples.py`: `iter_sample_dirs`, `section_images`, `expected_json_path` |
| Ground truth from DHIS2 exports | `evaluations/ground_truth.py`: `build_real_ground_truth`, `load_ground_truth` |
| Score definitions | `evaluations/scoring.py` |
| Label map, rebuilt from the exports | `evaluations/label_map.py`: `label_map_document` |

The packages only import downward: `form/` imports nothing else, `processors/` imports `form/`, `dhis2/` imports nothing else, and `evaluations/` imports `form/` and `dhis2/`. Reading a photo and building its DHIS2 payload never touch `evaluations/`. Only `offline_runner.py` brings all four together.

## 2. Command line

| Option | Value | Default | Notes |
|---|---|---|---|
| `--input-image PHOTO [PHOTO ...]` | paths | required | Each must be an existing file. A shell glob works. |
| `--section-type LETTER` | `B`–`H`, any case | letter in the file name | Applies to every photo. See [section 3](#3-which-section-a-photo-shows). |
| `--generate-debugging-image` | flag | off | One debugging image (PNG) per photo. See [section 5.4](#54-debugging-images---generate-debugging-image). |
| `--evaluation` | `true` or `false` (also `yes`/`no`, `1`/`0`) | `false` | Score on this machine and write `metrics.csv`. |
| `--ground-truth EXPORT [EXPORT ...]` | DHIS2 `dataValues` JSON | none | Required with `--evaluation true` and refused without it. Each file must exist, at most one per sample folder, and every photo must be in the folder of one of them. |
| `--dhis-period` | `YYYYMMDD` or `YYYY-MM-DD` | today | Payload header. The data set's period type is Daily, so the period is the day. |
| `--dhis-org-unit` | UID | `u92mAysddAV` (16811-KISMAYO HOSPITAL) | Must be one of the data set's org units in `dhis2/metadata-RI.json`. MFL codes are refused. |
| `--dhis-dataset-aoc` | name or UID | `YH1rsq0AaX3` (Not filled) | Session type attribute option combo, written as its UID. |

The three `--dhis-` options only set the DHIS2 payload header. They come from `add_payload_arguments` in `dhis2/ri_payloads.py`, which `python -m dhis2.ri_payloads` also uses to write payloads for the section files of an earlier run.

The parser is built with `allow_abbrev=False`, so `--section B` is refused instead of being read as `--section-type B`. Unknown options are refused as unrecognized arguments.

`check_evaluation_arguments` checks `--evaluation` and `--ground-truth`. The folder rule for photos is checked in `parse_args`, before any photo is read.

The README's commands are examples of these options. Its "every option at once" command, on Sample 1's section H photo, writes these files:

```text
results/ri/<UTC stamp>/
  Sample-1/Sample-1-H.json
  Sample-1/Sample-1-H-processed.png      green and red boxes, because --evaluation is true
  Sample-1/Sample-1.dataValueSet.json    period 20261001, orgUnit qaifNR1cHub, attributeOptionCombo QW52jBXVOUb
  metrics.csv                            one row: Sample-1-H.jpg
```

## 3. Which section a photo shows

The processor can't work out the section. `parse_ri_image(image_bytes, section)` needs the letter to choose that section's template: canvas size, corner targets, and circle or cell positions. The canvas sizes alone can't tell the sections apart either, because C, D and E are almost the same:

| Section | Canvas (px) | Content |
|---|---|---|
| B | 608 × 387 | Children vaccinated, 3 age bands × boys/girls |
| C | 608 × 604 | Vaccinations 0–5m |
| D | 608 × 608 | Vaccinations 6–11m |
| E | 608 × 600 | Vaccinations 12–23m |
| F | 608 × 536 | Vaccinations 24–59m |
| G | 372 × 363 | Missed opportunities |
| H | 512 × 379, warped at 4× (2048 × 1516) | Vaccine doses, handwritten digits |

`resolve_photos` decides the letter for each photo:

1. **From the name.** `section_from_name` matches `-([A-Ha-h])$` against the file stem, so `Sample-1-B.jpg` and `scan-h.png` give `B` and `H`. A name like `IMG_0042.jpg` gives none.
2. **From `--section-type`.** When given, it is used for every photo. If a name carries a different letter, the command stops (`Sample-1-B.jpg is named as section B, but --section-type is C`). A wrong template still finds squares to align to, so it would produce numbers that aren't on the sheet rather than an error.
3. **Neither.** The command stops with `cannot tell which section … shows`.
4. **Section A** is refused, because it is not processed.

Duplicates: a photo given more than once, even by different paths to the same file, is read once. Two different files with the same file name are refused, because they would write the same JSON file.

## 4. Reading one photo

`read_photo` (`offline_runner.py`) reads the photo's bytes and calls `parse_ri_image(image_bytes, section, threshold=0.5)`.

### 4.1 Decode

`cv2.imdecode(…, IMREAD_COLOR)` gives a BGR image. If it fails, `OpenCVError("Image bytes could not be decoded")` is raised.

### 4.2 Find the four corner squares

`_section_quad` first calls `_detect_inner_fiducials` (`processors/opencv_helpers.py`):

- Gray image, binary threshold at 70 (dark pixels become foreground), 8-connected components.
- A component is a candidate square when each side is between 2.2% and 9% of the photo's short side (the lower limit is never below 8 px and the upper limit never below 45 px), its width/height ratio is 0.72–1.38, and it fills at least 58% of its bounding box.
- With at least four candidates, the nearest unused candidate to each image corner is taken. The result is four centers: top-left, top-right, bottom-left, bottom-right.

`_rectangle_quad` is used when `_detect_inner_fiducials` finds no corners. It is also tried when the corners are skewed (left edge skew > 0.07 or top slope > 0.08 of the top span); if it then finds nothing, the skewed corners are kept. It works like this:

- It looks for squares 1.2%–8% of the short side (at least 14 px), with ratio 0.7–1.4 and fill ≥ 0.5.
- It pairs squares into horizontal edges spanning at least 32% of the width, level within 10% of the span, and of similar size.
- It combines two edges into a rectangle at least 28% of the height tall, with vertical sides aligned within 8% of the span, and keeps the largest.

With no quad at all, the photo is refused: `OpenCVError("Section X corner squares were not found")`. Reading the whole photo as the section would produce numbers that aren't on the sheet.

### 4.3 Warp

`_warp_section` maps the four centers to `RI_FIDUCIALS[letter]` with `cv2.getPerspectiveTransform` and `cv2.warpPerspective`, onto the `RI_CANON[letter]` canvas, with a white border. Section H is warped at 4× (`H_SCALE`). In the photos a digit cell is about 218 px wide, and at the template's 55 px pen strokes break up.

### 4.4 Tallies, sections B–G

Each section has fixed circle centers measured on the warped blank template:

- **Columns.** `BOYS_X` and `GIRLS_X` hold 10 circles each (B–F). `G_LEFT_X` and `G_RIGHT_X` hold 6 each (G).
- **Lines.** `TALLY_YS[letter]` gives the y of each circle line.
- **Cells.** `LINES_PER_CELL` groups lines into one cell: B 3, C–F 1, G 2.

A cell's value is the number of marked circles on its lines. Each circle center is processed as follows:

1. **Snap** (`_snap_to_printed_circle`). If the disk's middle isn't ink (mean gray of a 3 px disk ≥ 80) but 40–50% of the disk is dark (< 110), the center moves 1–3 px to the right (also ±1 px vertically) onto its own ink. The move is only accepted if the pixels before the next circle lighten again (max ≥ 90).
2. **Mark test** (`_circle_counted`, radius 6). The circle counts when any of these holds:
   - **Dark ratio:** at least `threshold` (0.5) of the disk is darker than 110.
   - **Blue excess:** mean blue minus mean red over a 5 px disk is ≥ 9.0. This catches pale blue pen fills.
   - **Pencil:** `_pencil_mark_at`. The 40th gray percentile is in [60, 115), the surrounding paper (radius + 10, 85th percentile) is at least 60 brighter, and at least 12% of the disk's pixels are in [70, 150).
   - **Nudge:** the center's blue excess is ≥ 5.0, and some disk within 8 px is both dark (≥ `threshold`) and blue (≥ 9.0). This catches strokes a few pixels off center.

Labels: B is `Children vaccinated | {Boys,Girls} | {0-11m,12-23m,24-59m}`. C–F are `{dose row} | {Boys,Girls}`, with dose rows from `VACCINE_BANDS` in `form/ri.py`. G holds the eight missed-opportunity reasons, read left then right on each row.

### 4.5 Doses, section H

Section H is 4 rows × 8 cells (`H_ROW_Y`, `H_DIGIT_X`). Each row holds tens and units for Issued, then for Returned, first for the left-column vaccine and then for the right one. The left column is BCG, Penta, OPV, IPV; the right column is MR, PCV, Rota, Td. Each box is moved 4 px inside its printed lines (`H_CELL_INSET`) and scaled by 4.

`read_mnist_digit` classifies one box:

1. **Ink contrast** (`_ink_contrast`). Take the darkest channel per pixel and blur it (Gaussian, σ 2.6) to hide the printed halftone shading. Estimate the local paper level with a 101 px median. Contrast is `1 − pixel / paper`, so a dim photo reads like a bright one.
2. **Blank test.** If the 99.5th percentile of contrast is below 0.26, the cell is blank. On the ten sheets, the faintest written digit reaches 0.42 and blank cells stay under 0.17.
3. **Stroke pieces** (`_stroke`). The thresholds are strong = max(0.26, 0.45 × peak) and weak = max(0.55 × strong, 0.07). Connected pieces above weak are kept when:
   - their area is at least 120 px,
   - they contain at least 20 strong pixels,
   - they are not thinner than 12 px on the crop edge (that would be a leftover printed line),
   - and they are at least 6% of the largest piece.

   Ink less than 40 px tall counts as blank.
4. **MNIST layout** (`_mnist_layout`). Crop to the ink and scale its intensity by its 70th percentile. Fit it in a 20 px box, place it in a black 28 × 28 square, shift its center of mass to the middle, and scale it to a maximum of 1.
5. **Classify.** A LiteRT `Interpreter` on `processors/mnist.tflite` runs the image, and the output's argmax is the digit. The interpreter is created once per process and shared between threads. Loading it and each classification hold a lock ([section 8](#8-concurrency-determinism-and-speed)).

A value is the tens digit joined to the units digit (`_join_digits`). A blank tens cell is left out, so a lone `5` is stored as `"5"`, and two blank cells give `null`.

### 4.6 Canonical payload

`parse_ri_image` returns `{"section": …, "fields": [{"label", "value"}]}`, with numbers already turned into strings. `to_canonical_payload(section, payload, RI_SCHEMA)` (`form/payload.py`) takes that dictionary and returns the payload that is written:

- the section name as in `RI_SCHEMA`, and the fields in schema order,
- labels matched after normalizing them (trimmed, `>=`/`<=` written as `≥`/`≤`, case-folded); a label not in the schema is dropped, and a repeated label keeps its first value,
- only `label` and `value` in each field,
- values as strings (`12.0` becomes `"12"`); `""`, `"null"`, `"none"`, `"n/a"`, lists and objects become `null`,
- every missing label filled with `null`.

When a photo can't be read during a scored run, `empty_payload(section, RI_SCHEMA)` gives the same shape with every value `null`.

| Section | B | C | D | E | F | G | H | Total |
|---|---|---|---|---|---|---|---|---|
| Fields | 6 | 30 | 30 | 30 | 26 | 8 | 16 | 146 |

## 5. Outputs

All paths are under `results/ri/<UTC stamp>/`, and the stamp is taken once per command. Everything about one sample goes in that sample's folder; only `metrics.csv`, which covers the whole run, sits beside them:

```text
results/ri/20261204T084614Z/
  Sample-1/Sample-1-B.json              one per photo
  Sample-1/Sample-1-B-processed.png     one per photo, with --generate-debugging-image
  Sample-1/Sample-1.dataValueSet.json   one per sample
  metrics.csv                           with --evaluation true
```

The sample folder is the file stem without its final `-<letter>` (`sample_dir_name`). For other names the folder is named after the stem, so `IMG_0042.jpg` writes `IMG_0042/IMG_0042.json`.

### 5.1 Section JSON

```json
{
  "section": "H - Vaccine doses",
  "fields": [
    {"label": "BCG | Issued", "value": "8"},
    {"label": "BCG | Returned", "value": "2"}
  ]
}
```

The example is shortened. A real file lists every label of the section in schema order. It is written with `indent=2`, `ensure_ascii=False` and a trailing newline.

### 5.2 DHIS2 payload

After all photos are read, `write_sample_payloads` walks the `Sample-<n>` folders and builds one `dataValueSet` from the `Sample-<n>-<letter>.json` files in each. Only photos named `Sample-<n>-<letter>.jpg` take part; for others, `main` logs `No DHIS2 payload for …`.

- **Header.** `dataSet` is `D8b6NdpAPFv`. `period`, `orgUnit` and `attributeOptionCombo` come from `--dhis-period`, `--dhis-org-unit` and `--dhis-dataset-aoc`, and are the same for every sample in a command, because section A is not read yet.
- **Cells.** Each label is mapped to a data element and category option combo through `dhis2/ri_label_map.json`. The map is built from the ten sample exports by `python -m evaluations.label_map`, and checked against `dhis2/metadata-RI.json` each time it is loaded.
- **Left out:** a cell that wasn't read (an empty value on import can delete a value DHIS2 already holds), a cell read as `0`, and a value that isn't a whole number (with a warning).
- **Compulsory cells.** The 16 section H cells are compulsory in the data set. A payload missing any of them gets a warning, because DHIS2 won't let the form be marked complete.
- **Failures** writing a payload are logged as a warning and never stop the command.

### 5.3 metrics.csv (with `--evaluation true`)

The file has one row per scored photo, in the order the photos were given:

| Column | Value |
|---|---|
| `photo` | The photo's file name, for example `Sample-1-B.jpg` |
| `sample` | Its sample folder in the run, for example `Sample-1` |
| `section` | The section name, for example `B - Children vaccinated` |
| `accuracy`, `field_f1`, `ganted` | The scores of [section 6](#6-scores---evaluation-true); empty when a score fails |

### 5.4 Debugging images (`--generate-debugging-image`)

Each debugging image is the warped photo at twice the canonical size, with what the processor read drawn on it:

- **Tallies:** a green ring on each counted circle and a red ring on each empty one.
- **Section H:** a box on every digit cell with the MNIST read in the top-left corner. Without `--evaluation` the boxes are blue. With it, they are green where the read matches the expected digit and red where it doesn't, and the expected digit is shown in the top-right.

The images are drawn in a separate pass before extraction, so with `--generate-debugging-image` each photo is decoded and warped twice. A photo that can't be aligned gets no debugging image, and `No debug image for …` is logged.

## 6. Scores (`--evaluation true`)

1. **Ground truth.** `build_real_ground_truth(exports=…)` writes `ground_truth/Sample-<n>-<letter>.expected.json` into each export's sample folder. That folder must hold all eight photos `Sample-<n>-A.jpg` … `Sample-<n>-H.jpg`. This is why every input photo must be in the folder of one of the exports. These files are part of the repository, and rebuilding them from the same exports doesn't change them. `python -m evaluations.ground_truth` rebuilds all ten samples' files on its own.
2. **Expected output.** For each photo, `load_ground_truth` (`evaluations/ground_truth.py`) reads `ground_truth/<photo stem>.expected.json` beside it, and `expected_output` keeps its section and each field's `label` and `value`. A photo with no such file isn't scored.
3. **Scores.** `score_photo` scores the photo's JSON text with the functions of `evaluations/scoring.py`:
   - `accuracy` (`compare_to_ground_truth`): the share of ground-truth labels whose value matches after normalization (trimmed, case-folded, `null`/`none`/`n/a` read as empty). Every label counts, including those whose expected value is empty.
   - `field_f1` (`compare_field_f1`): F1 over `(label, value)` pairs. A pair in both payloads is a true positive.
   - `ganted` (`compare_ganted`): 1 minus the greedy-aligned normalized tree-edit distance between the two payloads, rounded to 4 decimals.

   A score that raises is logged and left blank.
4. **Rows.** `metric_row` turns the scores into `metrics.csv` rows.

## 7. Errors, logs and exit status

| Situation | What happens | Exit |
|---|---|---|
| Invalid option or value, missing photo, unknown section | argparse error message, nothing is read | 2 |
| With `--evaluation true`, an export can't be read or its sample folder lacks one of the eight photos | `GroundTruthError` traceback while building the expected JSON, before any photo is read | 1 |
| Photo can't be decoded, or its corner squares aren't found; no `--evaluation` | `No JSON for <photo>: <reason>`, no JSON file, photo counted as failed | 1 |
| Same, with `--evaluation true` | `OpenCV could not read <photo>: <reason>. It is scored as empty.` An all-`null` JSON is written and scored, so the photo counts against the scores instead of dropping out of them | 0 |
| No expected JSON for a photo while scoring | `No ground truth for <photo>, so it is not scored`. The JSON is written, with no row | 0 |
| A payload can't be built | `No per-sample payloads under …`. The section files are kept | 0 |
| Compulsory section H cells missing from a payload | warning naming the missing operands | 0 |

`read_photo`'s `keep_unread` decides what happens to a photo OpenCV can't read:

- `False` without scores: it raises, so an unread photo is never written as a blank sheet.
- `True` with scores: it returns the all-empty payload and logs a warning, so the photo still counts in the scores.

The run ends with one summary line, for example `Extraction complete: 70 JSON files written, 70 photos scored`. When photos fail, it adds `, 1 photo failed (see the warnings above)`.

Logging goes through `logging_setup.setup_logging` under the `evaluation.*` loggers. `LOG_LEVEL` (default `INFO`) and `LOG_FILE` (optional, relative to the project) come from the environment. `load_local_env()` reads `.env` without overriding variables already set in the shell.

## 8. Concurrency, determinism and speed

- **Threads.** `run` reads photos with a `ThreadPoolExecutor` of 2 workers (`max_workers=2`). Written paths and scored rows are sorted back into the order the photos were given.
- **Shared MNIST interpreter.** `read_mnist_digit` uses one LiteRT interpreter for the whole process, and LiteRT allows one caller at a time. A second thread inside `invoke()` raises `RuntimeError: There is at least 1 reference to internal data in the interpreter…`, and that photo is not read. So loading the model and each classification hold `_interpreter_lock`. The ink extraction and MNIST layout before that still run in parallel; only the short model call waits. `test_mnist_reads_are_the_same_from_several_threads` compares reads from 8 threads with sequential reads.
- **Determinism.** The same photo always gives the same output, whichever thread reads it.
- **Speed.** About 15 s of wall time for the 70 real photos with scoring and no debugging images, on the development machine (24 cores).

## 9. Dependencies and isolation

- **Python packages.** Listed in the README's Setup section. LiteRT (`ai-edge-litert`) runs the MNIST model, and `test_blank_template_tallies_are_zero` calls `pdftoppm` to render the blank template PDF.
- **Files.** `processors/mnist.tflite`, `dhis2/metadata-RI.json` and `dhis2/ri_label_map.json`. With `--evaluation true`, also the DHIS2 `dataValues` exports.
- **Offline.** Nothing is sent over the network. `test_a_run_needs_no_network_or_model_package` runs a whole read with network and model-service packages such as `httpx` and `openai` blocked.
- **RI only.** The code knows only the RI form (`RI_SCHEMA`).
- **Environment.** `LOG_LEVEL` (default `INFO`) and `LOG_FILE` are read from the shell or from `.env`.

## 10. Current results

These are local scores on the ten real samples, from a full run of the README's scored command (every B–H photo against the ten DHIS2 exports):

| Section | Photos | Mean accuracy | Mean field_f1 | Mean ganted | Photos fully right |
|---|---|---|---|---|---|
| B | 10 | 1.000 | 1.000 | 1.000 | 10 |
| C | 10 | 1.000 | 1.000 | 1.000 | 10 |
| D | 10 | 1.000 | 1.000 | 1.000 | 10 |
| E | 10 | 1.000 | 1.000 | 1.000 | 10 |
| F | 10 | 1.000 | 1.000 | 1.000 | 10 |
| G | 10 | 1.000 | 1.000 | 1.000 | 10 |
| H | 10 | 0.875 | 0.875 | 0.990 | 3 |

Section H gets 140 of 160 dose fields right. The tally sections are read without errors on these sheets, but these are the same sheets the circle positions and thresholds were tuned on.

## 11. Limitations

- **The section must be known.** It comes from the file name or `--section-type`; the processor can't detect it.
- **Wrong alignment isn't caught.** A photo with no corner squares is refused, but one with a hidden corner usually aligns to other squares on the sheet and is still read, giving numbers that aren't on the sheet. Nothing checks after the warp that the circles or cells sit where the template expects them.
- **Section A is not read.** Every payload in a command shares the `--dhis-period`, `--dhis-org-unit` and `--dhis-dataset-aoc` header, and the defaults are placeholders.
- **Payloads need sample names.** Only photos named `Sample-<n>-<letter>.jpg` are grouped into a DHIS2 payload.

## 12. Tests

| File | What it covers |
|---|---|
| `tests/test_run_ri_offline.py` | Options: the letter from the name, `--section-type`, mismatches, section A, repeated photos, refused options, `--evaluation` and `--ground-truth` checks, the folder rule. Also `main` reading a photo, scoring, exiting 1 on an unreadable photo, and debugging images only when asked and without comparison unless scored |
| `tests/test_offline_runner.py` | The runner: file layout, JSON and payloads, unread photos with and without scores, Sample 1 scores, debugging images skipping a photo without corners, a whole run with network and model-service packages blocked |
| `tests/test_opencv_ri.py` | The processor: corners, tallies, section H, debugging images, MNIST reads from several threads |
| `tests/test_dhis2.py` | DHIS2 payloads, and the label map against the exports |
| `tests/test_ground_truth.py` | Ground truth from the DHIS2 exports, sample folders and photo pairing |
| `tests/test_scoring.py`, `tests/test_payload.py` | Scores and canonical payloads |

The README's Tests section has the command.
