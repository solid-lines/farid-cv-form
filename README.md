# RI offline reader

Reads photos of the FARID RI Smart Tally Sheet v2.1 (sections B–H) on this machine and writes:

- one canonical JSON file per photo,
- one DHIS2 `dataValueSet` per sample, ready for `POST /api/dataValueSets`,
- optionally, scores against DHIS2 ground truth (`metrics.csv`) and a debugging image per photo.

Sections B–G are circle tallies read with OpenCV. Section H holds handwritten digits, classified by Google's pretrained MNIST model through LiteRT. Everything runs on this machine, and nothing is sent anywhere.

How it works inside (pipeline, thresholds, outputs, scores, errors, limitations) is in the [technical reference](docs/technical-reference.md).

## Setup

```bash
pipenv install --dev
```

The only packages are `numpy`, `opencv-python-headless` and `ai-edge-litert`, plus `pytest` for the tests. One processor test renders the blank template PDF with `pdftoppm`, from poppler-utils (`sudo apt install poppler-utils` on Debian or Ubuntu).

## Run

The processor needs to know which section a photo shows. It reads the letter from the file name (`Sample-1-B.jpg` is section B), or from `--section-type` for photos named differently.

One photo:

```bash
pipenv run python run_ri_offline.py --input-image "data/ri/real/Sample 1/Sample-1-B.jpg"
```

Every B–H photo of the ten samples:

```bash
pipenv run python run_ri_offline.py --input-image data/ri/real/Sample*/Sample-*-[B-H].jpg
```

A section H photo with no letter in its name, plus its debugging image:

```bash
pipenv run python run_ri_offline.py --input-image photos/IMG_0042.jpg --section-type H --generate-debugging-image
```

Every B–H photo, scored on this machine against the ten DHIS2 exports:

```bash
pipenv run python run_ri_offline.py --input-image data/ri/real/Sample*/Sample-*-[B-H].jpg --evaluation true --ground-truth data/ri/real/Sample*/*dataValues.json
```

Every B–H photo, with your own DHIS2 payload header:

```bash
pipenv run python run_ri_offline.py --input-image data/ri/real/Sample*/Sample-*-[B-H].jpg --dhis-period 2026-10-01 --dhis-org-unit qaifNR1cHub --dhis-dataset-aoc Fixed/Facility
```

Every option at once:

```bash
pipenv run python run_ri_offline.py \
  --input-image "data/ri/real/Sample 1/Sample-1-H.jpg" \
  --section-type H \
  --generate-debugging-image \
  --evaluation true \
  --ground-truth "data/ri/real/Sample 1/RI21-01_dataValues.json" \
  --dhis-period 2026-10-01 \
  --dhis-org-unit qaifNR1cHub \
  --dhis-dataset-aoc Fixed/Facility
```

Outputs go to `results/ri/<UTC stamp>/` (ignored by git). The technical reference describes [each output](docs/technical-reference.md#5-outputs) and [the logs and exit status](docs/technical-reference.md#7-errors-logs-and-exit-status).

To write DHIS2 payloads for the section files of an earlier run:

```bash
pipenv run python -m dhis2.ri_payloads results/ri/<stamp> --dhis-period 2026-10-01 --dhis-org-unit qaifNR1cHub --dhis-dataset-aoc Fixed/Facility
```

To rebuild the expected JSON of the ten samples from their DHIS2 exports (a scored run also does this):

```bash
pipenv run python -m evaluations.ground_truth
```

To rebuild `dhis2/ri_label_map.json` from the ten exports, for example after the data set changes:

```bash
pipenv run python -m evaluations.label_map
```

## Tests

```bash
pipenv run python -m pytest
```

123 tests, about 20 seconds. They read the real photos in `data/ri/real`. What each test file covers is in the [technical reference](docs/technical-reference.md#12-tests).

## Layout

The code is in four packages. Each imports only from the ones above it in this table, so `form/`, `processors/` and `dhis2/` are everything needed to read a photo and send it, and `evaluations/` is only needed to measure the reader.

| Path | What it holds |
|---|---|
| `form/` | The sheet: `ri.py` (sections, labels, `RI_SCHEMA`, the DHIS2 data elements they come from) and `payload.py` (the section JSON shape) |
| `processors/` | Photo to section JSON: `opencv_ri.py` (warp, tallies, section H cells), `opencv_helpers.py` (corner squares, warp, circle tests), `ri_mnist.py` and `mnist.tflite` (digits). Imports `form/` |
| `dhis2/` | Section JSON to DHIS2: `ri_payloads.py` (header options, one `dataValueSet` per sample), `data_value_set.py` (the payload rules), `ri_label_map.json` (label to data element and category option combo), `metadata-RI.json` (metadata export of the RI v2 data set, `D8b6NdpAPFv`). Imports nothing else |
| `evaluations/` | Measuring: `samples.py` (sample folders and their photos), `ground_truth.py` (expected JSON from the DHIS2 exports), `scoring.py` (scores), `label_map.py` (rebuilds `dhis2/ri_label_map.json`). Imports `form/` and `dhis2/` |
| `run_ri_offline.py` | Command line: options, photos and their sections |
| `offline_runner.py` | The run: JSON, DHIS2 payloads, scores, debugging images, file layout |
| `data/ri/real/` | Ten real samples: photos A–H, the DHIS2 `dataValues` export, expected JSON under `ground_truth/` |
| `data/ri/template/` | The blank form PDF, used by a processor test |
| `tests/` | The test suite |
