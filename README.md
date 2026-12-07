# pi5rc — physics-structured autoregressive output correction (PSAO)

Code release of the article

> J. L. Ropero Lozano, J. I. Montes-Monsalve, A. M. Álvarez-Meza.
> **Interpretable Physics-Structured Autoregressive Output Correction for Hourly Forecasting of Submetered Campus Air-Conditioning Loads.**
> Submitted to *Energy and Buildings*.

Laboratorio de Inteligencia Artificial (LIA-UNAL), Universidad Nacional de Colombia, Sede Manizales, Colombia.

The PSAO fits once a linear base whose thermal-memory term follows the conditioned branch of an identified
resistance-capacitance network, freezes it, and corrects its output residual by an autoregression on the measured
load. A coherence reading rule decides when a circuit group's time constant may be read physically, and every
forecast is an exact sum of calendar, weather, memory and correction parts.

This repository holds the package source, its tests, the run configurations, the scripts that draw the
manuscript's data figures and significance table, and the result records of the declared runs the manuscript
reports. The data are not included: they are downloaded from their publishers (section [Data](#data)).

## Contents

| Path | Content |
| --- | --- |
| `src/pi5rc/` | The method: the 5R1C network, fitting, the assimilated (PSAO) forecast, the coherence reading (`frequency_reading.py`), the exact additive explanation (`explanation.py`), the Kalman grey-box comparator (`kalman_greybox.py`). |
| `src/pi5rc_Benchmark/` | Experiments E0 to E14, data loaders, baselines (persistence, LightGBM, DLinear, data-only MLP, SARIMAX), statistics (Diebold-Mariano, Holm, block bootstrap), the runners `full` and `public_run`. |
| `src/pi5rc_smoke/` | A small environment probe with synthetic data. |
| `tests/` | The test suite (pytest). |
| `scripts/` | `paper_figures.py` (data figures), `build_significance_full.py` (significance table), `build_illustrative.py` and `build_serial_dependence.py` (records computed from run checkpoints), `ps_figures_kit.py` (plotting helper copied from papersmith, https://github.com/LIAUNAL/papersmith-ai, Apache-2.0), `prepare_campus_data.py` (campus data layout). |
| `pi5rc/poc-config.json`, `pi5rc/public-config.json` | Seeds, repetitions, bootstrap sizes and cases of the declared runs. |
| `pi5rc/Results/` | The result records the manuscript reports (section [Results and records](#results-and-records)). |
| `datasets/` | Split definitions (`splits.json`) of the three datasets and the preparation scripts of the two public ones; the data files themselves are downloaded. |
| `requirements-lock.txt` | The exact environment of the declared runs E9 to E14. |

## Install

Python 3.11 or newer (the declared runs used Python 3.12.3, CPU only). Create the virtual environment **inside
the repository** as `.venv`: the benchmark refuses to run under an interpreter outside the repository, because
wall time and memory are part of what it records.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[test]"
```

The exact environment of the declared runs, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

## Data

The code reads its data from `datasets/` at the repository root (the nearest `datasets/` folder above `pi5rc/`
that holds the campus calendar).

**Campus (level C).** The measured campus data are openly available at Mendeley Data under CC BY 4.0:
Ropero Lozano, Montes-Monsalve, Álvarez-Meza (2026), *Hourly circuit-level energy and outdoor temperature of a group of university buildings in a warm climate (2024-10-01 to 2025-06-30)*, https://doi.org/10.17632/dv5htt9gtb.1.
Download the files of version 1 into a folder, for example `downloads/campus/`, then lay them out where the code
reads them:

```bash
python3 scripts/prepare_campus_data.py downloads/campus
```

The script checks the published checksums, renames the columns to the names the loaders read and checks that
the result is byte-identical to the files of the declared runs (`datasets/ee-ia-consumo-circuitos/`). The splits
(`datasets/campus-measured-hourly-2024-2025/splits.json`) are included.

**Public heat-pump houses (level P).** Both are downloaded from their publishers and converted to one hourly table
per case by the scripts in `datasets/<dataset>/analysis/`; the splits are included.

- IEA EBC Annex 71 twin houses, Fraunhofer IBP Holzkirchen (CC BY-SA 4.0): https://doi.org/10.24406/fordatis/76.
  Extract the main-experiment archive into `datasets/iea-annex71-twin-houses-holzkirchen/extracted/x71main/`
  (so that `03_Data_Main_Experiment/` sits inside it) and the extended-experiment archive into `.../extracted/x71ext/`
  (holding `04_Data_Extended_Experiment/`), then run
  `uv run --with pandas --with openpyxl python -I datasets/iea-annex71-twin-houses-holzkirchen/analysis/build_hourly.py datasets/iea-annex71-twin-houses-holzkirchen`.
- NIST Net-Zero Energy Residential Test Facility (public domain in the United States, CC0): https://pages.nist.gov/netzero/data.html
  (Year 2 record: https://doi.org/10.18434/T46W2X). Save the hourly `HVAC-hour.csv` and `OutEnv-hour.csv` of
  each year as `datasets/nist-nzertf-instrumented-data/raw/2014/` (Year 1) and `.../raw/2015/` (Year 2), then run
  `python3 -I datasets/nist-nzertf-instrumented-data/analysis/build_hourly.py datasets/nist-nzertf-instrumented-data`.

The hourly tables must match the checksums recorded in each `splits.json` (`files[].sha256`):

| Table | sha256 |
| --- | --- |
| `extracted/annex71-N2-hourly.csv` | `6fdac5bc289dbf6c163293a09f058491376ad4594f37c9ef3141233d012737fe` |
| `extracted/annex71-O5-hourly.csv` | `a42b4da63ebd5362e968dc331c07386b069d2a041f651c08994ec30d83d9b8f5` |
| `extracted/nzertf-Y1-hourly.csv` | `d03c93731c79e4c42ee62c20c129bd15d87d6a41fa52c3247b06c3283212464c` |
| `extracted/nzertf-Y2-hourly.csv` | `72025b0c29ae790b3fe8a0e8bb5e26836a5f431e8d4fb2d40fdccdd50bfb1cb5` |

`analysis/make_splits.py` regenerates each `splits.json` from these tables and checks every count. The preparation
scripts were run once to produce the tables of the declared runs; they were not re-run for this release.

**Toy worlds (level T).** Generated in code from fixed seeds; nothing to download.

## Reproduce the results

Run from the repository root with one thread per process. Write every run to a new folder under
`pi5rc/Results/` so the shipped records stay as the reference.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# E0-E8, campus (protocol v17): about 84 min with 12 workers
.venv/bin/python -m pi5rc_Benchmark.full --product pi5rc --workers 12 --per-draw-fits \
    --experiments e0 e1 e2 e3 e4 e6 e7 e8 --results Results/rerun-v17
# E9-E11 (protocol v18)
.venv/bin/python -m pi5rc_Benchmark.full --product pi5rc --workers 12 --experiments e9 e10 e11 --results Results/rerun-v18
# E12, E13 (protocol v21)
.venv/bin/python -m pi5rc_Benchmark.full --product pi5rc --workers 16 --experiments e12 e13 --results Results/rerun-v21
# E10, E12 with the declared block-bootstrap interval (protocol v22; the reported E10 and E12 values)
.venv/bin/python -m pi5rc_Benchmark.full --product pi5rc --workers 16 --experiments e10 e12 --results Results/rerun-v22
# E14, stronger comparators and the memory ablation (protocol v23)
.venv/bin/python -m pi5rc_Benchmark.full --product pi5rc --workers 16 --experiments e14 --results Results/rerun-v23
```

Each run writes its records and a `run-scale.json` (seeds 42, 1337, 2026 and 9999, five repetitions each,
2000 bootstrap repetitions). E9, E10, E12, E13 and E14 need the campus data and the four public cases; the toy
worlds are generated from their seeds.

From the shipped records, without retraining:

```bash
.venv/bin/python scripts/build_significance_full.py   # pi5rc/Results/significance_full.json (every recorded test)
.venv/bin/python scripts/paper_figures.py              # pi5rc/Results/figures/<id>.pdf (+ PNG preview, provenance)
```

`scripts/build_illustrative.py` and `scripts/build_serial_dependence.py` read the per-unit checkpoints that the
full-v22 and full-v23 runs wrote under `pi5rc/Results/<run>/checkpoints/`. Those checkpoints are large and
machine-specific and are not shipped; their outputs are (`pi5rc/Results/illustrative/*.json` and
`pi5rc/Results/full-v22/serial-dependence.json`).

## Results and records

| Manuscript result | Record |
| --- | --- |
| E0-E8, campus (accuracy against black boxes, identifiability, temperature response, ablations) | `pi5rc/Results/full-v17/` |
| E9 (coherence reading rule), E11 | `pi5rc/Results/full-v18/` |
| E13 | `pi5rc/Results/full-v21/` |
| E10 and E12 (non-inferiority of the PSAO, Kalman grey-box comparator), with their serial-dependence sensitivity | `pi5rc/Results/full-v22/` |
| E14 (SARIMAX, seasonal Kalman grey-box and tuned LightGBM comparators; memory ablation) | `pi5rc/Results/full-v23/` |
| Every significance test | `pi5rc/Results/significance_full.json` |
| Hypothesis verdicts | `pi5rc/Results/discussion.json` |
| Data figures | `pi5rc/Results/figures/` (drawn by `scripts/paper_figures.py` from the records above and `pi5rc/Results/illustrative/`) |

The records were produced by successive revisions of this code in its development history: E0-E8 by the
protocol-v17 revision, E9 to E14 by later revisions up to this one. Commit identifiers inside the records and
figure provenance files refer to that private development history.

## Tests

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Prepare the data first (section [Data](#data)): many tests build their toy worlds from the campus calendar and
campaign or read the public tables, and without them about 34 tests stop with `FileNotFoundError` (the others
pass or skip). With the data in place, on Linux with Python 3.12 and the versions of `requirements-lock.txt`,
the suite gave 780 passed, 2 skipped and 3 failed in about 21 minutes. The three failures also occur on the
unmodified development tree in that environment and do not depend on the data:

- `tests/test_kalman_greybox.py::test_e12_likelihood_fit_and_forecasts_are_unchanged_by_the_seasonal_extension` and
  `tests/test_experiment_e12.py::test_run_e12_level_t_record` compare against values obtained on the machine of the
  declared runs; the maximum-likelihood optimum differs slightly across builds of the numerical libraries.
- `tests/test_public_run.py::test_the_shard_is_written_by_write_shard_under_the_runner_only` reads the commit with
  `git rev-parse HEAD`, so it needs a git checkout of this repository (or `FORGE_CLONE_COMMIT` set).

## Changes from the development tree

The code is the development revision unchanged, except for the layout: the tests and the public-level
configuration read the data from `datasets/` at the repository root instead of the enclosing research workspace,
`scripts/paper_figures.py` loads the plotting helper from `scripts/ps_figures_kit.py`, and one test no longer
checks that the experimental-protocol document (part of the research workspace, not of this release) exists.
`SHA256SUMS` lists the checksum of every file of the release.

## License

The code is licensed under the Apache License 2.0 (`LICENSE`). The data keep their own licenses: campus data
CC BY 4.0 (Mendeley Data), Annex 71 CC BY-SA 4.0 (Fordatis), NZERTF public domain in the United States (NIST).

## How to cite

Please cite the article above, the dataset

> Ropero Lozano, J. L.; Montes-Monsalve, J. I.; Álvarez-Meza, A. M. (2026). Hourly circuit-level energy and outdoor temperature of a group of university buildings in a warm climate (2024-10-01 to 2025-06-30).
> Mendeley Data, V1. https://doi.org/10.17632/dv5htt9gtb.1

and this software (`CITATION.cff`).
