# Model optimisation and uncertainty coursework

Research code for **both Task 1 and Task 2**, by:

1. Shishir Kandel
2. Netra Bahadur Budhathoki Magar
3. Rijwol Shakya

**Interactive website:** https://shishirkandel.github.io/model-optimization-uncertainty-lab/

The repository keeps its original `model-optimization-uncertainty-task-1` name so existing links continue to work. It now contains both research implementations. The separate [website repository](https://github.com/ShishirKandel/model-optimization-uncertainty-lab) contains the static interface and browser controller port.

## What is included

| Component | Location |
|---|---|
| Task 1: glacial-lake forecasting, Gaussian processes, baselines, calibration and evaluation | `src/task1/` |
| Task 2: Mamdani fuzzy controller, guard, room simulation and interactive demonstrator | `src/task2/` |
| Task 2: genetic membership optimisation and held-partition finalisation | `src/task2/flc_optimisation.py`, `flc_finalisation.py`, `genetic.py` |
| Task 2: CEC-2005 F6/F9 benchmark and GA/PSO comparison | `src/task2/cec2005.py`, `cec_optimisers.py`, `experiments.py` |
| Later plant-consistent experiment | `reports/tools/run_task2_plant_consistent.py` |
| MATLAB controller/function port and numerical reference inputs | `matlab/` |
| Configuration and tests | `configs/`, `tests/` |

The `reports/tools/` folder contains one Python experiment runner, not the written report. No report PDFs, manuscript sources or report archives are published here.

## Python setup

Use Python 3.13. From this repository root:

```sh
python -m venv .venv
```

Activate `.venv` (`.venv\Scripts\Activate.ps1` on PowerShell, or `source .venv/bin/activate` on macOS/Linux), then:

```sh
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
python tools/fetch_cec2005.py
```

The setup tool downloads the [author-maintained CEC-2005 support archive](https://github.com/P-N-Suganthan/CEC2005) and verifies the exact archive and shift-vector checksums before use. It extracts only the two required regular files. These downloaded benchmark inputs stay in ignored `data/raw/cec2005/`; they are required by the CEC tests and source audit. A second setup run reuses matching files and refuses conflicting bytes.

Task 1 additionally requires the lake inventory and prepared data described by its configuration; these datasets and original experiment outputs are supplied separately.

## Inspect and demonstrate

```sh
python -m task1.cli --help
python -m task2.cli --help
python -m task2.cli demo --snapshot tmp/task2-demo.png
```

Omit `--snapshot` to open the Matplotlib demonstrator in a desktop environment. The command produces a real controller evaluation; it does not train a model. Installed entry points are `aml-task1` and `aml-task2`.

The optional later study exposes its stages through:

```sh
python reports/tools/run_task2_plant_consistent.py --help
```

Its original configuration and preregistration record are included. New training/evaluation outputs are not included and will be written to ignored artifact directories. The `probe`, `develop` and `evaluate` stages perform computation; `export` requires those saved outputs. They were not rerun merely to publish this source.

## Tests

After the CEC setup step:

```sh
python -m pytest tests/task2 tests/test_plant_consistent_experiment.py -q
```

Task 1 tests live under `tests/task1`. Tests requiring the original lake data/evidence need that separate input workspace.

Historical FLC-finalisation tests use a small, checksum-verified source fixture in `tests/fixtures/task2_historical`. It contains only the historical source/configuration files and retained selection needed for the identity guard, not a report archive. The test still checks the original optimisation source identity; current source is never relabelled as the historical version. Tests use temporary output roots and do not alter the original sealed coursework runs.

## MATLAB

See [matlab/README.md](matlab/README.md). Run `run_task2_matlab` from that directory. Base MATLAB supports the custom Mamdani implementation and parity checks; Fuzzy Logic Toolbox is optional for native FIS/Designer features.

## Version and interpretation notes

This is a reviewable source checkout, not a claim that a new installation recreates every historical training run byte-for-byte. The original Task 1 report uses a separately archived source snapshot; the earlier public Task 1 commit is a convenience copy. Task 2 distinguishes its original optimisation, revised input guard and later plant-consistent study. Existing identity and finalisation guards remain active.

Lake-area change is not flood risk. The live website controller is the manual baseline. Better fit to the synthetic reference policy does not automatically imply better room-temperature tracking.

The public Task 2 environment readers accept UTF-8 and BOM-marked UTF-16 dependency locks with either LF or CRLF newlines. The original raw lock checksum and runtime-version checks are retained. Original coursework source files were not changed by this publication compatibility fix.
