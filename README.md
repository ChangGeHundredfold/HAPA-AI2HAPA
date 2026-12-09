# Reproducing the numerical experiments

This code runs the sparse-recovery and robust Sharpe-ratio-type experiments in
Tables 1--4 of *Hybrid Active-Set Proximal Algorithms for Computing d-Stationary
Points*. It includes the paper's algorithm implementations, effective parameters,
random generation and residual evaluators. Generated inputs and old outputs are
not included.

The fixed submission version is available under
[release v1.0.0](https://github.com/ChangGeHundredfold/HAPA-AI2HAPA/releases/tag/v1.0.0).
Download its attached ZIP, or download the source code and follow the commands below.

## Install and run

The original environment was Python 3.10.12 on Ubuntu 22.04. In a Python 3.10
environment, run from this directory:

```console
python -m pip install -r requirements.txt
python run_experiments.py
```

Sharpe DPA uses MOSEK 11.1.11 and requires your own valid MOSEK license, configured
in the usual MOSEK license location or via `MOSEKLM_LICENSE_FILE`. The launcher
checks this before starting the full experiment. No license or private server
connection is distributed. The other methods do not require a MOSEK license.

The single run command automatically:

1. Downloads the four original sparse source matrices (about 24 MB) from the
   [public reference code](https://yuangzh.github.io/files/2023_icml_fractioanl_cd_code.zip).
2. Generates the 80 sparse and 300 Sharpe inputs with the paper's seeds and rules.
3. Runs all comparison methods and both ablation experiments with the paper's settings.
4. Evaluates proximal residuals outside the method timers.
5. Writes `results/tables/table_1.csv` through `table_4.csv`, readable Markdown
   copies, and a count summary. Per-instance results are saved under `results/runs/`.

The full experiments take substantial time. Repeating the same command resumes
completed runs. To start an independent rerun, use `--output another_directory`.

## Small pipeline check

```console
python run_experiments.py --quick
```

This uses one instance per experiment and shorter time budgets. Its tables are
written under `quick_results/`; they are checks of the execution pipeline, not
the full paper results. If no MOSEK license is available, add `--skip-sharpe-dpa`
to check the remaining methods. This omits DPA from Table 3 and is explicitly
marked in the output summary.

To run only selected tables, use `--tables 1 2` or `--tables 3 4`. To use already
downloaded source MAT files, add `--data-root PATH`. Dependency and license
checks alone can be run with `--check`.

## Settings and correspondence

Sparse-recovery methods are under `sparse_recovery/algorithms/`, including
Adaptive FSPS-NLS in `adaptive_fsps/`. Its high-precision residual evaluator is
`sparse_recovery/sparse_metric_mp.py`. Sharpe implementations are under `sharpe/`.

`experiment_settings.json` is the single source of experiment settings. Sparse
seeds are 100--104 for each dataset and size; Sharpe seeds are 0--49 for each size.
All compared methods use the same generated instance and initial point. Table 2
reuses Table 1's AI2HAPA runs and changes only the inertia bound for its control.
Table 4 independently reruns all three profiles, changing only inertia or the
inner accuracy schedule. Algorithm source files retain the implementations used
for the displayed paper results; distinct inner-solver implementations remain
separate where the original runs used different versions.

The fixed-gap algorithms use numerical inner gap tolerance `1e-8` in the Sharpe
experiment; AI2HAPA uses `max(c*epsilon_k, 1e-8)`. Sparse runs retain the 100-second
budget and 500-update objective-change test; Sharpe runs retain 500 outer
iterations, the 120-second budget and relative-step tolerance `1e-8`.

Random seeds reproduce the data-generation rules. Floating-point/BLAS differences
can slightly change generated arrays and endpoints. Running times and
time-limited endpoints depend on hardware and load, so the printed means need
not be digit-for-digit identical to the paper. The package computes fresh results;
it does not display stored paper results as rerun output.

Method and dataset references are given in the accompanying paper. Original
attribution is retained; this package does not assign new third-party rights.
