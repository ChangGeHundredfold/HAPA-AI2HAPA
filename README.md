# Numerical experiments

Code for reproducing Tables 1--4 of the accompanying paper.
[Submission version: v1.0.0](https://github.com/ChangGeHundredfold/HAPA-AI2HAPA/releases/tag/v1.0.0).

## Install and run

Use Python 3.10. The original environment was Python 3.10.12 on Ubuntu 22.04.

```console
python -m pip install -r requirements.txt
python run_experiments.py
```

The command downloads the [source data](https://yuangzh.github.io/files/2023_icml_fractioanl_cd_code.zip),
generates test instances, and runs the comparisons and ablations.
Table summaries are saved in `results/tables/`; per-instance results are in
`results/runs/`. Settings and random seeds are in `experiment_settings.json`.
Repeating the command resumes completed runs.

Sharpe DPA requires a valid MOSEK license, configured through the standard
license location or `MOSEKLM_LICENSE_FILE`.

## Optional commands

```console
python run_experiments.py --quick          # Short execution check
python run_experiments.py --tables 1 2     # Sparse recovery
python run_experiments.py --tables 3 4     # Sharpe-ratio-type problems
```

The quick check uses one instance per problem family and shorter time budgets,
with outputs in `quick_results/`. Add `--skip-sharpe-dpa` if no MOSEK license is
available; this omits DPA from Table 3. Use `--output PATH` for an independent run.

Floating-point results and running times may vary across machines.
