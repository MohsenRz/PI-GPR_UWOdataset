# CSO Flow and Retention Tank-Level Prediction

This folder contains the physics-constrained GPR, Stratified Sparse GPR (SGPR), retention tank-level GPR, and benchmark machine learning models for Combined Sewer Overflow (CSO) forecasting (Sections **2.4.2**, **2.4.3**, **2.5.2**, **3.2**, **3.3**, and **3.4.2** of the paper).

## Folder Contents

* **`revised_scripts/`** — Main reproducible pipeline across the five non-overlapping seasonal 5-day test windows (`T1`–`T5`) and two independent validation windows (`V1`, `V2`), using shared utilities from [`../data/revised_scripts/revision_utils.py`](../data/revised_scripts/revision_utils.py):
  * `run_cso_validation.py` — Inducing-point count ($M \in [50, 500]$) and wet–dry allocation-ratio (`25-75`, `50-50`, `75-25` vs. `Standard_KMeans`) sensitivity analysis on `V1` and `V2`.
  * `run_cso_experiments.py` — Trains and evaluates direct CSO flow models across `T1`–`T5`, including the four progressive GPR levels ($[0, \infty)$ lower bound), the controlled 30-day and 90-day ablation comparing Standard `k`-means SGPR against Stratified (50–50) SGPR ($M = 250$), and exogenous `LSTM` and `XGBoost` benchmarks.
  * `run_tank_experiments.py` — Trains and evaluates retention tank-level GPR ($[0, 3800]$ mm truncated posterior vs. unconstrained) and computes overflow exceedance probabilities $P(\text{tank level} > 3200\text{ mm})$ across `T1`–`T5`.
  * `plot_cso_figures.py` — Generates the CSO and tank-level publication figures (Figures 6, 8, and 9, plus additional seasonal tank-level plots).
* **`pure_data_driven_prediction/`**, **`pure_data_driven_with_more_attributes/`**, **`constrained_data_driven_prediction/`**, **`comparison_methods/`**, **`models_for_plotting/`**, **`results/`**, and `CSO_or_water_level_Vs_rain.py` — Initial development scripts and exploratory single-window models.

## Usage

Run from the repository root (`conda activate myenv1`):

```bash
python CSO_prediction/revised_scripts/run_cso_validation.py
python CSO_prediction/revised_scripts/run_cso_experiments.py
python CSO_prediction/revised_scripts/run_tank_experiments.py
python CSO_prediction/revised_scripts/plot_cso_figures.py
```

All CSV summaries, hardware metadata, checkpoints, and figures are saved under [`../results/CSO/`](../results/CSO/) (with tank-level outputs under [`../results/CSO/tank/`](../results/CSO/tank/)).
