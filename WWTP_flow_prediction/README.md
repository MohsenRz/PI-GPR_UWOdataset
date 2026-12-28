# WWTP Inflow Prediction

This folder contains the Gaussian Process Regression (GPR), Sparse GPR (SGPR), and benchmark machine learning models for forecasting 15-minute wastewater treatment plant (WWTP) inflow conditional on precipitation and temporal inputs (Sections **2.4.1**, **3.1**, and **3.4.1** of the paper).

## Folder Contents

* **`revised_scripts/`** — Main reproducible pipeline across the five non-overlapping seasonal 5-day test windows (`T1`–`T5`) and two independent validation windows (`V1`, `V2`), using shared data loaders and exact truncated-posterior metrics from [`../data/revised_scripts/revision_utils.py`](../data/revised_scripts/revision_utils.py):
  * `run_wwtp_validation.py` — Inducing-point sensitivity analysis ($M \in \{50, 75, 100, 150, 200, 300, 400, 500\}$) evaluated strictly on `V1` and `V2`.
  * `run_wwtp_experiments.py` — Trains and evaluates all seven WWTP models (`GPR_Naive`, `GPR_Kernel`, `GPR_Kernel_Mean`, `GPR_Constrained` on $[0, 180]$ L/s, `SGPR_Constrained_M100`, `LSTM_Exogenous`, and `XGBoost_Exogenous`) across `T1`–`T5`.
  * `plot_wwtp_figures.py` — Generates the publication figures (Figures 3, 4, 5, and 7) from saved checkpoints.
* **`pure_data_driven_prediction/`**, **`constrained_data_driven_prediction/`**, **`comparison_methods/`**, **`results/`**, and `inflow_vs_rain.py` — Initial development scripts and single-window exploratory analyses.

## Usage

Run from the repository root (`conda activate myenv1`):

```bash
python WWTP_flow_prediction/revised_scripts/run_wwtp_validation.py
python WWTP_flow_prediction/revised_scripts/run_wwtp_experiments.py
python WWTP_flow_prediction/revised_scripts/plot_wwtp_figures.py
```

All CSV summaries (`wwtp_val_sensitivity_M.csv`, `wwtp_test_summary.csv`, `wwtp_test_aggregated.csv`), hardware metadata, model checkpoints, and figures are saved under [`../results/WWTP/`](../results/WWTP/).
