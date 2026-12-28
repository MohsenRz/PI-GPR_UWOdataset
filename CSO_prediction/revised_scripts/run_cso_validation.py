"""
Independent Validation Sensitivity Analysis for CSO SGPR.

Strictly evaluated on the two INDEPENDENT validation windows:
  - V1_2019_Summer (pre-upgrade)
  - V2_2021_Winter (post-upgrade)

Part A: Inducing-point count sensitivity M in [50, 75, 100, 150, 200, 250, 300, 400, 500]
        (Stratified 50-50, 30-day training).
Part B: Allocation-ratio sensitivity at M=250 (30-day training):
        Standard k-means vs. Stratified 25-75, 50-50, and 75-25.

Outputs saved under:
  results/CSO/cso_val_sensitivity_M.csv
  results/CSO/cso_val_allocation_ratio.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

_THIS_DIR = Path(__file__).resolve().parent
_DATA_SCRIPTS_DIR = _THIS_DIR.parents[1] / "data" / "revised_scripts"
for _p in (str(_THIS_DIR), str(_DATA_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

from revision_utils import (
    ALL_WINDOWS_BY_ID,
    CSO_RESULTS_DIR,
    VAL_WINDOWS,
    load_cso_series,
    load_rain_series,
    save_hardware_info,
)
from run_cso_experiments import run_cso_sgpr_variant

M_GRID = [50, 75, 100, 150, 200, 250, 300, 400, 500]
RATIO_CONFIGS = [
    ("Standard_KMeans", "kmeans", np.nan),
    ("Stratified_25_75", "stratified", 0.25),
    ("Stratified_50_50", "stratified", 0.50),
    ("Stratified_75_25", "stratified", 0.75),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="CSO SGPR validation sensitivity (M & allocation ratio).")
    parser.add_argument("--window", type=str, default=None, help="Optional single validation window_id.")
    parser.add_argument("--ratio_M", type=int, default=250, help="M used for the allocation-ratio comparison.")
    parser.add_argument("--restarts", type=int, default=3, help="Number of L-BFGS-B restarts per SGPR fit (best training ELBO kept).")
    parser.add_argument("--only_ratio", action="store_true", help="Skip Part A (M sweep) and only run Part B (allocation ratio).")
    args = parser.parse_args()

    save_hardware_info(CSO_RESULTS_DIR)
    cso_df = load_cso_series()
    rain_df = load_rain_series()
    windows = [ALL_WINDOWS_BY_ID[args.window]] if args.window else VAL_WINDOWS

    rows_M: List[Dict] = []
    rows_R: List[Dict] = []

    for w in windows:
        if not args.only_ratio:
            print("\n" + "=" * 78)
            print(f"CSO VALIDATION PART A (M sensitivity, restarts={args.restarts}): {w.window_id} ({w.label})")
            print("=" * 78)
            for M in M_GRID:
                res = run_cso_sgpr_variant(
                    w, cso_df, rain_df, train_days=30, strategy="stratified",
                    M_inducing=M, wet_ratio=0.5, n_restarts=args.restarts,
                )
                m = res["metrics_test"]
                meta = res["metadata"]
                row = {
                    "Window_ID": w.window_id,
                    "Label": w.label,
                    "M": M,
                    "Train_Time_s": meta["train_time_sec"],
                    "Pred_Time_s": meta["pred_time_sec"],
                    "N_Iter": meta.get("n_iter", np.nan),
                    "ms_per_iter": meta.get("ms_per_iter", np.nan),
                    "Best_Neg_ELBO": meta.get("best_neg_elbo", np.nan),
                }
                row.update(m)
                rows_M.append(row)
                print(
                    f"  M={M:3d} | RMSE={m['RMSE']:6.2f} | PeakErr={m['Peak_Error (%)']:5.1f}% | "
                    f"Cov95={m['Coverage_95 (%)']:5.1f}% | CRPS={m['CRPS']:5.2f} | "
                    f"train={meta['train_time_sec']:5.1f}s ({meta.get('ms_per_iter', 0):.1f} ms/iter)"
                )

        print("\n" + "-" * 78)
        print(f"CSO VALIDATION PART B (Allocation ratio at M={args.ratio_M}, restarts={args.restarts}): {w.window_id}")
        print("-" * 78)
        for cfg_name, strategy, wr in RATIO_CONFIGS:
            res = run_cso_sgpr_variant(
                w, cso_df, rain_df, train_days=30, strategy=strategy,
                M_inducing=args.ratio_M, wet_ratio=(0.5 if np.isnan(wr) else wr),
                n_restarts=args.restarts,
            )
            m = res["metrics_test"]
            meta = res["metadata"]
            row = {
                "Window_ID": w.window_id,
                "Label": w.label,
                "Config": cfg_name,
                "Strategy": strategy,
                "Wet_Ratio": wr,
                "M": args.ratio_M,
                "Train_Time_s": meta["train_time_sec"],
                "Pred_Time_s": meta["pred_time_sec"],
                "N_Iter": meta.get("n_iter", np.nan),
                "ms_per_iter": meta.get("ms_per_iter", np.nan),
                "Best_Neg_ELBO": meta.get("best_neg_elbo", np.nan),
            }
            row.update(m)
            rows_R.append(row)
            print(
                f"  {cfg_name:18s} | RMSE={m['RMSE']:6.2f} | PeakErr={m['Peak_Error (%)']:5.1f}% | "
                f"Cov95={m['Coverage_95 (%)']:5.1f}% | CRPS={m['CRPS']:5.2f} | "
                f"train={meta['train_time_sec']:5.1f}s ({meta.get('ms_per_iter', 0):.1f} ms/iter)"
            )

    if rows_M:
        out_M = CSO_RESULTS_DIR / "cso_val_sensitivity_M.csv"
        df_M = pd.DataFrame(rows_M)
        if out_M.exists() and args.window is not None:
            old = pd.read_csv(out_M)
            df_M = pd.concat([old[~old["Window_ID"].isin(df_M["Window_ID"])], df_M], ignore_index=True)
        df_M.to_csv(out_M, index=False)
        print(f"\nSaved M sensitivity to: {out_M}")

    out_R = CSO_RESULTS_DIR / "cso_val_allocation_ratio.csv"
    df_R = pd.DataFrame(rows_R)
    if out_R.exists() and args.window is not None:
        old = pd.read_csv(out_R)
        df_R = pd.concat([old[~old["Window_ID"].isin(df_R["Window_ID"])], df_R], ignore_index=True)
    df_R.to_csv(out_R, index=False)
    print(f"Saved allocation-ratio sensitivity to: {out_R}")


if __name__ == "__main__":
    main()
