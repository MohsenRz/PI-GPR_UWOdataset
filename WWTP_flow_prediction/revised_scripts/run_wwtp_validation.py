"""
Independent Validation Sensitivity Analysis for WWTP SGPR.

Evaluates M in [50, 75, 100, 150, 200, 300, 400, 500] strictly on the two
INDEPENDENT validation windows (V1_2019_Summer, V2_2021_Winter), avoiding any
data leakage into the 5 final test windows (T1-T5).

Outputs saved under:
  results/WWTP/wwtp_val_sensitivity_M.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

_THIS_DIR = Path(__file__).resolve().parent
_DATA_SCRIPTS_DIR = _THIS_DIR.parents[1] / "data" / "revised_scripts"
for _p in (str(_THIS_DIR), str(_DATA_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import tensorflow as tf
import gpflow
from scipy.cluster.vq import kmeans
from sklearn.preprocessing import StandardScaler

from revision_utils import (
    ALL_WINDOWS_BY_ID,
    SWMM_MEAN_CSV,
    VAL_WINDOWS,
    WWTP_RESULTS_DIR,
    evaluate_probabilistic,
    extract_resampled_window,
    find_optimal_rain_lag,
    load_rain_series,
    load_wwtp_series,
    predict_gp_full,
    save_hardware_info,
)
from run_wwtp_experiments import (
    MAX_INFLOW,
    MIN_INFLOW,
    SEED,
    TIME_INTERVAL_MIN,
    TRAIN_DAYS,
    build_swmm_mean_function,
    build_wwtp_composite_kernel,
    fit_gpflow_model,
    prepare_wwtp_features,
    set_seeds,
)

M_GRID = [50, 75, 100, 150, 200, 300, 400, 500]


def main() -> None:
    parser = argparse.ArgumentParser(description="WWTP SGPR M-sensitivity on independent validation windows.")
    parser.add_argument("--window", type=str, default=None, help="Optional single validation window_id (V1_2019_Summer or V2_2021_Winter).")
    parser.add_argument("--restarts", type=int, default=3, help="Number of L-BFGS-B restarts per M (best training ELBO kept).")
    args = parser.parse_args()

    save_hardware_info(WWTP_RESULTS_DIR)
    wwtp_df = load_wwtp_series()
    rain_df = load_rain_series()
    swmm_df = pd.read_csv(SWMM_MEAN_CSV)

    windows = [ALL_WINDOWS_BY_ID[args.window]] if args.window else VAL_WINDOWS
    rows: List[Dict] = []

    for w in windows:
        print("\n" + "=" * 78)
        print(f"WWTP VALIDATION SENSITIVITY: {w.window_id} ({w.label})")
        print("=" * 78)

        merged_train, merged_test, full_rain = extract_resampled_window(
            wwtp_df, rain_df, w, train_days=TRAIN_DAYS,
            interval_minutes=TIME_INTERVAL_MIN, rain_agg="sum",
        )
        t_origin = merged_train.index[0]
        optimal_lag, _ = find_optimal_rain_lag(merged_train, interval_minutes=TIME_INTERVAL_MIN)

        X_tr, Y_tr, _ = prepare_wwtp_features(merged_train, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)
        X_te, Y_te, _ = prepare_wwtp_features(merged_test, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)

        scaler_X, scaler_Y = StandardScaler(), StandardScaler()
        X_tr_sc = scaler_X.fit_transform(X_tr)
        Y_tr_sc = scaler_Y.fit_transform(Y_tr)
        X_te_sc = scaler_X.transform(X_te)

        X_tr_tf = tf.convert_to_tensor(X_tr_sc, dtype=tf.float64)
        Y_tr_tf = tf.convert_to_tensor(Y_tr_sc, dtype=tf.float64)
        avg_inflow = float(merged_train["target"].mean())

        for M in M_GRID:
            num_ind = min(M, X_tr_sc.shape[0] // 2)
            best_model = None
            best_loss = np.inf
            best_st = {}

            for r in range(max(1, args.restarts)):
                r_seed = SEED + r * 101
                set_seeds(r_seed)
                t0 = time.perf_counter()
                Z_init, _ = kmeans(X_tr_sc, num_ind)
                if len(Z_init) < num_ind:
                    rng = np.random.default_rng(r_seed)
                    idx = rng.choice(len(X_tr_sc), num_ind - len(Z_init), replace=False)
                    Z_init = np.vstack([Z_init, X_tr_sc[idx]])
                Z = tf.convert_to_tensor(Z_init[:num_ind], dtype=tf.float64)
                k = build_wwtp_composite_kernel(scaler_X.scale_[0])
                mf = build_swmm_mean_function(
                    swmm_df, scaler_Y, TIME_INTERVAL_MIN, avg_inflow, scaler_X.mean_[0], scaler_X.scale_[0]
                )
                cand = gpflow.models.SGPR(
                    data=(X_tr_tf, Y_tr_tf), kernel=k, mean_function=mf, inducing_variable=Z
                )
                gpflow.set_trainable(cand.inducing_variable, True)
                init_dt = time.perf_counter() - t0
                try:
                    st = fit_gpflow_model(cand)
                except Exception as exc:
                    print(f"    [M={M} restart {r+1} failed: {exc}]")
                    continue
                if np.isfinite(st["final_loss"]) and st["final_loss"] < best_loss:
                    best_loss = st["final_loss"]
                    best_model = cand
                    best_st = dict(st)
                    best_st["single_run_time_sec"] = init_dt + st["train_time_sec"]

            pred_te, t_pred = predict_gp_full(best_model, X_te_sc, scaler_Y, min_val=MIN_INFLOW, max_val=MAX_INFLOW)
            m_te = evaluate_probabilistic(Y_te, pred_te)
            t_train = best_st["single_run_time_sec"]
            row = {
                "Window_ID": w.window_id,
                "Label": w.label,
                "M": num_ind,
                "Optimal_Lag_min": optimal_lag,
                "Train_Time_s": t_train,
                "Pred_Time_s": t_pred,
                "N_Iter": best_st["n_iter"],
                "ms_per_iter": best_st["ms_per_iter"],
                "Best_Neg_ELBO": best_loss,
            }
            row.update(m_te)
            rows.append(row)
            print(
                f"  M={num_ind:3d} | RMSE={m_te['RMSE']:6.2f} | MAE={m_te['MAE']:5.2f} | "
                f"Cov95={m_te['Coverage_95 (%)']:5.1f}% | CRPS={m_te['CRPS']:5.2f} | "
                f"train={t_train:6.1f}s ({best_st['ms_per_iter']:.1f} ms/iter)"
            )

    out_path = WWTP_RESULTS_DIR / "wwtp_val_sensitivity_M.csv"
    new_df = pd.DataFrame(rows)
    if out_path.exists() and args.window is not None:
        old_df = pd.read_csv(out_path)
        old_df = old_df[~old_df["Window_ID"].isin(new_df["Window_ID"])]
        full_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        full_df = new_df
    full_df.to_csv(out_path, index=False)
    print(f"\nSaved WWTP validation sensitivity results to: {out_path}")


if __name__ == "__main__":
    main()
