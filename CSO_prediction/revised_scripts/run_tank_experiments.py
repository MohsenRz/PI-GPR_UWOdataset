"""
Run retention tank-level GPR forecasting & probabilistic CSO exceedance
evaluation across the 5 test windows (T1-T5).

Evaluates both the exact truncated [0, 3800] mm posterior and the unbounded
Gaussian posterior from the same fitted GP model, computing tank-level error,
coverage, entropy, CRPS, and overflow exceedance probabilities P(level > 3200 mm).

Outputs saved under:
  results/CSO/tank/pickles/<window_id>_Tank_GPR.pkl
  results/CSO/tank/tank_test_summary.csv
  results/CSO/tank/tank_warning_by_window.csv
  results/CSO/tank/tank_warning_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_DATA_SCRIPTS_DIR = _THIS_DIR.parents[1] / "data" / "revised_scripts"
for _p in (str(_THIS_DIR), str(_DATA_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp
import gpflow
from sklearn.preprocessing import StandardScaler

from revision_utils import (
    ALL_WINDOWS_BY_ID,
    TANK_RESULTS_DIR,
    TEST_WINDOWS,
    TimeWindow,
    compute_exceedance_probability,
    evaluate_early_warning,
    evaluate_probabilistic,
    extract_resampled_window,
    find_optimal_rain_lag,
    fit_gpflow_with_stats,
    load_pickle,
    load_rain_series,
    load_tank_series,
    predict_gp_full,
    save_hardware_info,
    save_pickle,
)

SEED = 42
TIME_INTERVAL_MIN = 15
TRAIN_DAYS = 30
MEAN_VALUE_MM = 100.0
MIN_LEVEL_MM = 0.0
MAX_LEVEL_MM = 3800.0
SPILL_LEVEL_MM = 3200.0
LONG_LAG_HOURS = 24
PROB_THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_tank_features(
    merged_df: pd.DataFrame,
    t_origin: pd.Timestamp,
    full_rain_series: pd.Series,
    interval_minutes: int,
    short_lag_minutes: int,
    long_lag_hours: int = LONG_LAG_HOURS,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    timestamps = merged_df.index
    time_feat = np.array([(ts - t_origin).total_seconds() / 60.0 for ts in timestamps]).reshape(-1, 1)

    win_short = max(1, int(short_lag_minutes / interval_minutes))
    rain_short = (
        full_rain_series.rolling(window=win_short).sum().fillna(0.0)
        .reindex(timestamps).fillna(0.0).values.reshape(-1, 1)
    )

    win_long = max(1, int(long_lag_hours * 60 / interval_minutes))
    rain_long = (
        full_rain_series.rolling(window=win_long).sum().fillna(0.0)
        .reindex(timestamps).fillna(0.0).values.reshape(-1, 1)
    )

    y = merged_df["target"].values.reshape(-1, 1)
    X = np.hstack((time_feat, rain_short, rain_long))
    return X, y, timestamps


def build_and_fit_tank_gpr(
    X_tr_sc: np.ndarray,
    Y_tr_sc: np.ndarray,
    time_std_dev: float,
    scaler_Y: StandardScaler,
) -> Tuple[gpflow.models.GPR, Dict[str, float]]:
    scaled_period = (24.0 * 60.0) / time_std_dev

    time_kernel = gpflow.kernels.RBF(active_dims=[0])
    time_kernel.variance = gpflow.Parameter(
        0.2,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.01, dtype=tf.float64),
            high=tf.constant(1.0, dtype=tf.float64),
        ),
    )
    time_kernel.lengthscales = gpflow.Parameter(
        7.0 * scaled_period,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(2.0 * scaled_period, dtype=tf.float64),
            high=tf.constant(14.0 * scaled_period, dtype=tf.float64),
        ),
    )

    kernel_rain_short = gpflow.kernels.Matern12(variance=2.0, active_dims=[1])
    kernel_rain_short.lengthscales = gpflow.Parameter(
        0.3,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.05, dtype=tf.float64),
            high=tf.constant(0.8, dtype=tf.float64),
        ),
    )

    kernel_rain_long = gpflow.kernels.Matern52(variance=2.0, active_dims=[2])
    kernel_rain_long.lengthscales = gpflow.Parameter(
        1.0,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.2, dtype=tf.float64),
            high=tf.constant(3.0, dtype=tf.float64),
        ),
    )

    kernel = time_kernel + kernel_rain_short + kernel_rain_long
    mean_scaled = float(scaler_Y.transform([[MEAN_VALUE_MM]])[0, 0])

    X_tr_tf = tf.convert_to_tensor(X_tr_sc, dtype=tf.float64)
    Y_tr_tf = tf.convert_to_tensor(Y_tr_sc, dtype=tf.float64)

    model = gpflow.models.GPR(
        data=(X_tr_tf, Y_tr_tf),
        kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(mean_scaled),
    )
    gpflow.set_trainable(model.mean_function, False)
    model.likelihood.variance = gpflow.Parameter(
        0.1,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.05, dtype=tf.float64),
            high=tf.constant(2.0, dtype=tf.float64),
        ),
    )

    stats = fit_gpflow_with_stats(model)
    return model, stats


def run_window(
    window: TimeWindow,
    tank_df: pd.DataFrame,
    rain_df: pd.DataFrame,
    force: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    print("\n" + "=" * 78)
    print(f"TANK LEVEL WINDOW: {window.window_id} ({window.label})")
    print("=" * 78)

    pkl_dir = TANK_RESULTS_DIR / "pickles"
    pkl_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = pkl_dir / f"{window.window_id}_Tank_GPR.pkl"

    if pkl_path.exists() and not force:
        print(f"  [Skip existing] {pkl_path.name}")
        payload = load_pickle(pkl_path)
    else:
        set_seeds(SEED)
        merged_train, merged_test, full_rain = extract_resampled_window(
            tank_df, rain_df, window, train_days=TRAIN_DAYS,
            interval_minutes=TIME_INTERVAL_MIN, rain_agg="mean",
        )
        t_origin = merged_train.index[0]
        optimal_lag, _ = find_optimal_rain_lag(merged_train, interval_minutes=TIME_INTERVAL_MIN)
        print(f"  Train={len(merged_train)}, Test={len(merged_test)}, Optimal rain lag={optimal_lag} min, Max test level={merged_test['target'].max():.1f} mm")

        X_tr, Y_tr, ts_tr = prepare_tank_features(merged_train, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)
        X_te, Y_te, ts_te = prepare_tank_features(merged_test, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)

        scaler_X, scaler_Y = StandardScaler(), StandardScaler()
        X_tr_sc = scaler_X.fit_transform(X_tr)
        Y_tr_sc = scaler_Y.fit_transform(Y_tr)
        X_te_sc = scaler_X.transform(X_te)

        model, opt_stats = build_and_fit_tank_gpr(X_tr_sc, Y_tr_sc, scaler_X.scale_[0], scaler_Y)
        t_train = opt_stats["train_time_sec"]

        pred_tr_c, _ = predict_gp_full(model, X_tr_sc, scaler_Y, min_val=MIN_LEVEL_MM, max_val=MAX_LEVEL_MM)
        pred_te_c, t_pred_c = predict_gp_full(model, X_te_sc, scaler_Y, min_val=MIN_LEVEL_MM, max_val=MAX_LEVEL_MM)
        prob_te_c = compute_exceedance_probability(pred_te_c, threshold=SPILL_LEVEL_MM)

        pred_tr_u, _ = predict_gp_full(model, X_tr_sc, scaler_Y, min_val=None, max_val=None)
        pred_te_u, t_pred_u = predict_gp_full(model, X_te_sc, scaler_Y, min_val=None, max_val=None)
        prob_te_u = compute_exceedance_probability(pred_te_u, threshold=SPILL_LEVEL_MM)

        payload = {
            "train": {
                "time": ts_tr,
                "actual": Y_tr.ravel(),
                "pred_constrained": pred_tr_c["mean"],
                "pred_unconstrained": pred_tr_u["mean"],
            },
            "test": {
                "time": ts_te,
                "actual": Y_te.ravel(),
                "constrained": {
                    "pred": pred_te_c["mean"],
                    "std": pred_te_c["std"],
                    "mu_raw": pred_te_c["mu_raw"],
                    "std_raw": pred_te_c["std_raw"],
                    "ci_low": pred_te_c["ci_low"],
                    "ci_high": pred_te_c["ci_high"],
                    "entropy_nats": pred_te_c["entropy_nats"],
                    "exceed_prob": prob_te_c,
                },
                "unconstrained": {
                    "pred": pred_te_u["mean"],
                    "std": pred_te_u["std"],
                    "mu_raw": pred_te_u["mu_raw"],
                    "std_raw": pred_te_u["std_raw"],
                    "ci_low": pred_te_u["ci_low"],
                    "ci_high": pred_te_u["ci_high"],
                    "entropy_nats": pred_te_u["entropy_nats"],
                    "exceed_prob": prob_te_u,
                },
            },
            "metrics_constrained": evaluate_probabilistic(Y_te, pred_te_c),
            "metrics_unconstrained": evaluate_probabilistic(Y_te, pred_te_u),
            "warnings_constrained": evaluate_early_warning(
                ts_te, Y_te, prob_te_c, spill_level=SPILL_LEVEL_MM, prob_thresholds=PROB_THRESHOLDS
            ),
            "warnings_unconstrained": evaluate_early_warning(
                ts_te, Y_te, prob_te_u, spill_level=SPILL_LEVEL_MM, prob_thresholds=PROB_THRESHOLDS
            ),
            "metadata": {
                "window_id": window.window_id,
                "label": window.label,
                "season": window.season,
                "regime": window.regime,
                "train_days": TRAIN_DAYS,
                "test_hours": window.test_hours,
                "optimal_lag_min": optimal_lag,
                "train_time_sec": t_train,
                "n_iter": opt_stats["n_iter"],
                "ms_per_iter": opt_stats["ms_per_iter"],
                "pred_time_constrained_sec": t_pred_c,
                "pred_time_unconstrained_sec": t_pred_u,
                "min_level_mm": MIN_LEVEL_MM,
                "max_level_mm": MAX_LEVEL_MM,
                "spill_level_mm": SPILL_LEVEL_MM,
            },
        }
        save_pickle(payload, pkl_path)

    metric_rows: List[Dict] = []
    warn_rows: List[Dict] = []
    meta = payload["metadata"]

    for variant, m_key, w_key, pt_key in [
        ("Constrained_[0,3800]", "metrics_constrained", "warnings_constrained", "pred_time_constrained_sec"),
        ("Unconstrained", "metrics_unconstrained", "warnings_unconstrained", "pred_time_unconstrained_sec"),
    ]:
        m = payload[m_key]
        row = {
            "Window_ID": window.window_id,
            "Label": window.label,
            "Season": window.season,
            "Variant": variant,
            "Train_Time_s": meta["train_time_sec"],
            "Pred_Time_s": meta[pt_key],
        }
        row.update(m)
        metric_rows.append(row)
        print(
            f"  [{variant:20s}] RMSE={m['RMSE']:6.1f} mm | MAE={m['MAE']:5.1f} mm | "
            f"Cov95={m['Coverage_95 (%)']:5.1f}% | H={m['Entropy (nats)']:5.3f} | CRPS={m['CRPS']:5.1f}"
        )

        for wr in payload[w_key]:
            wrow = {"Window_ID": window.window_id, "Label": window.label, "Variant": variant}
            wrow.update(wr)
            warn_rows.append(wrow)

    return metric_rows, warn_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tank-Level GPR & CSO exceedance evaluation.")
    parser.add_argument("--window", type=str, default=None, help="Optional single window_id to run.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing pickles.")
    args = parser.parse_args()

    save_hardware_info(TANK_RESULTS_DIR)
    tank_df = load_tank_series()
    rain_df = load_rain_series()

    windows = [ALL_WINDOWS_BY_ID[args.window]] if args.window else TEST_WINDOWS
    all_metrics: List[Dict] = []
    all_warnings: List[Dict] = []

    for w in windows:
        m_rows, w_rows = run_window(w, tank_df, rain_df, force=args.force)
        all_metrics.extend(m_rows)
        all_warnings.extend(w_rows)

    m_path = TANK_RESULTS_DIR / "tank_test_summary.csv"
    df_m = pd.DataFrame(all_metrics)
    if m_path.exists() and args.window is not None:
        old = pd.read_csv(m_path)
        df_m = pd.concat([old[~old["Window_ID"].isin(df_m["Window_ID"])], df_m], ignore_index=True)
    df_m.to_csv(m_path, index=False)

    w_path = TANK_RESULTS_DIR / "tank_warning_by_window.csv"
    df_w = pd.DataFrame(all_warnings)
    if w_path.exists() and args.window is not None:
        old = pd.read_csv(w_path)
        df_w = pd.concat([old[~old["Window_ID"].isin(df_w["Window_ID"])], df_w], ignore_index=True)
    df_w.to_csv(w_path, index=False)

    agg_rows = []
    for (variant, pt), grp in df_w.groupby(["Variant", "Prob_Threshold"]):
        tot_obs = int(grp["Obs_Events"].sum())
        tot_hits = int(grp["Hits"].sum())
        tot_misses = int(grp["Misses"].sum())
        tot_fa_ev = int(grp["False_Alarm_Events"].sum())
        tot_alarms = int(grp["Alarm_Events"].sum())
        tot_fa_steps = int(grp["False_Alarm_Steps"].sum())
        pod = (tot_hits / tot_obs * 100.0) if tot_obs > 0 else np.nan
        far = (tot_fa_ev / tot_alarms * 100.0) if tot_alarms > 0 else 0.0
        mean_lead = float(grp["Mean_Lead_Time_min"].dropna().mean()) if grp["Mean_Lead_Time_min"].notna().any() else np.nan
        agg_rows.append({
            "Variant": variant,
            "Prob_Threshold": pt,
            "Total_Obs_Events": tot_obs,
            "Total_Hits": tot_hits,
            "Total_Misses": tot_misses,
            "POD (%)": pod,
            "Total_False_Alarm_Events": tot_fa_ev,
            "FAR (%)": far,
            "Total_False_Alarm_Steps": tot_fa_steps,
            "Mean_Lead_Time_min": mean_lead,
        })
    agg_path = TANK_RESULTS_DIR / "tank_warning_summary.csv"
    pd.DataFrame(agg_rows).to_csv(agg_path, index=False)

    print(f"\nSaved tank metrics to: {m_path}")
    print(f"Saved per-window warnings to: {w_path}")
    print(f"Saved multi-event warning summary to: {agg_path}")


if __name__ == "__main__":
    main()
