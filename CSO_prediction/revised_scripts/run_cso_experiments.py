"""
Run all direct CSO forecasting models across the 5 test windows (T1-T5):
  1. CSO_GPR_Naive              (30d, unbounded SE kernel, zero mean)
  2. CSO_GPR_Kernel             (30d, SE + Mat1/2 + Mat5/2, zero mean, unbounded)
  3. CSO_GPR_Kernel_Mean        (30d, composite kernel + constant 0 mean, unbounded)
  4. CSO_GPR_Constrained        (30d, reuses CSO_GPR_Kernel_Mean + exact [0, inf) truncation)
  5. CSO_SGPR_KMeans_30d        (30d, standard k-means SGPR, M=250 -> controlled ablation)
  6. CSO_SGPR_Stratified_30d    (30d, stratified 50-50 SGPR, M=250)
  7. CSO_SGPR_KMeans_90d        (90d, standard k-means SGPR, M=250 -> controlled ablation)
  8. CSO_SGPR_Stratified_90d    (90d, stratified 50-50 SGPR, M=250)
  9. CSO_LSTM_Exogenous         (30d, benchmark LSTM)
 10. CSO_XGBoost_Exogenous      (30d, benchmark XGBoost)

Outputs saved under:
  results/CSO/pickles/<window_id>_<model_name>.pkl
  results/CSO/cso_test_summary.csv
  results/CSO/cso_test_aggregated.csv
  results/CSO/hardware_and_env.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from scipy.cluster.vq import kmeans
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from xgboost import XGBRegressor

from revision_utils import (
    ALL_WINDOWS_BY_ID,
    CSO_RESULTS_DIR,
    TEST_WINDOWS,
    TimeWindow,
    evaluate_deterministic,
    evaluate_probabilistic,
    extract_resampled_window,
    find_optimal_rain_lag,
    fit_gpflow_with_stats,
    load_cso_series,
    load_pickle,
    load_rain_series,
    predict_gp_full,
    save_hardware_info,
    save_pickle,
)

SEED = 42
TIME_INTERVAL_MIN = 15
MIN_FLOW = 0.0
MAX_FLOW = None
MEAN_VALUE = 0.0
LONG_LAG_HOURS = 24


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_cso_features(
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
    rain_short = full_rain_series.rolling(window=win_short).sum().fillna(0.0).reindex(timestamps).fillna(0.0).values.reshape(-1, 1)

    win_long = max(1, int(long_lag_hours * 60 / interval_minutes))
    rain_long = full_rain_series.rolling(window=win_long).sum().fillna(0.0).reindex(timestamps).fillna(0.0).values.reshape(-1, 1)

    y = merged_df["target"].values.reshape(-1, 1)
    X = np.hstack((time_feat, rain_short, rain_long))
    return X, y, timestamps


def build_cso_composite_kernel(time_std_dev: float):
    scaled_period = (24.0 * 60.0) / time_std_dev

    time_kernel = gpflow.kernels.RBF(variance=1.0, active_dims=[0])
    time_kernel.lengthscales = gpflow.Parameter(
        7.0 * scaled_period,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(2.0 * scaled_period, dtype=tf.float64),
            high=tf.constant(14.0 * scaled_period, dtype=tf.float64),
        ),
    )

    kernel_rain_short = gpflow.kernels.Matern12(variance=1.0, active_dims=[1])
    kernel_rain_short.lengthscales = gpflow.Parameter(
        0.5,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.1, dtype=tf.float64),
            high=tf.constant(1.0, dtype=tf.float64),
        ),
    )

    kernel_rain_long = gpflow.kernels.Matern52(variance=1.0, active_dims=[2])
    kernel_rain_long.lengthscales = gpflow.Parameter(
        2.0,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.5, dtype=tf.float64),
            high=tf.constant(5.0, dtype=tf.float64),
        ),
    )

    return time_kernel + kernel_rain_short + kernel_rain_long


def set_bounded_noise(model, init_var: float = 0.1) -> None:
    model.likelihood.variance = gpflow.Parameter(
        init_var,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.05, dtype=tf.float64),
            high=tf.constant(2.0, dtype=tf.float64),
        ),
    )


def fit_gpflow_model(model) -> Dict[str, float]:
    return fit_gpflow_with_stats(model)


def initialize_kmeans_inducing_points(X_train: np.ndarray, total_M: int, seed: int = SEED) -> np.ndarray:
    np.random.seed(seed)
    Z, _ = kmeans(X_train, total_M)
    if len(Z) < total_M:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train), total_M - len(Z), replace=False)
        Z = np.vstack([Z, X_train[idx]])
    return Z[:total_M, :]


def initialize_stratified_inducing_points(
    X_train: np.ndarray,
    Y_train_scaled: np.ndarray,
    total_M: int,
    threshold_scaled: float,
    wet_ratio: float = 0.5,
    seed: int = SEED,
) -> np.ndarray:
    np.random.seed(seed)
    is_wet = (Y_train_scaled > threshold_scaled).flatten()
    X_wet = X_train[is_wet]
    X_dry = X_train[~is_wet]

    M_wet = int(round(total_M * wet_ratio))
    M_dry = total_M - M_wet

    if len(X_wet) > M_wet and M_wet > 0:
        Z_wet, _ = kmeans(X_wet, M_wet)
    elif len(X_wet) > 0 and M_wet > 0:
        Z_wet = X_wet
    else:
        Z_wet = np.empty((0, X_train.shape[1]))

    if len(X_dry) > M_dry and M_dry > 0:
        Z_dry, _ = kmeans(X_dry, M_dry)
    elif len(X_dry) > 0 and M_dry > 0:
        Z_dry = X_dry
    else:
        Z_dry = np.empty((0, X_train.shape[1]))

    Z_comb = np.vstack([Z_wet, Z_dry])
    if len(Z_comb) < total_M:
        rng = np.random.default_rng(seed)
        shortage = total_M - len(Z_comb)
        idx = rng.choice(len(X_train), shortage, replace=False)
        Z_comb = np.vstack([Z_comb, X_train[idx]])
    return Z_comb[:total_M, :]


def package_cso_gp_result(
    window: TimeWindow,
    model_name: str,
    train_days: int,
    ts_train: pd.DatetimeIndex,
    y_train: np.ndarray,
    pred_train: Dict[str, np.ndarray],
    ts_test: pd.DatetimeIndex,
    y_test: np.ndarray,
    pred_test: Dict[str, np.ndarray],
    train_time_sec: float,
    pred_time_sec: float,
    optimal_lag_min: int,
    extra_meta: Optional[Dict] = None,
    inducing_points: Optional[Dict] = None,
) -> Dict:
    train_metrics = evaluate_probabilistic(y_train, pred_train, include_peak=True)
    test_metrics = evaluate_probabilistic(y_test, pred_test, include_peak=True)
    meta = {
        "window_id": window.window_id,
        "label": window.label,
        "season": window.season,
        "regime": window.regime,
        "model": model_name,
        "train_days": train_days,
        "test_hours": window.test_hours,
        "optimal_lag_min": optimal_lag_min,
        "train_time_sec": train_time_sec,
        "pred_time_sec": pred_time_sec,
        "min_val": pred_test.get("min_val"),
        "max_val": pred_test.get("max_val"),
    }
    if extra_meta:
        meta.update(extra_meta)

    payload = {
        "train": {
            "time": ts_train,
            "actual": y_train.ravel(),
            "pred": pred_train["mean"],
            "std": pred_train["std"],
            "mu_raw": pred_train["mu_raw"],
            "std_raw": pred_train["std_raw"],
            "ci_low": pred_train["ci_low"],
            "ci_high": pred_train["ci_high"],
        },
        "test": {
            "time": ts_test,
            "actual": y_test.ravel(),
            "pred": pred_test["mean"],
            "std": pred_test["std"],
            "mu_raw": pred_test["mu_raw"],
            "std_raw": pred_test["std_raw"],
            "ci_low": pred_test["ci_low"],
            "ci_high": pred_test["ci_high"],
            "entropy_nats": pred_test["entropy_nats"],
        },
        "metrics_train": train_metrics,
        "metrics_test": test_metrics,
        "metadata": meta,
    }
    if inducing_points is not None:
        payload["inducing_points"] = inducing_points
    return payload


def run_cso_sgpr_variant(
    window: TimeWindow,
    cso_df: pd.DataFrame,
    rain_df: pd.DataFrame,
    train_days: int,
    strategy: str,
    M_inducing: int,
    wet_ratio: float = 0.5,
    n_restarts: int = 3,
) -> Dict:
    merged_train, merged_test, full_rain = extract_resampled_window(
        cso_df, rain_df, window, train_days=train_days,
        interval_minutes=TIME_INTERVAL_MIN, rain_agg="mean",
    )
    t_origin = merged_train.index[0]
    optimal_lag, _ = find_optimal_rain_lag(merged_train, interval_minutes=TIME_INTERVAL_MIN)

    X_tr, Y_tr, ts_tr = prepare_cso_features(merged_train, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)
    X_te, Y_te, ts_te = prepare_cso_features(merged_test, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr)
    X_te_sc = scaler_X.transform(X_te)

    X_tr_tf = tf.convert_to_tensor(X_tr_sc, dtype=tf.float64)
    Y_tr_tf = tf.convert_to_tensor(Y_tr_sc, dtype=tf.float64)

    num_ind = min(M_inducing, X_tr_sc.shape[0] // 2)
    mean_sc = float(scaler_Y.transform([[MEAN_VALUE]])[0, 0])
    train_mean_cso = float(merged_train["target"].mean())
    thresh_sc = float(scaler_Y.transform([[train_mean_cso]])[0, 0])

    if strategy == "kmeans":
        model_name = f"CSO_SGPR_KMeans_{train_days}d_M{M_inducing}"
    elif strategy == "stratified":
        model_name = f"CSO_SGPR_Stratified_{train_days}d_M{M_inducing}"
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    noise_inits = [0.10, 0.25, 0.07, 0.50, 0.15]
    best_model = None
    best_loss = np.inf
    best_stats: Dict[str, float] = {}
    total_train_time = 0.0

    for r in range(max(1, n_restarts)):
        r_seed = SEED + r * 101
        set_seeds(r_seed)
        t_init = time.perf_counter()
        if strategy == "kmeans":
            Z_init = initialize_kmeans_inducing_points(X_tr_sc, num_ind, seed=r_seed)
        else:
            Z_init = initialize_stratified_inducing_points(
                X_tr_sc, Y_tr_sc, num_ind, thresh_sc, wet_ratio=wet_ratio, seed=r_seed
            )
        Z = tf.convert_to_tensor(Z_init, dtype=tf.float64)
        k = build_cso_composite_kernel(scaler_X.scale_[0])
        cand = gpflow.models.SGPR(
            data=(X_tr_tf, Y_tr_tf),
            inducing_variable=Z,
            kernel=k,
            mean_function=gpflow.mean_functions.Constant(mean_sc),
        )
        set_bounded_noise(cand, init_var=noise_inits[r % len(noise_inits)])
        gpflow.set_trainable(cand.inducing_variable, True)
        init_dt = time.perf_counter() - t_init

        try:
            stats = fit_gpflow_model(cand)
        except Exception as exc:
            print(f"    [Restart {r+1}/{n_restarts} failed: {exc}]")
            continue

        run_dt = init_dt + stats["train_time_sec"]
        total_train_time += run_dt
        if np.isfinite(stats["final_loss"]) and stats["final_loss"] < best_loss:
            best_loss = stats["final_loss"]
            best_model = cand
            best_stats = dict(stats)
            best_stats["single_run_time_sec"] = run_dt

    if best_model is None:
        raise RuntimeError(f"All {n_restarts} SGPR restarts failed for {window.window_id} {model_name}.")

    pred_tr, _ = predict_gp_full(best_model, X_tr_sc, scaler_Y, min_val=MIN_FLOW, max_val=MAX_FLOW)
    pred_te, t_pred = predict_gp_full(best_model, X_te_sc, scaler_Y, min_val=MIN_FLOW, max_val=MAX_FLOW)

    Z_opt_phys = scaler_X.inverse_transform(best_model.inducing_variable.Z.numpy())
    ip_timestamps = pd.DatetimeIndex([t_origin + pd.Timedelta(minutes=float(m)) for m in Z_opt_phys[:, 0]])
    ip_dict = {"timestamps": ip_timestamps, "M": num_ind, "strategy": strategy, "wet_ratio": wet_ratio}

    return package_cso_gp_result(
        window, model_name, train_days, ts_tr, Y_tr, pred_tr, ts_te, Y_te, pred_te,
        best_stats["single_run_time_sec"], t_pred, optimal_lag,
        extra_meta={
            "M": num_ind,
            "strategy": strategy,
            "wet_ratio": wet_ratio,
            "n_restarts": n_restarts,
            "total_restarts_time_sec": total_train_time,
            "n_iter": best_stats["n_iter"],
            "ms_per_iter": best_stats["ms_per_iter"],
            "best_neg_elbo": best_loss,
        },
        inducing_points=ip_dict,
    )


def run_cso_lstm(
    merged_train: pd.DataFrame,
    merged_test: pd.DataFrame,
    full_rain: pd.Series,
    optimal_lag: int,
    window: TimeWindow,
) -> Dict:
    set_seeds(SEED)

    def _feat(df: pd.DataFrame):
        ts = df.index
        w_s = max(1, int(optimal_lag / TIME_INTERVAL_MIN))
        w_l = max(1, int(LONG_LAG_HOURS * 60 / TIME_INTERVAL_MIN))
        r_s = full_rain.rolling(window=w_s).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        r_l = full_rain.rolling(window=w_l).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        return np.hstack((r_s, r_l)), df["target"].values.reshape(-1, 1), ts

    X_tr, Y_tr, ts_tr = _feat(merged_train)
    X_te, Y_te, ts_te = _feat(merged_test)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr)
    X_te_sc = scaler_X.transform(X_te)

    seq_len = 24
    X_tr_seq = np.array([X_tr_sc[i: i + seq_len] for i in range(len(X_tr_sc) - seq_len)])
    Y_tr_seq = Y_tr_sc[seq_len:]
    ts_tr_seq = ts_tr[seq_len:]

    X_cat = np.vstack([X_tr_sc[-seq_len:], X_te_sc])
    X_te_seq = np.array([X_cat[i: i + seq_len] for i in range(len(X_te_sc))])

    model = Sequential([
        LSTM(64, activation="relu", input_shape=(seq_len, X_tr_sc.shape[1]), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation="relu"),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    t0 = time.perf_counter()
    model.fit(X_tr_seq, Y_tr_seq, epochs=20, batch_size=64, validation_split=0.1, verbose=0)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred_te = scaler_Y.inverse_transform(model.predict(X_te_seq, verbose=0)).ravel()
    t_pred = time.perf_counter() - t1
    y_pred_tr = scaler_Y.inverse_transform(model.predict(X_tr_seq, verbose=0)).ravel()

    return {
        "train": {"time": ts_tr_seq, "actual": Y_tr[seq_len:].ravel(), "pred": y_pred_tr},
        "test": {"time": ts_te, "actual": Y_te.ravel(), "pred": y_pred_te},
        "metrics_train": evaluate_deterministic(Y_tr[seq_len:], y_pred_tr, include_peak=True),
        "metrics_test": evaluate_deterministic(Y_te, y_pred_te, include_peak=True),
        "metadata": {
            "window_id": window.window_id,
            "label": window.label,
            "season": window.season,
            "regime": window.regime,
            "model": "CSO_LSTM_Exogenous",
            "train_days": 30,
            "test_hours": window.test_hours,
            "optimal_lag_min": optimal_lag,
            "train_time_sec": t_train,
            "pred_time_sec": t_pred,
        },
    }


def run_cso_xgboost(
    merged_train: pd.DataFrame,
    merged_test: pd.DataFrame,
    full_rain: pd.Series,
    optimal_lag: int,
    window: TimeWindow,
) -> Dict:
    def _feat(df: pd.DataFrame):
        ts = df.index
        w_s = max(1, int(optimal_lag / TIME_INTERVAL_MIN))
        w_l = max(1, int(LONG_LAG_HOURS * 60 / TIME_INTERVAL_MIN))
        r_s = full_rain.rolling(window=w_s).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        r_l = full_rain.rolling(window=w_l).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        return np.hstack((r_s, r_l)), df["target"].values.reshape(-1, 1), ts

    X_tr, Y_tr, ts_tr = _feat(merged_train)
    X_te, Y_te, ts_te = _feat(merged_test)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr).ravel()
    X_te_sc = scaler_X.transform(X_te)

    model = XGBRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        random_state=SEED, objective="reg:squarederror",
    )
    t0 = time.perf_counter()
    model.fit(X_tr_sc, Y_tr_sc)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred_te = scaler_Y.inverse_transform(model.predict(X_te_sc).reshape(-1, 1)).ravel()
    t_pred = time.perf_counter() - t1
    y_pred_tr = scaler_Y.inverse_transform(model.predict(X_tr_sc).reshape(-1, 1)).ravel()

    return {
        "train": {"time": ts_tr, "actual": Y_tr.ravel(), "pred": y_pred_tr},
        "test": {"time": ts_te, "actual": Y_te.ravel(), "pred": y_pred_te},
        "metrics_train": evaluate_deterministic(Y_tr, y_pred_tr, include_peak=True),
        "metrics_test": evaluate_deterministic(Y_te, y_pred_te, include_peak=True),
        "metadata": {
            "window_id": window.window_id,
            "label": window.label,
            "season": window.season,
            "regime": window.regime,
            "model": "CSO_XGBoost_Exogenous",
            "train_days": 30,
            "test_hours": window.test_hours,
            "optimal_lag_min": optimal_lag,
            "train_time_sec": t_train,
            "pred_time_sec": t_pred,
        },
    }


def run_window(
    window: TimeWindow,
    cso_df: pd.DataFrame,
    rain_df: pd.DataFrame,
    M_inducing: int = 250,
    wet_ratio: float = 0.5,
    n_restarts: int = 3,
    force: bool = False,
) -> List[Dict]:
    print("\n" + "=" * 78)
    print(f"CSO TEST WINDOW: {window.window_id} ({window.label})")
    print("=" * 78)

    pkl_dir = CSO_RESULTS_DIR / "pickles"
    pkl_dir.mkdir(parents=True, exist_ok=True)

    merged_train, merged_test, full_rain = extract_resampled_window(
        cso_df, rain_df, window, train_days=30,
        interval_minutes=TIME_INTERVAL_MIN, rain_agg="mean",
    )
    t_origin = merged_train.index[0]
    optimal_lag, _ = find_optimal_rain_lag(merged_train, interval_minutes=TIME_INTERVAL_MIN)
    print(f"  30d Train={len(merged_train)}, Test={len(merged_test)}, Optimal short lag={optimal_lag} min, Test peak CSO={merged_test['target'].max():.1f} L/s")

    X_tr, Y_tr, ts_tr = prepare_cso_features(merged_train, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)
    X_te, Y_te, ts_te = prepare_cso_features(merged_test, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr)
    X_te_sc = scaler_X.transform(X_te)

    X_tr_tf = tf.convert_to_tensor(X_tr_sc, dtype=tf.float64)
    Y_tr_tf = tf.convert_to_tensor(Y_tr_sc, dtype=tf.float64)

    rows: List[Dict] = []

    def _record(payload: Dict) -> None:
        m = payload["metrics_test"]
        meta = payload["metadata"]
        row = {
            "Window_ID": window.window_id,
            "Label": window.label,
            "Season": window.season,
            "Regime": window.regime,
            "Model": meta["model"],
            "Train_Days": meta["train_days"],
            "Optimal_Lag_min": meta["optimal_lag_min"],
            "Train_Time_s": meta["train_time_sec"],
            "Pred_Time_s": meta["pred_time_sec"],
            "N_Iter": meta.get("n_iter", np.nan),
            "ms_per_iter": meta.get("ms_per_iter", np.nan),
        }
        row.update(m)
        rows.append(row)
        pe_str = f"{m['Peak_Error (%)']:5.1f}%" if np.isfinite(m["Peak_Error (%)"]) else "  N/A "
        print(
            f"  [{meta['model']:30s}] RMSE={m['RMSE']:6.2f} | PeakErr={pe_str} | "
            f"Cov95={m['Coverage_95 (%)']:5.1f}% | H={m['Entropy (nats)']:5.3f} | "
            f"CRPS={m['CRPS']:5.2f} | FA_steps={int(m['False_Alarm_Steps']):3d} | "
            f"train={meta['train_time_sec']:6.1f}s"
        )

    p_naive = pkl_dir / f"{window.window_id}_CSO_GPR_Naive.pkl"
    if p_naive.exists() and not force:
        _record(load_pickle(p_naive))
    else:
        set_seeds(SEED)
        m_naive = gpflow.models.GPR(data=(X_tr_tf, Y_tr_tf), kernel=gpflow.kernels.RBF(), mean_function=None)
        st = fit_gpflow_model(m_naive)
        pred_tr, _ = predict_gp_full(m_naive, X_tr_sc, scaler_Y)
        pred_te, t_pr = predict_gp_full(m_naive, X_te_sc, scaler_Y)
        res = package_cso_gp_result(
            window, "CSO_GPR_Naive", 30, ts_tr, Y_tr, pred_tr, ts_te, Y_te, pred_te,
            st["train_time_sec"], t_pr, optimal_lag,
            extra_meta={"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]},
        )
        save_pickle(res, p_naive)
        _record(res)

    p_kern = pkl_dir / f"{window.window_id}_CSO_GPR_Kernel.pkl"
    if p_kern.exists() and not force:
        _record(load_pickle(p_kern))
    else:
        set_seeds(SEED)
        k = build_cso_composite_kernel(scaler_X.scale_[0])
        m_kern = gpflow.models.GPR(data=(X_tr_tf, Y_tr_tf), kernel=k, mean_function=None)
        set_bounded_noise(m_kern)
        st = fit_gpflow_model(m_kern)
        pred_tr, _ = predict_gp_full(m_kern, X_tr_sc, scaler_Y)
        pred_te, t_pr = predict_gp_full(m_kern, X_te_sc, scaler_Y)
        res = package_cso_gp_result(
            window, "CSO_GPR_Kernel", 30, ts_tr, Y_tr, pred_tr, ts_te, Y_te, pred_te,
            st["train_time_sec"], t_pr, optimal_lag,
            extra_meta={"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]},
        )
        save_pickle(res, p_kern)
        _record(res)

    p_mean = pkl_dir / f"{window.window_id}_CSO_GPR_Kernel_Mean.pkl"
    p_cons = pkl_dir / f"{window.window_id}_CSO_GPR_Constrained.pkl"
    if p_mean.exists() and p_cons.exists() and not force:
        _record(load_pickle(p_mean))
        _record(load_pickle(p_cons))
    else:
        set_seeds(SEED)
        k = build_cso_composite_kernel(scaler_X.scale_[0])
        mean_sc = float(scaler_Y.transform([[MEAN_VALUE]])[0, 0])
        m_mean = gpflow.models.GPR(
            data=(X_tr_tf, Y_tr_tf), kernel=k, mean_function=gpflow.mean_functions.Constant(mean_sc)
        )
        set_bounded_noise(m_mean)
        st = fit_gpflow_model(m_mean)
        opt_meta = {"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]}

        pred_tr_u, _ = predict_gp_full(m_mean, X_tr_sc, scaler_Y, min_val=None, max_val=None)
        pred_te_u, t_pr_u = predict_gp_full(m_mean, X_te_sc, scaler_Y, min_val=None, max_val=None)
        res_u = package_cso_gp_result(
            window, "CSO_GPR_Kernel_Mean", 30, ts_tr, Y_tr, pred_tr_u, ts_te, Y_te, pred_te_u,
            st["train_time_sec"], t_pr_u, optimal_lag, extra_meta=opt_meta,
        )
        save_pickle(res_u, p_mean)
        _record(res_u)

        pred_tr_c, _ = predict_gp_full(m_mean, X_tr_sc, scaler_Y, min_val=MIN_FLOW, max_val=MAX_FLOW)
        pred_te_c, t_pr_c = predict_gp_full(m_mean, X_te_sc, scaler_Y, min_val=MIN_FLOW, max_val=MAX_FLOW)
        res_c = package_cso_gp_result(
            window, "CSO_GPR_Constrained", 30, ts_tr, Y_tr, pred_tr_c, ts_te, Y_te, pred_te_c,
            st["train_time_sec"], t_pr_c, optimal_lag, extra_meta=opt_meta,
        )
        save_pickle(res_c, p_cons)
        _record(res_c)

    for train_days, strategy in [(30, "kmeans"), (30, "stratified"), (90, "kmeans"), (90, "stratified")]:
        tag = "KMeans" if strategy == "kmeans" else "Stratified"
        p_sgpr = pkl_dir / f"{window.window_id}_CSO_SGPR_{tag}_{train_days}d_M{M_inducing}.pkl"
        if p_sgpr.exists() and not force:
            _record(load_pickle(p_sgpr))
        else:
            res_s = run_cso_sgpr_variant(
                window, cso_df, rain_df, train_days, strategy, M_inducing, wet_ratio, n_restarts=n_restarts
            )
            save_pickle(res_s, p_sgpr)
            _record(res_s)

    p_lstm = pkl_dir / f"{window.window_id}_CSO_LSTM_Exogenous.pkl"
    if p_lstm.exists() and not force:
        _record(load_pickle(p_lstm))
    else:
        res_lstm = run_cso_lstm(merged_train, merged_test, full_rain, optimal_lag, window)
        save_pickle(res_lstm, p_lstm)
        _record(res_lstm)

    p_xgb = pkl_dir / f"{window.window_id}_CSO_XGBoost_Exogenous.pkl"
    if p_xgb.exists() and not force:
        _record(load_pickle(p_xgb))
    else:
        res_xgb = run_cso_xgboost(merged_train, merged_test, full_rain, optimal_lag, window)
        save_pickle(res_xgb, p_xgb)
        _record(res_xgb)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSO Revision 1 test experiments.")
    parser.add_argument("--window", type=str, default=None, help="Optional single window_id to run.")
    parser.add_argument("--M", type=int, default=250, help="Number of inducing points for CSO SGPR.")
    parser.add_argument("--wet_ratio", type=float, default=0.5, help="Fraction of inducing points allocated to wet periods.")
    parser.add_argument("--restarts", type=int, default=3, help="Number of L-BFGS-B restarts for SGPR (best training ELBO kept).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing pickle files.")
    args = parser.parse_args()

    save_hardware_info(CSO_RESULTS_DIR)
    cso_df = load_cso_series()
    rain_df = load_rain_series()

    windows = [ALL_WINDOWS_BY_ID[args.window]] if args.window else TEST_WINDOWS
    all_rows: List[Dict] = []
    for w in windows:
        all_rows.extend(
            run_window(w, cso_df, rain_df, M_inducing=args.M, wet_ratio=args.wet_ratio, n_restarts=args.restarts, force=args.force)
        )

    summary_path = CSO_RESULTS_DIR / "cso_test_summary.csv"
    new_df = pd.DataFrame(all_rows)
    if summary_path.exists() and args.window is not None:
        old_df = pd.read_csv(summary_path)
        old_df = old_df[~old_df["Window_ID"].isin(new_df["Window_ID"])]
        full_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        full_df = new_df
    full_df.to_csv(summary_path, index=False)
    print(f"\nSaved CSO per-window summary to: {summary_path}")

    metric_cols = [
        "RMSE", "MAE", "Coverage_95 (%)", "MPIW_95", "Entropy (nats)",
        "CRPS", "NLPD (nats)", "Peak_Error (%)", "False_Alarm_Steps",
        "Train_Time_s", "Pred_Time_s",
    ]
    agg = full_df.groupby("Model", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg_path = CSO_RESULTS_DIR / "cso_test_aggregated.csv"
    agg.to_csv(agg_path)
    print(f"Saved CSO aggregated summary to: {agg_path}")


if __name__ == "__main__":
    main()
