"""
Run all WWTP inflow forecasting models across the 5 test windows (T1-T5):
  1. GPR_Naive           (unbounded SE kernel, zero mean)
  2. GPR_Kernel          (composite [Per * SE] + Mat1/2, zero mean, unbounded)
  3. GPR_Kernel_Mean     (composite kernel + SWMM DWF prior mean, unbounded)
  4. GPR_Constrained     (reuses GPR_Kernel_Mean + exact [0, 180] L/s truncation)
  5. SGPR_Constrained    (k-means SGPR, M=100, SWMM mean, exact [0, 180] L/s truncation)
  6. LSTM_Exogenous      (benchmark deep learning model, exogenous time + rain)
  7. XGBoost_Exogenous   (benchmark gradient-boosted trees, exogenous time + rain)

Outputs saved under:
  results/WWTP/pickles/<window_id>_<model_name>.pkl
  results/WWTP/wwtp_test_summary.csv
  results/WWTP/wwtp_test_aggregated.csv
  results/WWTP/hardware_and_env.json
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
    SWMM_MEAN_CSV,
    TEST_WINDOWS,
    WWTP_RESULTS_DIR,
    TimeWindow,
    evaluate_deterministic,
    evaluate_probabilistic,
    extract_resampled_window,
    find_optimal_rain_lag,
    fit_gpflow_with_stats,
    load_pickle,
    load_rain_series,
    load_wwtp_series,
    predict_gp_full,
    save_hardware_info,
    save_pickle,
)

SEED = 42
MIN_INFLOW = 0.0
MAX_INFLOW = 180.0
TIME_INTERVAL_MIN = 15
TRAIN_DAYS = 30


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_wwtp_features(
    merged_df: pd.DataFrame,
    t_origin: pd.Timestamp,
    full_rain_series: pd.Series,
    interval_minutes: int,
    lag_minutes: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    timestamps = merged_df.index
    time_feat = np.array([(ts - t_origin).total_seconds() / 60.0 for ts in timestamps]).reshape(-1, 1)
    win = max(1, int(lag_minutes / interval_minutes))
    rain_accum_full = full_rain_series.rolling(window=win).sum().fillna(0.0)
    rain_accum = rain_accum_full.reindex(timestamps).fillna(0.0).values.reshape(-1, 1)
    y = merged_df["target"].values.reshape(-1, 1)
    X = np.hstack((time_feat, rain_accum))
    return X, y, timestamps


def build_swmm_mean_function(
    swmm_df: pd.DataFrame,
    scaler_Y: StandardScaler,
    interval_minutes: int,
    train_average_inflow: float,
    time_mean: float,
    time_scale: float,
):
    step_sec = interval_minutes * 60
    mean_times = swmm_df["Time_Seconds"].values
    mean_values = swmm_df["Mean_WWTP_Inflow"].values
    target_times = np.arange(0, 24 * 60 * 60, step_sec)
    pattern = np.array([mean_values[np.argmin(np.abs(mean_times - t))] for t in target_times], dtype=np.float64)
    pattern_scaled_phys = pattern * (train_average_inflow / np.mean(pattern))
    pattern_std = scaler_Y.transform(pattern_scaled_phys.reshape(-1, 1)).reshape(-1)

    pattern_tensor = tf.constant(pattern_std, dtype=tf.float64)
    num_points = tf.cast(tf.shape(pattern_tensor)[0], tf.float64)
    mu = tf.cast(time_mean, tf.float64)
    sigma = tf.cast(time_scale, tf.float64)
    day_minutes = tf.constant(24.0 * 60.0, dtype=tf.float64)

    def _mean_func(X):
        t_physical = (X[:, 0] * sigma) + mu
        t_mod = tf.math.floormod(t_physical, day_minutes)
        indices = (t_mod / day_minutes) * (num_points - 1.0)
        val = tfp.math.interp_regular_1d_grid(
            x=indices,
            x_ref_min=0.0,
            x_ref_max=num_points - 1.0,
            y_ref=pattern_tensor,
            fill_value="extrapolate",
        )
        return tf.reshape(val, (-1, 1))

    return _mean_func


def build_wwtp_composite_kernel(time_std_dev: float):
    scaled_period = (24.0 * 60.0) / time_std_dev

    kernel_daily = gpflow.kernels.Periodic(
        gpflow.kernels.SquaredExponential(active_dims=[0], variance=1.0),
        period=scaled_period,
    )
    gpflow.set_trainable(kernel_daily.period, False)
    kernel_daily.base_kernel.lengthscales = gpflow.Parameter(
        0.01 if scaled_period / 24.0 < 0.01 < scaled_period / 3.0 else scaled_period / 12.0,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(scaled_period / 24.0, dtype=tf.float64),
            high=tf.constant(scaled_period / 3.0, dtype=tf.float64),
        ),
    )

    kernel_long_term = gpflow.kernels.RBF(variance=1.0, active_dims=[0])
    kernel_long_term.lengthscales = gpflow.Parameter(
        7.0 * scaled_period,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(2.0 * scaled_period, dtype=tf.float64),
            high=tf.constant(8.0 * scaled_period, dtype=tf.float64),
        ),
    )

    kernel_rain = gpflow.kernels.Matern12(variance=1.0, active_dims=[1])
    kernel_rain.lengthscales = gpflow.Parameter(
        0.5,
        transform=tfp.bijectors.Sigmoid(
            low=tf.constant(0.1, dtype=tf.float64),
            high=tf.constant(1.0, dtype=tf.float64),
        ),
    )

    return kernel_long_term * kernel_daily + kernel_rain


def fit_gpflow_model(model) -> Dict[str, float]:
    return fit_gpflow_with_stats(model)


def package_gp_result(
    window: TimeWindow,
    model_name: str,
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
    train_metrics = evaluate_probabilistic(y_train, pred_train)
    test_metrics = evaluate_probabilistic(y_test, pred_test)
    meta = {
        "window_id": window.window_id,
        "label": window.label,
        "season": window.season,
        "regime": window.regime,
        "model": model_name,
        "train_days": TRAIN_DAYS,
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


def run_lstm_wwtp(
    merged_train: pd.DataFrame,
    merged_test: pd.DataFrame,
    full_rain: pd.Series,
    optimal_lag: int,
    window: TimeWindow,
) -> Dict:
    set_seeds(SEED)

    def _feat(df: pd.DataFrame):
        ts = df.index
        tod = np.array([t.hour * 60 + t.minute for t in ts], dtype=np.float64)
        sin_t = np.sin(2.0 * np.pi * tod / 1440.0).reshape(-1, 1)
        cos_t = np.cos(2.0 * np.pi * tod / 1440.0).reshape(-1, 1)
        win = max(1, int(optimal_lag / TIME_INTERVAL_MIN))
        rain_acc = full_rain.rolling(window=win).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        return np.hstack((sin_t, cos_t, rain_acc)), df["target"].values.reshape(-1, 1), ts

    X_tr, Y_tr, ts_tr = _feat(merged_train)
    X_te, Y_te, ts_te = _feat(merged_test)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr)
    X_te_sc = scaler_X.transform(X_te)

    seq_len = 4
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
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred_te = scaler_Y.inverse_transform(model.predict(X_te_seq, verbose=0)).ravel()
    pred_time = time.perf_counter() - t1
    y_pred_tr = scaler_Y.inverse_transform(model.predict(X_tr_seq, verbose=0)).ravel()

    return {
        "train": {"time": ts_tr_seq, "actual": Y_tr[seq_len:].ravel(), "pred": y_pred_tr},
        "test": {"time": ts_te, "actual": Y_te.ravel(), "pred": y_pred_te},
        "metrics_train": evaluate_deterministic(Y_tr[seq_len:], y_pred_tr),
        "metrics_test": evaluate_deterministic(Y_te, y_pred_te),
        "metadata": {
            "window_id": window.window_id,
            "label": window.label,
            "season": window.season,
            "regime": window.regime,
            "model": "LSTM_Exogenous",
            "train_days": TRAIN_DAYS,
            "test_hours": window.test_hours,
            "optimal_lag_min": optimal_lag,
            "train_time_sec": train_time,
            "pred_time_sec": pred_time,
        },
    }


def run_xgboost_wwtp(
    merged_train: pd.DataFrame,
    merged_test: pd.DataFrame,
    full_rain: pd.Series,
    t_origin: pd.Timestamp,
    optimal_lag: int,
    window: TimeWindow,
) -> Dict:
    def _feat(df: pd.DataFrame):
        ts = df.index
        t_feat = np.array([(t - t_origin).total_seconds() / 60.0 for t in ts]).reshape(-1, 1)
        tod = np.array([t.hour * 60 + t.minute for t in ts], dtype=np.float64)
        sin_t = np.sin(2.0 * np.pi * tod / 1440.0).reshape(-1, 1)
        cos_t = np.cos(2.0 * np.pi * tod / 1440.0).reshape(-1, 1)
        win = max(1, int(optimal_lag / TIME_INTERVAL_MIN))
        rain_acc = full_rain.rolling(window=win).sum().fillna(0.0).reindex(ts).fillna(0.0).values.reshape(-1, 1)
        return np.hstack((t_feat, sin_t, cos_t, rain_acc)), df["target"].values.reshape(-1, 1), ts

    X_tr, Y_tr, ts_tr = _feat(merged_train)
    X_te, Y_te, ts_te = _feat(merged_test)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr).ravel()
    X_te_sc = scaler_X.transform(X_te)

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=SEED,
        objective="reg:squarederror",
    )
    t0 = time.perf_counter()
    model.fit(X_tr_sc, Y_tr_sc)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred_te = scaler_Y.inverse_transform(model.predict(X_te_sc).reshape(-1, 1)).ravel()
    pred_time = time.perf_counter() - t1
    y_pred_tr = scaler_Y.inverse_transform(model.predict(X_tr_sc).reshape(-1, 1)).ravel()

    return {
        "train": {"time": ts_tr, "actual": Y_tr.ravel(), "pred": y_pred_tr},
        "test": {"time": ts_te, "actual": Y_te.ravel(), "pred": y_pred_te},
        "metrics_train": evaluate_deterministic(Y_tr, y_pred_tr),
        "metrics_test": evaluate_deterministic(Y_te, y_pred_te),
        "metadata": {
            "window_id": window.window_id,
            "label": window.label,
            "season": window.season,
            "regime": window.regime,
            "model": "XGBoost_Exogenous",
            "train_days": TRAIN_DAYS,
            "test_hours": window.test_hours,
            "optimal_lag_min": optimal_lag,
            "train_time_sec": train_time,
            "pred_time_sec": pred_time,
        },
    }


def run_window(
    window: TimeWindow,
    wwtp_df: pd.DataFrame,
    rain_df: pd.DataFrame,
    swmm_df: pd.DataFrame,
    M_inducing: int = 100,
    n_restarts: int = 3,
    force: bool = False,
) -> List[Dict]:
    print("\n" + "=" * 78)
    print(f"WWTP TEST WINDOW: {window.window_id} ({window.label})")
    print("=" * 78)

    pkl_dir = WWTP_RESULTS_DIR / "pickles"
    pkl_dir.mkdir(parents=True, exist_ok=True)

    merged_train, merged_test, full_rain = extract_resampled_window(
        wwtp_df, rain_df, window, train_days=TRAIN_DAYS,
        interval_minutes=TIME_INTERVAL_MIN, rain_agg="sum",
    )
    t_origin = merged_train.index[0]
    optimal_lag, _ = find_optimal_rain_lag(merged_train, interval_minutes=TIME_INTERVAL_MIN)
    print(f"  Train samples={len(merged_train)}, Test samples={len(merged_test)}, Optimal rain lag={optimal_lag} min")

    X_tr, Y_tr, ts_tr = prepare_wwtp_features(merged_train, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)
    X_te, Y_te, ts_te = prepare_wwtp_features(merged_test, t_origin, full_rain, TIME_INTERVAL_MIN, optimal_lag)

    scaler_X, scaler_Y = StandardScaler(), StandardScaler()
    X_tr_sc = scaler_X.fit_transform(X_tr)
    Y_tr_sc = scaler_Y.fit_transform(Y_tr)
    X_te_sc = scaler_X.transform(X_te)

    X_tr_tf = tf.convert_to_tensor(X_tr_sc, dtype=tf.float64)
    Y_tr_tf = tf.convert_to_tensor(Y_tr_sc, dtype=tf.float64)
    avg_inflow = float(merged_train["target"].mean())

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
            "Optimal_Lag_min": optimal_lag,
            "Train_Time_s": meta["train_time_sec"],
            "Pred_Time_s": meta["pred_time_sec"],
            "N_Iter": meta.get("n_iter", np.nan),
            "ms_per_iter": meta.get("ms_per_iter", np.nan),
        }
        row.update(m)
        rows.append(row)
        print(
            f"  [{meta['model']:20s}] RMSE={m['RMSE']:6.2f} | MAE={m['MAE']:5.2f} | "
            f"Cov95={m['Coverage_95 (%)']:5.1f}% | H={m['Entropy (nats)']:5.3f} | "
            f"CRPS={m['CRPS']:5.2f} | train={meta['train_time_sec']:6.1f}s, pred={meta['pred_time_sec']:.3f}s"
        )

    p_naive = pkl_dir / f"{window.window_id}_GPR_Naive.pkl"
    if p_naive.exists() and not force:
        print(f"  [Skip existing] {p_naive.name}")
        _record(load_pickle(p_naive))
    else:
        set_seeds(SEED)
        m_naive = gpflow.models.GPR(data=(X_tr_tf, Y_tr_tf), kernel=gpflow.kernels.RBF(), mean_function=None)
        st = fit_gpflow_model(m_naive)
        pred_tr, _ = predict_gp_full(m_naive, X_tr_sc, scaler_Y)
        pred_te, t_pr = predict_gp_full(m_naive, X_te_sc, scaler_Y)
        res = package_gp_result(
            window, "GPR_Naive", ts_tr, Y_tr, pred_tr, ts_te, Y_te, pred_te,
            st["train_time_sec"], t_pr, optimal_lag,
            extra_meta={"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]},
        )
        save_pickle(res, p_naive)
        _record(res)

    p_kern = pkl_dir / f"{window.window_id}_GPR_Kernel.pkl"
    if p_kern.exists() and not force:
        print(f"  [Skip existing] {p_kern.name}")
        _record(load_pickle(p_kern))
    else:
        set_seeds(SEED)
        k = build_wwtp_composite_kernel(scaler_X.scale_[0])
        m_kern = gpflow.models.GPR(data=(X_tr_tf, Y_tr_tf), kernel=k, mean_function=None)
        st = fit_gpflow_model(m_kern)
        pred_tr, _ = predict_gp_full(m_kern, X_tr_sc, scaler_Y)
        pred_te, t_pr = predict_gp_full(m_kern, X_te_sc, scaler_Y)
        res = package_gp_result(
            window, "GPR_Kernel", ts_tr, Y_tr, pred_tr, ts_te, Y_te, pred_te,
            st["train_time_sec"], t_pr, optimal_lag,
            extra_meta={"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]},
        )
        save_pickle(res, p_kern)
        _record(res)

    p_mean = pkl_dir / f"{window.window_id}_GPR_Kernel_Mean.pkl"
    p_cons = pkl_dir / f"{window.window_id}_GPR_Constrained.pkl"
    if p_mean.exists() and p_cons.exists() and not force:
        print(f"  [Skip existing] {p_mean.name} & {p_cons.name}")
        _record(load_pickle(p_mean))
        _record(load_pickle(p_cons))
    else:
        set_seeds(SEED)
        k = build_wwtp_composite_kernel(scaler_X.scale_[0])
        mf = build_swmm_mean_function(
            swmm_df, scaler_Y, TIME_INTERVAL_MIN, avg_inflow, scaler_X.mean_[0], scaler_X.scale_[0]
        )
        m_mean = gpflow.models.GPR(data=(X_tr_tf, Y_tr_tf), kernel=k, mean_function=mf)
        st = fit_gpflow_model(m_mean)
        opt_meta = {"n_iter": st["n_iter"], "ms_per_iter": st["ms_per_iter"]}

        pred_tr_u, _ = predict_gp_full(m_mean, X_tr_sc, scaler_Y, min_val=None, max_val=None)
        pred_te_u, t_pr_u = predict_gp_full(m_mean, X_te_sc, scaler_Y, min_val=None, max_val=None)
        res_u = package_gp_result(
            window, "GPR_Kernel_Mean", ts_tr, Y_tr, pred_tr_u, ts_te, Y_te, pred_te_u,
            st["train_time_sec"], t_pr_u, optimal_lag, extra_meta=opt_meta,
        )
        save_pickle(res_u, p_mean)
        _record(res_u)

        pred_tr_c, _ = predict_gp_full(m_mean, X_tr_sc, scaler_Y, min_val=MIN_INFLOW, max_val=MAX_INFLOW)
        pred_te_c, t_pr_c = predict_gp_full(m_mean, X_te_sc, scaler_Y, min_val=MIN_INFLOW, max_val=MAX_INFLOW)
        res_c = package_gp_result(
            window, "GPR_Constrained", ts_tr, Y_tr, pred_tr_c, ts_te, Y_te, pred_te_c,
            st["train_time_sec"], t_pr_c, optimal_lag, extra_meta=opt_meta,
        )
        save_pickle(res_c, p_cons)
        _record(res_c)

    p_sgpr = pkl_dir / f"{window.window_id}_SGPR_Constrained_M{M_inducing}.pkl"
    if p_sgpr.exists() and not force:
        print(f"  [Skip existing] {p_sgpr.name}")
        _record(load_pickle(p_sgpr))
    else:
        num_ind = min(M_inducing, X_tr_sc.shape[0] // 2)
        best_sgpr = None
        best_loss = np.inf
        best_st: Dict[str, float] = {}
        total_restarts_time = 0.0

        for r in range(max(1, n_restarts)):
            r_seed = SEED + r * 101
            set_seeds(r_seed)
            t_init = time.perf_counter()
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
            init_dt = time.perf_counter() - t_init
            try:
                st = fit_gpflow_model(cand)
            except Exception as exc:
                print(f"    [SGPR restart {r+1}/{n_restarts} failed: {exc}]")
                continue
            run_dt = init_dt + st["train_time_sec"]
            total_restarts_time += run_dt
            if np.isfinite(st["final_loss"]) and st["final_loss"] < best_loss:
                best_loss = st["final_loss"]
                best_sgpr = cand
                best_st = dict(st)
                best_st["single_run_time_sec"] = run_dt

        if best_sgpr is None:
            raise RuntimeError(f"All {n_restarts} WWTP SGPR restarts failed for {window.window_id}.")

        pred_tr_s, _ = predict_gp_full(best_sgpr, X_tr_sc, scaler_Y, min_val=MIN_INFLOW, max_val=MAX_INFLOW)
        pred_te_s, t_pr_s = predict_gp_full(best_sgpr, X_te_sc, scaler_Y, min_val=MIN_INFLOW, max_val=MAX_INFLOW)

        Z_opt_phys = scaler_X.inverse_transform(best_sgpr.inducing_variable.Z.numpy())
        ip_timestamps = pd.DatetimeIndex([t_origin + pd.Timedelta(minutes=float(m)) for m in Z_opt_phys[:, 0]])
        ip_dict = {"timestamps": ip_timestamps, "rain": Z_opt_phys[:, 1], "M": num_ind}

        res_s = package_gp_result(
            window, f"SGPR_Constrained_M{M_inducing}", ts_tr, Y_tr, pred_tr_s, ts_te, Y_te, pred_te_s,
            best_st["single_run_time_sec"], t_pr_s, optimal_lag,
            extra_meta={
                "M": num_ind,
                "n_restarts": n_restarts,
                "total_restarts_time_sec": total_restarts_time,
                "n_iter": best_st["n_iter"],
                "ms_per_iter": best_st["ms_per_iter"],
                "best_neg_elbo": best_loss,
            },
            inducing_points=ip_dict,
        )
        save_pickle(res_s, p_sgpr)
        _record(res_s)

    p_lstm = pkl_dir / f"{window.window_id}_LSTM_Exogenous.pkl"
    if p_lstm.exists() and not force:
        print(f"  [Skip existing] {p_lstm.name}")
        _record(load_pickle(p_lstm))
    else:
        res_lstm = run_lstm_wwtp(merged_train, merged_test, full_rain, optimal_lag, window)
        save_pickle(res_lstm, p_lstm)
        _record(res_lstm)

    p_xgb = pkl_dir / f"{window.window_id}_XGBoost_Exogenous.pkl"
    if p_xgb.exists() and not force:
        print(f"  [Skip existing] {p_xgb.name}")
        _record(load_pickle(p_xgb))
    else:
        res_xgb = run_xgboost_wwtp(merged_train, merged_test, full_rain, t_origin, optimal_lag, window)
        save_pickle(res_xgb, p_xgb)
        _record(res_xgb)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WWTP Revision 1 test experiments.")
    parser.add_argument("--window", type=str, default=None, help="Optional single window_id to run (e.g., T1_2019_Autumn).")
    parser.add_argument("--M", type=int, default=100, help="Number of inducing points for WWTP SGPR (selected on validation windows).")
    parser.add_argument("--restarts", type=int, default=3, help="Number of L-BFGS-B restarts for SGPR (best training ELBO kept).")
    parser.add_argument("--force", action="store_true", help="Re-run and overwrite existing pickle files.")
    args = parser.parse_args()

    save_hardware_info(WWTP_RESULTS_DIR)
    wwtp_df = load_wwtp_series()
    rain_df = load_rain_series()
    swmm_df = pd.read_csv(SWMM_MEAN_CSV)

    windows = [ALL_WINDOWS_BY_ID[args.window]] if args.window else TEST_WINDOWS
    all_rows: List[Dict] = []
    for w in windows:
        all_rows.extend(
            run_window(w, wwtp_df, rain_df, swmm_df, M_inducing=args.M, n_restarts=args.restarts, force=args.force)
        )

    summary_path = WWTP_RESULTS_DIR / "wwtp_test_summary.csv"
    new_df = pd.DataFrame(all_rows)
    if summary_path.exists() and args.window is not None:
        old_df = pd.read_csv(summary_path)
        old_df = old_df[~old_df["Window_ID"].isin(new_df["Window_ID"])]
        full_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        full_df = new_df

    full_df.to_csv(summary_path, index=False)
    print(f"\nSaved per-window summary to: {summary_path}")

    metric_cols = [
        "RMSE", "MAE", "Coverage_95 (%)", "MPIW_95",
        "Entropy (nats)", "CRPS", "NLPD (nats)", "Train_Time_s", "Pred_Time_s",
    ]
    agg = full_df.groupby("Model", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg_path = WWTP_RESULTS_DIR / "wwtp_test_aggregated.csv"
    agg.to_csv(agg_path)
    print(f"Saved aggregated summary to: {agg_path}")


if __name__ == "__main__":
    main()
