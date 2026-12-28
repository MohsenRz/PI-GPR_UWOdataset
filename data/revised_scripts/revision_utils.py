"""
Shared configuration, multi-year UWO data loading, window assumptions,
probabilistic metrics, and checkpoint helpers for the revised SERRA experiments.

Key features:
  1. Differential entropy computed with natural logarithm (np.log -> nats),
     matching Eq. (14) for unbounded GPs and evaluated directly from the exact
     truncated Gaussian posterior (scipy.stats.truncnorm) for constrained GPs.
  2. Exact 95% Highest Posterior Density (HPD) credible intervals for truncated
     Gaussian posteriors, alongside Continuous Ranked Probability Score (CRPS).
  3. Separate wall-clock training time and prediction time (seconds) plus
     hardware metadata recorded for every model run.
  4. Five non-overlapping 5-day test windows (T1-T5: 2 main + 3 additional) and
     two strictly independent validation windows (V1, V2), all excluding the
     August 2020 WWTP inlet-upgrade period and free of overlap even for 90-day
     CSO training histories.

Author: Mohsen Rezaee
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm, truncnorm

# =============================================================================
# PATHS (resolved relative to repository root)
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]                  # .../model_Faf
RESULTS_ROOT = REPO_ROOT / "results"               # .../model_Faf/results
DATA_ROOT = REPO_ROOT / "data" / "RAW_data" / "pickled_data"
SWMM_MEAN_CSV = REPO_ROOT / "data" / "faf_model" / "DWF_Mean_Function_WWTP_in_Seconds.csv"

WWTP_RESULTS_DIR = RESULTS_ROOT / "WWTP"
CSO_RESULTS_DIR = RESULTS_ROOT / "CSO"
TANK_RESULTS_DIR = RESULTS_ROOT / "CSO" / "tank"

# =============================================================================
# WINDOW DEFINITIONS (All 100% complete, zero overlap even for 90d history,
# strictly excluding August 2020 WWTP inlet control upgrade)
# =============================================================================
@dataclass(frozen=True)
class TimeWindow:
    window_id: str
    label: str
    role: str              # "main_test", "extra_test", "validation"
    season: str
    regime: str            # "pre_upgrade" or "post_upgrade"
    test_start: str        # inclusive start of 5-day (120 h) test window
    test_hours: int = 120  # 5 full days

    def get_bounds(self, train_days: int = 30) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        t_split = pd.Timestamp(self.test_start)
        t_train_start = t_split - pd.Timedelta(days=train_days)
        t_test_end = t_split + pd.Timedelta(hours=self.test_hours)
        return t_train_start, t_split, t_test_end


TEST_WINDOWS: List[TimeWindow] = [
    TimeWindow(
        window_id="T1_2019_Autumn",
        label="2019 Autumn (Main 1)",
        role="main_test",
        season="Autumn",
        regime="pre_upgrade",
        test_start="2019-10-30 00:00:00",
    ),
    TimeWindow(
        window_id="T2_2021_Spring",
        label="2021 Spring (Main 2)",
        role="main_test",
        season="Spring",
        regime="post_upgrade",
        test_start="2021-05-10 00:00:00",
    ),
    TimeWindow(
        window_id="T3_2020_Winter",
        label="2020 Winter (Feb 25-29)",
        role="extra_test",
        season="Winter",
        regime="pre_upgrade",
        test_start="2020-02-25 00:00:00",  # 5 full days: Feb 25-29 (leap year)
    ),
    TimeWindow(
        window_id="T4_2020_Summer",
        label="2020 Summer",
        role="extra_test",
        season="Summer",
        regime="pre_upgrade",
        test_start="2020-06-16 00:00:00",
    ),
    TimeWindow(
        window_id="T5_2021_LateSummer",
        label="2021 Late Summer",
        role="extra_test",
        season="Late Summer",
        regime="post_upgrade",
        test_start="2021-09-14 00:00:00",
    ),
]

VAL_WINDOWS: List[TimeWindow] = [
    TimeWindow(
        window_id="V1_2019_Summer",
        label="Val 1: 2019 Summer (pre-upgrade)",
        role="validation",
        season="Summer",
        regime="pre_upgrade",
        test_start="2019-06-14 00:00:00",
    ),
    TimeWindow(
        window_id="V2_2021_Winter",
        label="Val 2: 2021 Winter (post-upgrade)",
        role="validation",
        season="Winter",
        regime="post_upgrade",
        test_start="2021-12-25 00:00:00",
    ),
]

ALL_WINDOWS_BY_ID: Dict[str, TimeWindow] = {
    w.window_id: w for w in (TEST_WINDOWS + VAL_WINDOWS)
}


# =============================================================================
# HARDWARE & ENVIRONMENT LOGGING
# =============================================================================
def get_hardware_info() -> Dict[str, str]:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": str(os.cpu_count()),
        "python_version": platform.python_version(),
    }
    try:
        import psutil  # type: ignore
        info["ram_gb"] = f"{psutil.virtual_memory().total / (1024 ** 3):.1f}"
    except Exception:
        info["ram_gb"] = "unknown"
    try:
        import tensorflow as tf
        info["tensorflow_version"] = tf.__version__
        gpus = tf.config.list_physical_devices("GPU")
        info["gpu_devices"] = str([g.name for g in gpus]) if gpus else "CPU only"
    except Exception:
        info["tensorflow_version"] = "not imported"
    try:
        import gpflow
        info["gpflow_version"] = gpflow.__version__
    except Exception:
        info["gpflow_version"] = "not imported"
    return info


def save_hardware_info(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "hardware_and_env.json", "w", encoding="utf-8") as f:
        json.dump(get_hardware_info(), f, indent=2)


# =============================================================================
# MULTI-YEAR DATA LOADING (handles windows crossing year boundaries seamlessly)
# =============================================================================
_SENSOR_CACHE: Dict[str, pd.DataFrame] = {}


def _load_multiyear_sensor(sensor_key: str, folder: str, filename_pattern: str) -> pd.DataFrame:
    if sensor_key in _SENSOR_CACHE:
        return _SENSOR_CACHE[sensor_key]
    frames = []
    for year in (2019, 2020, 2021):
        fpath = DATA_ROOT / folder / filename_pattern.format(year=year)
        if not fpath.exists():
            raise FileNotFoundError(f"Expected pickled sensor file not found: {fpath}")
        df = pd.read_pickle(fpath)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp").sort_index()
        frames.append(df)
    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="first")]
    _SENSOR_CACHE[sensor_key] = full
    return full


def load_wwtp_series() -> pd.DataFrame:
    return _load_multiyear_sensor(
        "wwtp",
        "inflow_WWTP",
        "sensor_bf_plsZUL1100_inflow_ara_{year}-01-01_to_{year}-12-31.pkl",
    )


def load_cso_series() -> pd.DataFrame:
    return _load_multiyear_sensor(
        "cso",
        "overflow_to_CSO",
        "sensor_bf_plsRKBA1101_rubbasin_ara_{year}-01-01_to_{year}-12-31.pkl",
    )


def load_tank_series() -> pd.DataFrame:
    return _load_multiyear_sensor(
        "tank",
        "RB59_retention_tank_water_level",
        "sensor_bl_plsRKBA1201_rubbasin_ara_{year}-01-01_to_{year}-12-31.pkl",
    )


def load_rain_series() -> pd.DataFrame:
    return _load_multiyear_sensor(
        "rain",
        "precipitation",
        "sensor_bn_r02_school_chatzenrainstr_{year}_cleaned.pkl",
    )


def extract_resampled_window(
    target_df: pd.DataFrame,
    rain_df: pd.DataFrame,
    window: TimeWindow,
    train_days: int = 30,
    interval_minutes: int = 15,
    rain_agg: str = "sum",
    rain_buffer_hours: int = 24,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Slice and resample target & rainfall series cleanly.
    Also returns a continuous full_rain_series (starting `rain_buffer_hours`
    before train_start through test_end) so rolling rainfall accumulations have
    no boundary cold-start artifacts at the train/test split.
    """
    t_train_start, t_split, t_test_end = window.get_bounds(train_days=train_days)
    rule = f"{interval_minutes}min"

    rain_buf = rain_df.loc[t_train_start - pd.Timedelta(hours=rain_buffer_hours): t_test_end]
    if rain_agg == "sum":
        full_rain = rain_buf.iloc[:, 0].resample(rule).sum().fillna(0.0)
    elif rain_agg == "mean":
        full_rain = rain_buf.iloc[:, 0].resample(rule).mean().fillna(0.0)
    else:
        raise ValueError(f"Unsupported rain_agg: {rain_agg}")

    tgt_tr = target_df.loc[t_train_start: t_split - pd.Timedelta(minutes=1)].iloc[:, 0].resample(rule).mean()
    tgt_te = target_df.loc[t_split: t_test_end - pd.Timedelta(minutes=1)].iloc[:, 0].resample(rule).mean()

    rain_tr = full_rain.reindex(tgt_tr.index)
    rain_te = full_rain.reindex(tgt_te.index)

    merged_train = pd.DataFrame({"target": tgt_tr, "precipitation": rain_tr}).dropna()
    merged_test = pd.DataFrame({"target": tgt_te, "precipitation": rain_te}).dropna()
    return merged_train, merged_test, full_rain


def find_optimal_rain_lag(
    merged_train: pd.DataFrame,
    interval_minutes: int = 15,
    max_lag_hours: int = 2,
    lag_step_minutes: int = 15,
) -> Tuple[int, Dict[int, float]]:
    """Cross-correlation between training target and rolling accumulated rain."""
    y = merged_train["target"].values
    p = merged_train["precipitation"].values
    correlations: Dict[int, float] = {}
    for lag_min in range(0, max_lag_hours * 60 + 1, lag_step_minutes):
        win = max(1, int(lag_min / interval_minutes))
        rain_acc = pd.Series(p).rolling(window=win).sum().fillna(0.0).values
        valid = ~(np.isnan(y) | np.isnan(rain_acc))
        if valid.sum() > 2 and np.std(y[valid]) > 0 and np.std(rain_acc[valid]) > 0:
            corr = float(np.corrcoef(y[valid], rain_acc[valid])[0, 1])
        else:
            corr = 0.0
        correlations[lag_min] = corr
    optimal_lag = max(correlations, key=correlations.get)
    return optimal_lag, correlations


# =============================================================================
# EXACT PROBABILISTIC PREDICTION & METRICS (Unbounded & Truncated Gaussian)
# =============================================================================
def compute_posterior_summary(
    mu_raw: np.ndarray,
    std_raw: np.ndarray,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Given raw Gaussian predictive mean & std (1D or (N, 1)), returns exact
    mean, std, 95% HPD credible interval [ci_low, ci_high], and pointwise
    differential entropy (in NATS).
    """
    mu = np.asarray(mu_raw, dtype=np.float64).ravel()
    sigma = np.maximum(np.asarray(std_raw, dtype=np.float64).ravel(), 1e-8)

    if min_val is None and max_val is None:
        ci_low = mu - 1.96 * sigma
        ci_high = mu + 1.96 * sigma
        entropy_nats = 0.5 * np.log(2.0 * np.pi * np.e * (sigma ** 2))
        return {
            "mu_raw": mu,
            "std_raw": sigma,
            "mean": mu.copy(),
            "std": sigma.copy(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "entropy_nats": entropy_nats,
            "min_val": None,
            "max_val": None,
        }

    a = np.full_like(mu, -np.inf) if min_val is None else (min_val - mu) / sigma
    b = np.full_like(mu, np.inf) if max_val is None else (max_val - mu) / sigma

    mean_tr = np.empty_like(mu)
    std_tr = np.empty_like(mu)
    ci_low = np.empty_like(mu)
    ci_high = np.empty_like(mu)
    ent_tr = np.empty_like(mu)

    for i in range(len(mu)):
        ai, bi, mui, si = float(a[i]), float(b[i]), float(mu[i]), float(sigma[i])
        if ai > 30.0 and np.isfinite(ai):
            val = float(min_val)
            mean_tr[i] = val
            std_tr[i] = 1e-6
            ci_low[i] = val
            ci_high[i] = val
            ent_tr[i] = 0.5 * np.log(2.0 * np.pi * np.e * (1e-6 ** 2))
            continue
        if bi < -30.0 and np.isfinite(bi):
            val = float(max_val)
            mean_tr[i] = val
            std_tr[i] = 1e-6
            ci_low[i] = val
            ci_high[i] = val
            ent_tr[i] = 0.5 * np.log(2.0 * np.pi * np.e * (1e-6 ** 2))
            continue

        dist = truncnorm(a=ai, b=bi, loc=mui, scale=si)
        m_val = float(dist.mean())
        s_val = float(dist.std())
        h_val = float(dist.entropy())

        # Exact 95% Highest Posterior Density (HPD) credible interval on [min_val, max_val].
        if (min_val is not None) and (mui <= min_val) and (max_val is None or bi > 4.0):
            q_lo = float(min_val)
            q_hi = float(dist.ppf(0.95))
        elif (max_val is not None) and (mui >= max_val) and (min_val is None or ai < -4.0):
            q_lo = float(dist.ppf(0.05))
            q_hi = float(max_val)
        elif (min_val is None or ai < -4.0) and (max_val is None or bi > 4.0):
            q_lo = float(dist.ppf(0.025))
            q_hi = float(dist.ppf(0.975))
        else:
            def _interval_width(alpha: float) -> float:
                lo_c = float(min_val) if (min_val is not None and alpha <= 1e-12) else float(dist.ppf(alpha))
                hi_c = float(max_val) if (max_val is not None and alpha >= 0.05 - 1e-12) else float(dist.ppf(alpha + 0.95))
                return hi_c - lo_c

            res_opt = minimize_scalar(_interval_width, bounds=(0.0, 0.05), method="bounded", options={"xatol": 1e-6})
            alpha_star = float(res_opt.x)
            cand_alphas = [0.0, alpha_star, 0.05]
            alpha_best = min(cand_alphas, key=_interval_width)
            q_lo = float(min_val) if (min_val is not None and alpha_best <= 1e-8) else float(dist.ppf(alpha_best))
            q_hi = float(max_val) if (max_val is not None and alpha_best >= 0.05 - 1e-8) else float(dist.ppf(alpha_best + 0.95))

        if not np.isfinite(m_val) or not np.isfinite(s_val):
            m_val = float(np.clip(mui, min_val if min_val is not None else -np.inf,
                                  max_val if max_val is not None else np.inf))
            s_val = si
        if not np.isfinite(q_lo):
            q_lo = float(min_val) if min_val is not None else mui - 1.96 * si
        if not np.isfinite(q_hi):
            q_hi = float(max_val) if max_val is not None else mui + 1.96 * si
        if not np.isfinite(h_val):
            h_val = 0.5 * np.log(2.0 * np.pi * np.e * (max(s_val, 1e-6) ** 2))

        mean_tr[i] = m_val
        std_tr[i] = max(s_val, 1e-8)
        ci_low[i] = q_lo
        ci_high[i] = q_hi
        ent_tr[i] = h_val

    return {
        "mu_raw": mu,
        "std_raw": sigma,
        "mean": mean_tr,
        "std": std_tr,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "entropy_nats": ent_tr,
        "min_val": min_val,
        "max_val": max_val,
    }


def predict_gp_full(
    model,
    X_scaled: np.ndarray,
    scaler_Y,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Run GPflow predict_y, inverse-scale, compute exact posterior summary,
    and return (summary_dict, prediction_wall_time_sec).
    """
    import tensorflow as tf

    t0 = time.perf_counter()
    X_tf = tf.convert_to_tensor(X_scaled, dtype=tf.float64)
    mean_sc, var_y_sc = model.predict_y(X_tf)
    mu_raw = scaler_Y.inverse_transform(mean_sc.numpy()).ravel()
    std_raw = (np.sqrt(np.maximum(var_y_sc.numpy(), 1e-12)) * scaler_Y.scale_).ravel()
    summary = compute_posterior_summary(mu_raw, std_raw, min_val=min_val, max_val=max_val)
    pred_time = time.perf_counter() - t0
    return summary, pred_time


def compute_crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Exact closed-form CRPS for Gaussian predictive distributions."""
    z = (y_true - mu) / sigma
    return sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def compute_crps_truncated(
    y_true: np.ndarray,
    mu_raw: np.ndarray,
    std_raw: np.ndarray,
    min_val: Optional[float],
    max_val: Optional[float],
    n_grid: int = 200,
) -> np.ndarray:
    """
    High-accuracy numerical CRPS for truncated Gaussian distributions:
        CRPS(F, y) = integral_{-inf}^{inf} (F(z) - 1{z >= y})^2 dz
    """
    crps = np.empty_like(y_true, dtype=np.float64)
    for i in range(len(y_true)):
        yi = float(y_true[i])
        mui = float(mu_raw[i])
        si = max(float(std_raw[i]), 1e-8)
        ai = -np.inf if min_val is None else (min_val - mui) / si
        bi = np.inf if max_val is None else (max_val - mui) / si

        lo = mui - 6.0 * si if min_val is None else max(min_val, mui - 6.0 * si)
        hi = mui + 6.0 * si if max_val is None else min(max_val, mui + 6.0 * si)
        if lo >= hi:
            lo = float(min_val) if min_val is not None else mui - si
            hi = float(max_val) if max_val is not None else mui + si
        lo_int = min(lo, yi)
        hi_int = max(hi, yi)
        grid = np.linspace(lo_int, hi_int, n_grid)
        if ai > 30.0 and np.isfinite(ai):
            cdf_vals = (grid >= float(min_val)).astype(np.float64)
        elif bi < -30.0 and np.isfinite(bi):
            cdf_vals = (grid >= float(max_val)).astype(np.float64)
        else:
            cdf_vals = truncnorm.cdf(grid, a=ai, b=bi, loc=mui, scale=si)
            cdf_vals = np.nan_to_num(cdf_vals, nan=0.0, posinf=1.0, neginf=0.0)
        indicator = (grid >= yi).astype(np.float64)
        integrand = (cdf_vals - indicator) ** 2
        _trapz = getattr(np, "trapezoid", np.trapz)
        crps[i] = float(_trapz(integrand, grid))
    return crps


def compute_nlpd(
    y_true: np.ndarray,
    mu_raw: np.ndarray,
    std_raw: np.ndarray,
    min_val: Optional[float],
    max_val: Optional[float],
    eps: float = 1e-4,
) -> Tuple[float, int]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mu_raw, dtype=np.float64).ravel()
    si = np.maximum(np.asarray(std_raw, dtype=np.float64).ravel(), 1e-8)

    if min_val is None and max_val is None:
        lp = norm.logpdf(y, loc=mu, scale=si)
        return float(-np.mean(lp)), 0

    oob = np.zeros(len(y), dtype=bool)
    y_eval = y.copy()
    if min_val is not None:
        oob |= (y < min_val)
        y_eval = np.maximum(y_eval, min_val + eps)
    if max_val is not None:
        oob |= (y > max_val)
        y_eval = np.minimum(y_eval, max_val - eps)

    nlp = np.empty_like(y)
    for i in range(len(y)):
        ai = -np.inf if min_val is None else (min_val - mu[i]) / si[i]
        bi = np.inf if max_val is None else (max_val - mu[i]) / si[i]
        if (ai > 30.0 and np.isfinite(ai)) or (bi < -30.0 and np.isfinite(bi)):
            nlp[i] = 20.0
        else:
            val = float(-truncnorm.logpdf(y_eval[i], a=ai, b=bi, loc=mu[i], scale=si[i]))
            nlp[i] = min(val, 50.0) if np.isfinite(val) else 50.0
    return float(np.mean(nlp)), int(np.sum(oob))


def evaluate_probabilistic(
    y_true: np.ndarray,
    pred: Dict[str, np.ndarray],
    include_peak: bool = False,
    false_alarm_threshold: float = 50.0,
) -> Dict[str, float]:
    """Full probabilistic & deterministic metric suite."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    y_hat = pred["mean"].ravel()
    ci_lo = pred["ci_low"].ravel()
    ci_hi = pred["ci_high"].ravel()
    min_val = pred.get("min_val")
    max_val = pred.get("max_val")

    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    mae = float(np.mean(np.abs(y - y_hat)))
    coverage = float(np.mean((y >= ci_lo) & (y <= ci_hi)) * 100.0)
    mpiw = float(np.mean(ci_hi - ci_lo))
    entropy_nats = float(np.mean(pred["entropy_nats"]))

    if min_val is None and max_val is None:
        crps = float(np.mean(compute_crps_gaussian(y, pred["mu_raw"], pred["std_raw"])))
    else:
        crps = float(np.mean(compute_crps_truncated(y, pred["mu_raw"], pred["std_raw"], min_val, max_val)))

    nlpd, n_oob = compute_nlpd(y, pred["mu_raw"], pred["std_raw"], min_val, max_val)

    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        "Coverage_95 (%)": coverage,
        "MPIW_95": mpiw,
        "Entropy (nats)": entropy_nats,
        "CRPS": crps,
        "NLPD (nats)": nlpd,
        "N_OOB_Obs": float(n_oob),
    }

    if include_peak:
        max_actual = float(np.max(y))
        max_pred = float(np.max(y_hat))
        peak_err = float(abs(max_pred - max_actual) / max_actual * 100.0) if max_actual > 10.0 else np.nan
        dry_mask = y <= 10.0
        n_fa_steps = int(np.sum((y_hat > false_alarm_threshold) & dry_mask))
        metrics.update({
            "Max_Actual": max_actual,
            "Max_Pred": max_pred,
            "Peak_Error (%)": peak_err,
            "False_Alarm_Steps": float(n_fa_steps),
        })
    return metrics


def evaluate_deterministic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    include_peak: bool = False,
    false_alarm_threshold: float = 50.0,
) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    y_hat = np.asarray(y_pred, dtype=np.float64).ravel()
    metrics = {
        "RMSE": float(np.sqrt(np.mean((y - y_hat) ** 2))),
        "MAE": float(np.mean(np.abs(y - y_hat))),
        "Coverage_95 (%)": np.nan,
        "MPIW_95": np.nan,
        "Entropy (nats)": np.nan,
        "CRPS": np.nan,
        "NLPD (nats)": np.nan,
        "N_OOB_Obs": np.nan,
    }
    if include_peak:
        max_actual = float(np.max(y))
        max_pred = float(np.max(y_hat))
        peak_err = float(abs(max_pred - max_actual) / max_actual * 100.0) if max_actual > 10.0 else np.nan
        dry_mask = y <= 10.0
        n_fa_steps = int(np.sum((y_hat > false_alarm_threshold) & dry_mask))
        metrics.update({
            "Max_Actual": max_actual,
            "Max_Pred": max_pred,
            "Peak_Error (%)": peak_err,
            "False_Alarm_Steps": float(n_fa_steps),
        })
    return metrics


# =============================================================================
# TANK-LEVEL EXCEEDANCE PROBABILITY & EVENT-BASED EARLY-WARNING EVALUATION
# =============================================================================
def compute_exceedance_probability(
    pred: Dict[str, np.ndarray],
    threshold: float = 3200.0,
) -> np.ndarray:
    """
    Exact probability P(Y > threshold) in [0, 1] from either unbounded Gaussian
    or truncated Gaussian on [min_val, max_val].
    """
    mu = pred["mu_raw"].ravel()
    si = np.maximum(pred["std_raw"].ravel(), 1e-8)
    min_val = pred.get("min_val")
    max_val = pred.get("max_val")

    if min_val is None and max_val is None:
        return 1.0 - norm.cdf((threshold - mu) / si)

    probs = np.empty_like(mu)
    for i in range(len(mu)):
        ai = -np.inf if min_val is None else (min_val - mu[i]) / si[i]
        bi = np.inf if max_val is None else (max_val - mu[i]) / si[i]
        if max_val is not None and threshold >= max_val:
            probs[i] = 0.0
        elif min_val is not None and threshold <= min_val:
            probs[i] = 1.0
        elif ai > 30.0 and np.isfinite(ai):
            probs[i] = 0.0
        elif bi < -30.0 and np.isfinite(bi):
            probs[i] = 1.0
        else:
            p = float(1.0 - truncnorm.cdf(threshold, a=ai, b=bi, loc=mu[i], scale=si[i]))
            probs[i] = float(np.clip(p if np.isfinite(p) else 0.0, 0.0, 1.0))
    return probs


def extract_events(
    timestamps: pd.DatetimeIndex,
    mask: np.ndarray,
    merge_gap_hours: float = 12.0,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Group boolean exceedance timesteps into distinct hydrological events."""
    idx = timestamps[np.asarray(mask, dtype=bool)]
    if len(idx) == 0:
        return []
    events = []
    start, end = idx[0], idx[0]
    gap = pd.Timedelta(hours=merge_gap_hours)
    for ts in idx[1:]:
        if (ts - end) <= gap:
            end = ts
        else:
            events.append((start, end))
            start, end = ts, ts
    events.append((start, end))
    return events


def evaluate_early_warning(
    timestamps: pd.DatetimeIndex,
    y_true_tank: np.ndarray,
    exceed_prob: np.ndarray,
    spill_level: float = 3200.0,
    prob_thresholds: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50),
    match_tolerance_hours: float = 6.0,
) -> List[Dict[str, float]]:
    ts = pd.DatetimeIndex(timestamps)
    y = np.asarray(y_true_tank, dtype=np.float64).ravel()
    p = np.asarray(exceed_prob, dtype=np.float64).ravel()
    obs_events = extract_events(ts, y > spill_level, merge_gap_hours=12.0)
    tol = pd.Timedelta(hours=match_tolerance_hours)

    rows = []
    for pt in prob_thresholds:
        alarm_events = extract_events(ts, p >= pt, merge_gap_hours=12.0)
        matched_alarms = set()
        hits = 0
        lead_times_min = []

        for obs_s, obs_e in obs_events:
            hit_found = False
            best_lead = None
            for j, (al_s, al_e) in enumerate(alarm_events):
                if al_e >= (obs_s - tol) and al_s <= (obs_e + tol):
                    matched_alarms.add(j)
                    lead_min = (obs_s - al_s).total_seconds() / 60.0
                    if best_lead is None or lead_min > best_lead:
                        best_lead = lead_min
                    hit_found = True
            if hit_found:
                hits += 1
                if best_lead is not None:
                    lead_times_min.append(best_lead)

        n_obs = len(obs_events)
        n_alarms = len(alarm_events)
        n_false_alarms = n_alarms - len(matched_alarms)
        n_misses = n_obs - hits

        near_obs = np.zeros(len(ts), dtype=bool)
        for obs_s, obs_e in obs_events:
            near_obs |= (ts >= obs_s - pd.Timedelta(hours=2)) & (ts <= obs_e + pd.Timedelta(hours=2))
        fa_timesteps = int(np.sum((p >= pt) & (~near_obs)))

        rows.append({
            "Prob_Threshold": pt,
            "Obs_Events": n_obs,
            "Alarm_Events": n_alarms,
            "Hits": hits,
            "Misses": n_misses,
            "False_Alarm_Events": n_false_alarms,
            "False_Alarm_Steps": fa_timesteps,
            "Mean_Lead_Time_min": float(np.mean(lead_times_min)) if lead_times_min else np.nan,
            "Max_Prob_Test": float(np.max(p)),
        })
    return rows


# =============================================================================
# GPFLOW OPTIMIZATION HELPER (tracks wall time, iterations, and ms/iteration)
# =============================================================================
def fit_gpflow_with_stats(model, maxiter: int = 1000) -> Dict[str, float]:
    import gpflow

    t0 = time.perf_counter()
    opt = gpflow.optimizers.Scipy()
    res = opt.minimize(
        model.training_loss,
        variables=model.trainable_variables,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )
    elapsed = time.perf_counter() - t0
    n_iter = int(getattr(res, "nit", 0) or 0)
    n_fev = int(getattr(res, "nfev", 0) or 0)
    final_loss = float(model.training_loss().numpy())
    ms_per_iter = (elapsed / max(n_iter, 1)) * 1000.0
    ms_per_fev = (elapsed / max(n_fev, 1)) * 1000.0
    return {
        "train_time_sec": elapsed,
        "n_iter": float(n_iter),
        "n_fev": float(n_fev),
        "ms_per_iter": ms_per_iter,
        "ms_per_fev": ms_per_fev,
        "final_loss": final_loss,
    }


# =============================================================================
# PICKLE CHECKPOINT HELPER
# =============================================================================
def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)
