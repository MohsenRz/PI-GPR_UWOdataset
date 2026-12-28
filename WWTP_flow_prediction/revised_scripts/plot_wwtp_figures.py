"""
Generate publication-quality WWTP inflow figures from saved pickle outputs:
  - Figure 3: 2019 WWTP 4-panel progression (no 95% CI on training data)
  - Figure 4: 2021 WWTP 4-panel progression (no 95% CI on training data)
  - Figure 5: 12-hour truncated predictive PDF (2021 Constrained GPR)
  - Figure 7: WWTP Constrained SGPR (M=100, trimmed x-axis, inducing points)

Outputs saved under:
  results/WWTP/figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

_THIS_DIR = Path(__file__).resolve().parent
_DATA_SCRIPTS_DIR = _THIS_DIR.parents[1] / "data" / "revised_scripts"
for _p in (str(_THIS_DIR), str(_DATA_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from revision_utils import WWTP_RESULTS_DIR, load_pickle

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
})


def _plot_panel_no_train_ci(
    ax,
    data: dict,
    title: str,
    ylabel: str,
    ylim: Tuple[float, float],
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    show_inducing: bool = False,
    date_interval_days: int = 5,
    trim_to_data_and_ip: bool = False,
) -> None:
    tr = data["train"]
    te = data["test"]
    ip = data.get("inducing_points")

    ax.scatter(tr["time"], tr["actual"], c="#1f77b4", s=10, label="Training data", alpha=0.45, zorder=3)
    ax.plot(tr["time"], tr["pred"], color="#2ca02c", label="GP fit (train)", linewidth=1.6, zorder=4)

    if show_inducing and ip is not None:
        y_mark = ylim[0] + 0.16 * (ylim[1] - ylim[0])
        ax.plot(
            ip["timestamps"],
            [y_mark] * len(ip["timestamps"]),
            "|",
            color="black",
            markersize=9,
            markeredgewidth=1.0,
            label="Inducing points",
            zorder=5,
        )

    ax.scatter(te["time"], te["actual"], c="#ff7f0e", s=12, label="Test data (actual)", alpha=0.75, zorder=3)
    ax.plot(te["time"], te["pred"], color="#d62728", label="GP prediction (test)", linewidth=1.7, zorder=4)
    ax.fill_between(
        te["time"],
        te["ci_low"],
        te["ci_high"],
        alpha=0.24,
        color="#d62728",
        label="95% CI (test)",
        zorder=2,
    )

    ax.axvline(x=tr["time"][-1], color="black", linestyle="--", linewidth=1.4, label="Train/test split", zorder=5)

    ax.set_title(title, fontweight="bold", pad=8)
    if show_ylabel:
        ax.set_ylabel(ylabel)
    if show_xlabel:
        ax.set_xlabel("Date")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=date_interval_days))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.set_ylim(*ylim)

    if trim_to_data_and_ip:
        x_min = tr["time"][0]
        x_max = te["time"][-1]
        ax.set_xlim(x_min, x_max)


def _add_shared_legend(fig, axes, ncol: int = 3, y_anchor: float = 0.01) -> None:
    handles_map = {}
    for ax in np.atleast_1d(axes).ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles_map.setdefault(l, h)
    fig.legend(
        handles_map.values(),
        handles_map.keys(),
        loc="lower center",
        ncol=ncol,
        frameon=True,
        bbox_to_anchor=(0.5, y_anchor),
    )


def plot_wwtp_4panel(window_id: str, year_label: str, fig_name: str, out_dir: Path) -> None:
    pkl_dir = WWTP_RESULTS_DIR / "pickles"
    runs = [
        (pkl_dir / f"{window_id}_GPR_Naive.pkl", "Naïve Model"),
        (pkl_dir / f"{window_id}_GPR_Kernel.pkl", "Designed Kernel"),
        (pkl_dir / f"{window_id}_GPR_Kernel_Mean.pkl", "Designed Kernel + Mean Function"),
        (pkl_dir / f"{window_id}_GPR_Constrained.pkl", "Constrained Model"),
    ]
    if not all(p.exists() for p, _ in runs):
        print(f"  [Skip {fig_name}] Missing one or more WWTP pickles for {window_id}.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes_flat = axes.flatten()
    for i, (ax, (p, title)) in enumerate(zip(axes_flat, runs)):
        data = load_pickle(p)
        _plot_panel_no_train_ci(
            ax,
            data,
            title=title,
            ylabel="WWTP Inflow (L/s)",
            ylim=(-40, 200),
            show_xlabel=(i >= 2),
            show_ylabel=(i % 2 == 0),
            date_interval_days=5,
        )

    _add_shared_legend(fig, axes_flat, ncol=3, y_anchor=0.01)
    fig.suptitle(f"WWTP Inflow Prediction — Comparison Across GPR Models ({year_label})", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.09, 1, 0.96])
    out_path = out_dir / fig_name
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_wwtp_pdf_fig5(out_dir: Path, window_id: str = "T2_2021_Spring", hours_ahead: int = 12) -> None:
    pkl_path = WWTP_RESULTS_DIR / "pickles" / f"{window_id}_GPR_Constrained.pkl"
    if not pkl_path.exists():
        print(f"  [Skip Figure 5] Missing {pkl_path.name}.")
        return

    data = load_pickle(pkl_path)
    te = data["test"]
    target_ts = te["time"][0] + pd.Timedelta(hours=hours_ahead) - pd.Timedelta(minutes=15)
    idx = int(np.argmin(np.abs(te["time"] - target_ts)))

    ts_actual = te["time"][idx]
    y_actual = float(te["actual"][idx])
    mu_raw = float(te["mu_raw"][idx])
    sd_raw = float(te["std_raw"][idx])
    mu_tr = float(te["pred"][idx])
    min_v, max_v = 0.0, 180.0
    a, b = (min_v - mu_raw) / sd_raw, (max_v - mu_raw) / sd_raw

    x_min = min(mu_raw - 4.0 * sd_raw, min_v - 15.0)
    x_max = max(mu_raw + 4.0 * sd_raw, max_v + 15.0)
    x = np.linspace(x_min, x_max, 1200)
    y_pdf = truncnorm.pdf(x, a=a, b=b, loc=mu_raw, scale=sd_raw)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y_pdf, "b-", lw=2.2, label="Truncated posterior PDF")
    ax.fill_between(x, y_pdf, alpha=0.14, color="blue")
    ax.axvline(mu_tr, color="#2ca02c", ls="-", lw=2.2, label=f"Predicted mean ({mu_tr:.1f} L/s)")
    ax.axvline(y_actual, color="#ff7f0e", ls="--", lw=2.4, label=f"Observed flow ({y_actual:.1f} L/s)")
    ax.axvline(min_v, color="black", lw=2.5, label="Min constraint (0 L/s)")
    ax.axvline(max_v, color="black", lw=2.5, ls="-.", label="Max constraint (180 L/s)")

    ax.set_title(f"Predictive Density at {ts_actual.strftime('%Y-%m-%d %H:%M')} (+{hours_ahead} h Horizon)", fontweight="bold")
    ax.set_xlabel("WWTP Inflow (L/s)")
    ax.set_ylabel("Probability Density")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    out_path = out_dir / "Figure5_WWTP_PDF_12h.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_wwtp_sgpr(out_dir: Path, M: int = 100) -> None:
    pkl_dir = WWTP_RESULTS_DIR / "pickles"
    runs = [
        (pkl_dir / f"T1_2019_Autumn_SGPR_Constrained_M{M}.pkl", f"Constrained SGPR ({M} Inducing Points), 2019"),
        (pkl_dir / f"T2_2021_Spring_SGPR_Constrained_M{M}.pkl", f"Constrained SGPR ({M} Inducing Points), 2021"),
    ]
    if not all(p.exists() for p, _ in runs):
        print("  [Skip WWTP SGPR figure] Missing WWTP SGPR pickles.")
        return

    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    for i, (ax, (p, title)) in enumerate(zip(axes, runs)):
        data = load_pickle(p)
        _plot_panel_no_train_ci(
            ax,
            data,
            title=title,
            ylabel="WWTP Inflow (L/s)",
            ylim=(-20, 200),
            show_xlabel=(i == 1),
            show_ylabel=True,
            show_inducing=True,
            date_interval_days=5,
            trim_to_data_and_ip=True,
        )

    _add_shared_legend(fig, axes, ncol=4, y_anchor=0.01)
    fig.suptitle(f"SGPR WWTP Inflow Prediction — {M} Inducing Points", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    out_path = out_dir / f"Figure6_WWTP_SGPR_M{M}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate revised WWTP publication figures.")
    parser.add_argument("--wwtp_M", type=int, default=100)
    args = parser.parse_args()

    wwtp_fig_dir = WWTP_RESULTS_DIR / "figures"
    wwtp_fig_dir.mkdir(parents=True, exist_ok=True)

    print("Generating WWTP figures...")
    plot_wwtp_4panel("T1_2019_Autumn", "2019", "Figure3_WWTP_2019.png", wwtp_fig_dir)
    plot_wwtp_4panel("T2_2021_Spring", "2021", "Figure4_WWTP_2021.png", wwtp_fig_dir)
    plot_wwtp_pdf_fig5(wwtp_fig_dir)
    plot_wwtp_sgpr(wwtp_fig_dir, M=args.wwtp_M)
    print("WWTP figure generation complete.")


if __name__ == "__main__":
    main()
