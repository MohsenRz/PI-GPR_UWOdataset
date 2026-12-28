"""
Generate publication-quality CSO & Tank-Level figures from saved pickle outputs:
  - Figure 6: Tank-level GPR prediction & CSO exceedance probability (2021 + all windows)
  - Figure 8: CSO 4-panel progression (2021: Naïve, Constrained, Stratified SGPR 30d & 90d)
  - Figure 9: Controlled SGPR ablation (Standard k-means vs. Stratified 50-50 on 30d & 90d)

Outputs saved under:
  results/CSO/figures/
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

from revision_utils import CSO_RESULTS_DIR, TANK_RESULTS_DIR, TEST_WINDOWS, load_pickle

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
    date_interval_days: int = 5,
) -> None:
    tr = data["train"]
    te = data["test"]

    ax.scatter(tr["time"], tr["actual"], c="#1f77b4", s=10, label="Training data", alpha=0.45, zorder=3)
    ax.plot(tr["time"], tr["pred"], color="#2ca02c", label="GP fit (train)", linewidth=1.6, zorder=4)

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


def plot_cso_progression(out_dir: Path, window_id: str = "T2_2021_Spring", M: int = 250) -> None:
    pkl_dir = CSO_RESULTS_DIR / "pickles"
    runs = [
        (pkl_dir / f"{window_id}_CSO_GPR_Naive.pkl", "Naïve GPR (30-Day Train)", 5),
        (pkl_dir / f"{window_id}_CSO_GPR_Constrained.pkl", "Constrained GPR (30-Day Train)", 5),
        (pkl_dir / f"{window_id}_CSO_SGPR_Stratified_30d_M{M}.pkl", "Stratified SGPR (30-Day Train)", 5),
        (pkl_dir / f"{window_id}_CSO_SGPR_Stratified_90d_M{M}.pkl", "Stratified SGPR (90-Day Train)", 10),
    ]
    if not all(p.exists() for p, _, _ in runs):
        print(f"  [Skip CSO progression figure] Missing CSO pickles for {window_id}.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes_flat = axes.flatten()
    for i, (ax, (p, title, d_int)) in enumerate(zip(axes_flat, runs)):
        data = load_pickle(p)
        _plot_panel_no_train_ci(
            ax,
            data,
            title=title,
            ylabel="CSO Outflow (L/s)",
            ylim=(-250, 1450),
            show_xlabel=(i >= 2),
            show_ylabel=(i % 2 == 0),
            date_interval_days=d_int,
        )

    _add_shared_legend(fig, axes_flat, ncol=3, y_anchor=0.01)
    fig.suptitle("CSO Prediction — Comparison Across GPR and Stratified SGPR Models (2021)", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.09, 1, 0.96])
    out_path = out_dir / "Figure7_CSO_2021.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_cso_ablation(out_dir: Path, window_id: str = "T2_2021_Spring", M: int = 250) -> None:
    pkl_dir = CSO_RESULTS_DIR / "pickles"
    runs = [
        (pkl_dir / f"{window_id}_CSO_SGPR_KMeans_30d_M{M}.pkl", f"Standard k-means SGPR (30d, M={M})", 5),
        (pkl_dir / f"{window_id}_CSO_SGPR_Stratified_30d_M{M}.pkl", f"Stratified SGPR (30d, M={M})", 5),
        (pkl_dir / f"{window_id}_CSO_SGPR_KMeans_90d_M{M}.pkl", f"Standard k-means SGPR (90d, M={M})", 10),
        (pkl_dir / f"{window_id}_CSO_SGPR_Stratified_90d_M{M}.pkl", f"Stratified SGPR (90d, M={M})", 10),
    ]
    if not all(p.exists() for p, _, _ in runs):
        print(f"  [Skip CSO Ablation figure] Missing SGPR ablation pickles for {window_id}.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes_flat = axes.flatten()
    for i, (ax, (p, title, d_int)) in enumerate(zip(axes_flat, runs)):
        data = load_pickle(p)
        _plot_panel_no_train_ci(
            ax,
            data,
            title=title,
            ylabel="CSO Outflow (L/s)",
            ylim=(-100, 1450),
            show_xlabel=(i >= 2),
            show_ylabel=(i % 2 == 0),
            date_interval_days=d_int,
        )

    _add_shared_legend(fig, axes_flat, ncol=3, y_anchor=0.01)
    nice_label = "2021 Spring" if window_id == "T2_2021_Spring" else window_id.replace("_", " ")
    fig.suptitle(f"Controlled SGPR Ablation: Standard k-means vs. Stratified Allocation ({nice_label})", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.09, 1, 0.96])
    out_path = out_dir / f"Figure_CSO_SGPR_Ablation_{window_id}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_tank_level(out_dir: Path, window_id: str, variant: str = "constrained") -> None:
    pkl_path = TANK_RESULTS_DIR / "pickles" / f"{window_id}_Tank_GPR.pkl"
    if not pkl_path.exists():
        print(f"  [Skip Tank figure] Missing {pkl_path.name}.")
        return

    data = load_pickle(pkl_path)
    tr = data["train"]
    te = data["test"]
    v = te[variant]
    meta = data["metadata"]
    spill_level = meta["spill_level_mm"]

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13, 10))

    ax0.scatter(tr["time"], tr["actual"], c="#1f77b4", s=12, label="Training data", alpha=0.40, zorder=3)
    pred_tr_key = "pred_constrained" if variant == "constrained" else "pred_unconstrained"
    ax0.plot(tr["time"], tr[pred_tr_key], color="#2ca02c", lw=1.6, label="GPR fit (train)", zorder=4)

    ax0.scatter(te["time"], te["actual"], c="#ff7f0e", s=16, label="Test data (actual)", alpha=0.75, zorder=3)
    ax0.plot(te["time"], v["pred"], color="#d62728", lw=1.8, label="GPR prediction (test)", zorder=4)
    ax0.fill_between(te["time"], v["ci_low"], v["ci_high"], alpha=0.22, color="#d62728", label="95% CI (test)", zorder=2)

    ax0.axvline(x=tr["time"][-1], color="black", ls="--", lw=1.5, label="Prediction start", zorder=5)
    ax0.axhline(y=spill_level, color="#d62728", ls="--", lw=1.5, label=f"Spill level ({int(spill_level)} mm)", zorder=1)

    ax0.set_ylabel("Tank Level (mm)")
    ax0.set_title(f"GPR Tank Level Prediction — {meta['label']} ({variant.capitalize()})", fontweight="bold")
    ax0.set_ylim(-200 if variant == "constrained" else -800, 4000)
    ax0.set_xlim(tr["time"][0], te["time"][-1])
    ax0.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax0.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", ncol=2, frameon=True)

    probs_pct = v["exceed_prob"] * 100.0
    ov_mask = te["actual"] > spill_level
    if np.any(ov_mask):
        in_ov = False
        start_ts = None
        first_label = True
        for ts_i, flag in zip(te["time"], ov_mask):
            if flag and not in_ov:
                in_ov = True
                start_ts = ts_i
            elif not flag and in_ov:
                ax1.axvspan(
                    start_ts, ts_i, alpha=0.18, color="#d62728",
                    label="Observed overflow period" if first_label else None,
                )
                first_label = False
                in_ov = False
        if in_ov:
            ax1.axvspan(
                start_ts, te["time"][-1], alpha=0.18, color="#d62728",
                label="Observed overflow period" if first_label else None,
            )

    ax1.plot(te["time"], probs_pct, color="#d62728", lw=2.0, label="CSO probability (%)")
    ax1.set_ylabel("CSO Probability (%)")
    ax1.set_xlabel("Date")
    ax1.set_title(f"Probability of CSO (Tank Level > {int(spill_level)} mm) — Test Period", fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_yticks(np.arange(0, 101, 10))
    ax1.set_xlim(te["time"][0], te["time"][-1])
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    plt.setp(ax1.get_xticklabels(), rotation=25, ha="right")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    fname = "Figure8_Tank_Level_2021.png" if window_id == "T2_2021_Spring" else f"Figure_Tank_{window_id}.png"
    out_path = out_dir / fname
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate revised CSO & Tank-Level publication figures.")
    parser.add_argument("--cso_M", type=int, default=250)
    parser.add_argument("--tank_variant", type=str, default="constrained", choices=["constrained", "unconstrained"])
    args = parser.parse_args()

    cso_fig_dir = CSO_RESULTS_DIR / "figures"
    cso_fig_dir.mkdir(parents=True, exist_ok=True)

    print("Generating CSO & Tank figures...")
    plot_cso_progression(cso_fig_dir, window_id="T2_2021_Spring", M=args.cso_M)
    plot_cso_ablation(cso_fig_dir, window_id="T2_2021_Spring", M=args.cso_M)
    for w in TEST_WINDOWS:
        plot_tank_level(cso_fig_dir, window_id=w.window_id, variant=args.tank_variant)
    print("CSO & Tank figure generation complete.")


if __name__ == "__main__":
    main()
