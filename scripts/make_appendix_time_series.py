#!/usr/bin/env python3
"""Build the two appendix time-series figures with all three recommendations.

Outputs (under the directory passed with --out; default: figures/):
  fig10_polarization_k.pdf
  fig11_polarization_homo.pdf
and copies them into <out>/composites/.

The source data are the canonical WS sweep pkls.  Global and social
recommendation use p=0,0.3,0.5,0.7,1.0; structural-similarity recommendation
uses p_c=0,0.3,0.5,0.7,0.9 because p_c=1 is not simulated.
"""

from __future__ import annotations

import argparse
import gc
import os
import pickle
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Sweep_WS_Undirected_Magnetization")
OUT = os.path.join(ROOT, "figures")
N = 100
N_STEPS = 100
STEPS = 1_000_000
HOMO_TIME_SERIES = 1.0

STRATEGIES = ["global", "community", "local"]
STRATEGY_LABEL = {
    "global": "Random",
    "community": "Structural similarity",
    "local": "Social",
}
SYMBOL = {"global": "p_g", "community": "p_c", "local": "p_l"}
PHIS = {
    "global": [0.0, 0.3, 0.5, 0.7, 1.0],
    "community": [0.0, 0.3, 0.5, 0.7, 0.9],
    "local": [0.0, 0.3, 0.5, 0.7, 1.0],
}
PALETTE = {
    "global": ["#00441b", "#238b45", "#41ab5d", "#74c476", "#a1d99b"],
    "community": ["#08306b", "#2171b5", "#4292c6", "#6baed6", "#9ecae1"],
    "local": ["#67000d", "#cb181d", "#ef3b2c", "#fb6a4a", "#fc9272"],
}
MEASURES = [
    ("avg_ind_homophily_history", "std_ind_homophily_history", 0.0,
     r"$H$", (-0.05, 1.05), False),
    ("avg_polarization_history", "std_polarization_history", 0.0,
     r"$|M|$", (-0.05, 1.05), False),
    ("avg_homogeneous_component_history",
     "std_homogeneous_component_history", 1.0,
     r"$EC+1$", (0.5, 1.05 * N), True),
]


def _load(strategy, data_dir):
    path = os.path.join(data_dir, f"results_{strategy}_enhanced_sweep_n100.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def _make_panel(ax, cell, strategy, phi, row):
    avg_key, std_key, shift, _, ylim, logy = MEASURES[row]
    avg = np.asarray(cell[avg_key][phi], dtype=float) + shift
    std = np.asarray(cell[std_key][phi], dtype=float)
    t = np.arange(0, len(avg) * N_STEPS, N_STEPS)
    idx = list(PHIS[strategy]).index(phi)
    color = "black" if phi == 0.0 else PALETTE[strategy][idx]
    label = rf"${SYMBOL[strategy]} = {phi:.1f}$"
    ax.plot(t, avg, color=color, linewidth=2.0, label=label)
    ax.fill_between(t, np.clip(avg - std, ylim[0], None), avg + std,
                    color=color, alpha=0.18, linewidth=0)
    ax.set_xscale("log")
    ax.set_xlim(N_STEPS, STEPS)
    ax.set_ylim(ylim)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=9)


def _build(k_list, homo_list, out_name, block_labels, data_dir, out_dir):
    n_blocks = len(k_list) if homo_list is None else len(homo_list)
    fig, axes = plt.subplots(n_blocks * 3, 3, figsize=(9, 13.5),
                             sharex=True)
    axes = np.asarray(axes).reshape(n_blocks * 3, 3)

    # Load one strategy at a time: the WS pickles are large, and keeping all
    # three unpickled simultaneously is unnecessary for building one figure.
    for col, strategy in enumerate(STRATEGIES):
        data = _load(strategy, data_dir)
        for bi in range(n_blocks):
            if homo_list is None:
                k_val = k_list[bi]
                homo = HOMO_TIME_SERIES
            else:
                homo = homo_list[bi]
                k_val = 4
            base = bi * 3
            cell = data[k_val][homo]
            for row in range(3):
                ax = axes[base + row, col]
                for phi in PHIS[strategy]:
                    if phi in cell["phi_list"]:
                        _make_panel(ax, cell, strategy, phi, row)
                if row == 0:
                    ax.legend(frameon=True, framealpha=0.9, fontsize=5.0,
                              loc="lower right", handlelength=1.3,
                              labelspacing=0.15, borderpad=0.2)
                    ax.set_title(STRATEGY_LABEL[strategy], fontsize=10, pad=8)
                if col == 0:
                    ax.set_ylabel(MEASURES[row][3], fontsize=12)
                if row == 2:
                    ax.set_xlabel(r"$t$", fontsize=11)
        del data
        gc.collect()

    for bi in range(n_blocks):
        base = bi * 3
        axes[base, 0].text(-0.22, 1.12, block_labels[bi],
                           transform=axes[base, 0].transAxes,
                           fontsize=13, fontweight="bold",
                           va="top", ha="left")

    fig.align_ylabels(axes[:, 0])
    plt.tight_layout(pad=2.0)
    out = os.path.join(out_dir, out_name)
    plt.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)
    comp_dir = os.path.join(out_dir, "composites")
    os.makedirs(comp_dir, exist_ok=True)
    shutil.copy2(out, os.path.join(comp_dir, out_name))
    print("wrote", out)


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DATA, help="WS sweep directory containing the strategy pkl files")
    ap.add_argument("--out", default=OUT, help="output directory")
    args = ap.parse_args()
    DATA, OUT = args.data_dir, args.out
    os.makedirs(OUT, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    _build([4, 6, 8], None, "fig10_polarization_k.pdf",
           ["a)", "b)", "c)"], DATA, OUT)
    _build([4], [0.9, 0.7, 0.5], "fig11_polarization_homo.pdf",
           ["a)", "b)", "c)"], DATA, OUT)


if __name__ == "__main__":
    main()
