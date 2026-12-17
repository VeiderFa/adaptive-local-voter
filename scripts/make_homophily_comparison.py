#!/usr/bin/env python3
"""Homophily comparison figure (WS, k=4): effect of user homophily p_h on the
three recommendation policies, at p = 0.1, 0.5 and 0.9.

Rows: echo chambers EC and largest-component size s1.
Columns: rewiring strength p.
x-axis: user homophily p_h (1.0 -> 0.5, reversed).
Lines: random recommendation benchmark (p_g), structural-similarity (p_c),
social (p_l). Bands: +/- 1 s.d. (s1 band estimated from the component-size
distribution, as in Fig. 6).
"""
from __future__ import annotations
import argparse
import os
import pickle

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "figures")
N = 100
K = 4
HOMO = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
P_VALUES = [0.1, 0.5, 0.9]
STRATEGIES = [
    ("global", "Random", "black", "o", "-"),
    ("community", "Structural-similarity", "#1f5fbf", "s", "--"),
    ("local", "Social", "#c0392b", "^", "-."),
]


def _load(strategy):
    path = os.path.join(DATA, "Sweep_WS_Undirected_Magnetization",
                        f"results_{strategy}_enhanced_sweep_n100.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def _s1_stats(cell, phi):
    avg = np.asarray(cell["avg_wcc_dist"][phi], float)
    sizes = np.arange(1, len(avg) + 1)
    nz = np.where(avg > 0)[0]
    det = (nz[-1] + 1) / N if len(nz) else 0.0
    cum = np.clip(np.cumsum(avg[::-1])[::-1], 0.0, 1.0)

    def q(level):
        idx = np.where(cum >= level)[0]
        return sizes[idx[-1]] / N if len(idx) else 0.0

    return det, max(0.0, (q(0.16) - q(0.84)) / 2.0)


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DATA, help="directory containing Sweep_WS folders")
    ap.add_argument("--out", default=OUT, help="output directory")
    args = ap.parse_args()
    DATA, OUT = args.data_dir, args.out
    os.makedirs(OUT, exist_ok=True)
    data = {s: _load(s) for s, *_ in STRATEGIES}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey="row")

    for j, p in enumerate(P_VALUES):
        for s, label, color, marker, ls in STRATEGIES:
            ec, ec_sd, s1, s1_sd = [], [], [], []
            for h in HOMO:
                cell = data[s][K][h]
                i = cell["phi_list"].index(p)
                ec.append(float(cell["avg_final_homogeneous_components"][i]))
                ec_sd.append(float(cell["std_final_homogeneous_components"][i]))
                a, b = _s1_stats(cell, p)
                s1.append(a)
                s1_sd.append(b)
            ec, ec_sd, s1, s1_sd = map(np.array, (ec, ec_sd, s1, s1_sd))
            axs[0, j].plot(HOMO, ec, marker=marker, linestyle=ls, color=color,
                           linewidth=1.8, markersize=5, label=label)
            axs[0, j].fill_between(HOMO, ec - ec_sd, ec + ec_sd, color=color,
                                   alpha=0.15, linewidth=0)
            axs[1, j].plot(HOMO, s1, marker=marker, linestyle=ls, color=color,
                           linewidth=1.8, markersize=5)
            axs[1, j].fill_between(HOMO, np.clip(s1 - s1_sd, 0, 1),
                                   np.clip(s1 + s1_sd, 0, 1), color=color,
                                   alpha=0.15, linewidth=0)

        axs[0, j].set_title(rf"$p = {p}$", fontsize=14)
        axs[1, j].set_xlabel(r"homophily $p_h$", fontsize=13)
        for ax in (axs[0, j], axs[1, j]):
            ax.invert_xaxis()
            ax.set_xticks(HOMO)
            ax.set_xticklabels([f"{h:.1f}" for h in HOMO])
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=11)

    axs[0, 0].set_ylabel(r"$EC$", fontsize=14)
    axs[1, 0].set_ylabel(r"$s_1$", fontsize=14)
    axs[1, 0].set_ylim(0, 1.05)
    axs[0, 0].legend(fontsize=8, framealpha=0.9, loc="upper left")

    for i, ax in enumerate(axs.flat):
        ax.text(-0.12, 1.06, f"{chr(ord('a') + i)})", transform=ax.transAxes,
                fontsize=15, fontweight="bold", va="top")

    plt.tight_layout()
    out = os.path.join(OUT, "fig_homophily_comparison.pdf")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
