#!/usr/bin/env python3
"""Figure 6: community-based rewiring vs global and local, with error bands.

Style requested by the authors:
* One base colour per network (ER = red, WS = blue, BA = green).
* Within a network, the three rewiring strategies use three hues of that colour.
* Strategy is additionally encoded by line style/marker.
* Shaded bands show +/- 1 standard deviation.

EC standard deviation is stored in the pkl files. The largest-component size
is stored only as a size distribution, so its band is estimated from the
reconstructed distribution of the largest component (16th-84th percentile
half-width); see ``_s1_stats``.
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
HOMO = 1.0

NETWORKS = ["ER", "WS", "BA"]
STRATEGIES = ["global", "community", "local"]  # global -> community -> local
# Three hues of one base colour per network (light -> dark = global -> local)
NET_COLORS = {
    "ER": ["#fc9272", "#de2d26", "#67000d"],  # red family
    "WS": ["#9ecae1", "#3182bd", "#08306b"],  # blue family
    "BA": ["#a1d99b", "#31a354", "#00441b"],  # green family
}
STRATEGY_STYLE = {"global": ("-", "o"), "community": ("--", "s"), "local": (":", "^")}
STRATEGY_NAME = {
    "global": "random",
    "community": "structural-similarity",
    "local": "social",
}


def _load(net, strategy):
    path = os.path.join(DATA, f"Sweep_{net}_Undirected_Magnetization",
                        f"results_{strategy}_enhanced_sweep_n100.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def _s1_stats(cell, phi):
    """Return (deterministic s1, estimated s.d.) for one phi.

    The deterministic s1 is the largest component size with non-zero average
    occupancy (matching the manuscript). The s.d. is the half-width of the
    16th-84th percentile range of the reconstructed largest-component
    distribution obtained from the average WCC size histogram.
    """
    avg = np.asarray(cell["avg_wcc_dist"][phi], float)
    sizes = np.arange(1, len(avg) + 1)
    nz = np.where(avg > 0)[0]
    det = (nz[-1] + 1) / N if len(nz) else 0.0
    cum = np.clip(np.cumsum(avg[::-1])[::-1], 0.0, 1.0)  # approx P(has component >= s)

    def q(level):
        idx = np.where(cum >= level)[0]
        return sizes[idx[-1]] / N if len(idx) else 0.0

    sd = max(0.0, (q(0.16) - q(0.84)) / 2.0)
    return det, sd


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=DATA, help="directory containing Sweep_<NET> folders")
    ap.add_argument("--out", default=OUT, help="output directory")
    args = ap.parse_args()
    DATA, OUT = args.data_dir, args.out
    os.makedirs(OUT, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    handles, labels = [], []

    for net in NETWORKS:
        for si, strategy in enumerate(STRATEGIES):
            cell = _load(net, strategy)[K][HOMO]
            phis = [p for p in cell["phi_list"] if p <= 0.9 + 1e-12]
            ec, ec_sd, s1, s1_sd = [], [], [], []
            for p in phis:
                i = phis.index(p)
                ec.append(float(cell["avg_final_homogeneous_components"][i]))
                ec_sd.append(float(cell["std_final_homogeneous_components"][i]))
                a, b = _s1_stats(cell, p)
                s1.append(a)
                s1_sd.append(b)

            color = NET_COLORS[net][si]
            ls, mk = STRATEGY_STYLE[strategy]
            label = f"{net} {STRATEGY_NAME[strategy]}"
            h, = axs[0].plot(phis, ec, color=color, linestyle=ls, marker=mk,
                             linewidth=1.8, markersize=5, label=label)
            axs[0].fill_between(phis, np.array(ec) - np.array(ec_sd),
                                np.array(ec) + np.array(ec_sd),
                                color=color, alpha=0.18, linewidth=0)
            axs[1].plot(phis, s1, color=color, linestyle=ls, marker=mk,
                        linewidth=1.8, markersize=5, label=label)
            axs[1].fill_between(phis,
                                np.clip(np.array(s1) - np.array(s1_sd), 0, 1),
                                np.clip(np.array(s1) + np.array(s1_sd), 0, 1),
                                color=color, alpha=0.18, linewidth=0)
            handles.append(h)
            labels.append(label)

    axs[0].set_xlabel(r"$p$", fontsize=15)
    axs[0].set_ylabel(r"$EC$", fontsize=15)
    axs[0].set_title("Echo chambers", fontsize=15)
    axs[1].set_xlabel(r"$p$", fontsize=15)
    axs[1].set_ylabel(r"$s_1$", fontsize=15)
    axs[1].set_title("Largest component", fontsize=15)
    axs[1].set_ylim(0, 1.05)
    axs[0].set_xlim(-0.05, 0.95)
    axs[1].set_xlim(-0.05, 0.95)

    for ax, letter in zip(axs, ["a)", "b)"]):
        ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=16,
                fontweight="bold", va="top")
        ax.grid(True, alpha=0.3)

    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=11.5,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.08, 1, 1))

    out = os.path.join(OUT, "fig12_community_comparison.pdf")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
