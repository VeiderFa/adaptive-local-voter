#!/usr/bin/env python3
"""Generate the Figure 1 montage of final network states, including community rewiring.

Produces ``figures/fig01_overview_ws.pdf`` with 8 panels (a-h):
top row: initial, global p=0.5, local p=0.5, community p_c=0.5
bottom:  imitation only, global p=1.0, local p=1.0, community p_c=0.9
(community p=1 is not simulated).

Example:
    python scripts/make_example_graphs.py --out figures
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import networkx as nx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from avm.avm_two_state_v2 import simulate_jit  # noqa: E402

N = 100
K = 4
P_WIRE = 0.05
STEPS = 200_000


def _initial_state(seed=0):
    G = nx.watts_strogatz_graph(N, K, P_WIRE, seed=seed)
    adj = nx.to_numpy_array(G)
    opinions = np.array([0] * (N // 2) + [1] * (N // 2))
    rng = np.random.RandomState(seed)
    rng.shuffle(opinions)
    return adj, opinions


def _run(adj0, op0, search, p, seed):
    np.random.seed(seed)
    res = simulate_jit(
        adj0.copy(), op0.copy(), STEPS, search, p, False, True,
        track=False, ignore=True, n_steps=1000, homo_prob=1.0,
        conv_check_interval=1000, alpha=1.0,
    )
    return res[1], res[2]


def _draw(ax, adj, opinions, title, circular=False, layout_seed=0):
    G = nx.from_numpy_array(adj)
    pos = nx.circular_layout(G) if circular else nx.spring_layout(G, seed=layout_seed, iterations=50)
    colors = ["#1f77b4" if o == 0 else "#d62728" for o in opinions]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#cccccc", width=0.4)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=24, linewidths=0)
    ax.set_title(title, fontsize=13)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    adj0, op0 = _initial_state(seed=0)

    specs = [
        ("Initial graph", None, None, True),
        (r"Random $p_g=0.5$", "global", 0.5, False),
        (r"Social $p_l=0.5$", "local", 0.5, False),
        (r"Structural-similarity $p_c=0.5$", "community", 0.5, False),
        ("Imitation only", "global", 0.0, True),
        (r"Random $p_g=1.0$", "global", 1.0, False),
        (r"Social $p_l=1.0$", "local", 1.0, False),
        (r"Structural-similarity $p_c=0.9$", "community", 0.9, False),
    ]

    fig, axs = plt.subplots(2, 4, figsize=(20, 10))
    for i, (title, search, p, circular) in enumerate(specs):
        ax = axs.flat[i]
        if search is None:
            adj, op = adj0, op0
        else:
            adj, op = _run(adj0, op0, search, p, seed=10 + i)
        _draw(ax, adj, op, title, circular=circular, layout_seed=i)
        ax.text(-0.02, 1.02, f"{chr(ord('a') + i)})", transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top", ha="right")

    plt.tight_layout()
    out = os.path.join(args.out, "fig01_overview_ws.pdf")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
