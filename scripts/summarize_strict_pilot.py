#!/usr/bin/env python3
"""Summarise the minimal strict-community pilot sweeps.

Loads ``results_<strategy>_enhanced_sweep_n100.pkl`` from one or more pilot
directories and prints a compact table of echo chambers, largest-component
size, convergence probability, mean convergence time and final magnetisation.

The largest-component size is reconstructed from ``avg_wcc_dist`` in the same
way as the manuscript figure scripts: the largest component size with non-zero
average occupancy, divided by N.
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

STRATEGIES = ("global", "community", "local")
N = 100


def _s1(cell, phi):
    avg = np.asarray(cell["avg_wcc_dist"][phi], dtype=float)
    nz = np.where(avg > 0.0)[0]
    return (nz[-1] + 1) / N if len(nz) else 0.0


def load_cell(data_dir, strategy, k, homo):
    path = os.path.join(data_dir, f"results_{strategy}_enhanced_sweep_n100.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data[k][homo]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset", action="append", nargs=2, metavar=("NET", "DIR"),
        required=True,
        help="network label and pilot directory; may be repeated",
    )
    ap.add_argument("--k", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--homo", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--phi", type=float, nargs="+", default=[0.1, 0.9])
    args = ap.parse_args()

    header = (
        f"{'net':>4} {'k':>3} {'h':>5} {'p':>5} {'strategy':>16} "
        f"{'EC':>7} {'EC_sd':>7} {'s1':>7} {'conv':>6} {'tau':>9} {'|M|':>7}"
    )
    print(header)
    print("-" * len(header))

    for net, data_dir in args.dataset:
        for k in args.k:
            for homo in args.homo:
                for phi in args.phi:
                    for strategy in STRATEGIES:
                        cell = load_cell(data_dir, strategy, k, homo)
                        if cell is None:
                            continue
                        phis = list(cell["phi_list"])
                        if phi not in phis:
                            continue
                        i = phis.index(phi)
                        ec = float(cell["avg_final_homogeneous_components"][i])
                        ec_sd = float(cell["std_final_homogeneous_components"][i])
                        conv = float(cell["convergence_probability"][i])
                        tau = float(cell["avg_convergence_times"][i])
                        mag = float(cell["avg_magnetization"][i])
                        print(
                            f"{net:>4} {k:>3} {homo:>5.1f} {phi:>5.1f} "
                            f"{strategy:>16} {ec:>7.2f} {ec_sd:>7.2f} "
                            f"{_s1(cell, phi):>7.2f} {conv:>6.2f} "
                            f"{tau:>9.1f} {mag:>7.2f}"
                        )


if __name__ == "__main__":
    main()
