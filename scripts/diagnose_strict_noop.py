#!/usr/bin/env python3
"""Diagnose strict local/community no-op and effective rewiring rates.

This is a small event-level instrumented run used alongside the pilot sweep.
It follows the same event sequence as ``simulate_jit`` for ``phi < 1`` and
counts how often a strict local (friends-of-friends) or community
(common-neighbour) rule returns a no-op because the selected opinion pool has
no admissible local candidate.
"""

from __future__ import annotations

import argparse
import os
import sys

import networkx as nx
import numpy as np
from numba import njit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from avm.avm_two_state_v2 import rewire_single_u, update_opinions  # noqa: E402
from avm.sweep import build_graph  # noqa: E402


@njit
def _run_once(adj, opinions, steps, phi, homo_prob, n_steps, search):
    n = adj.shape[0]
    attempts = 0
    successes = 0
    noops = 0
    convergence_time = -1.0

    for t in range(1, steps):
        if np.random.rand() < 1.0 - phi:
            opinions = update_opinions(opinions, adj)
        else:
            i = np.random.randint(0, n)
            remove, add = rewire_single_u(
                i, adj, opinions, search, True, homo_prob, 1.0
            )
            attempts += 1
            if remove[0, 0] == -1 and add[0, 0] == -1:
                noops += 1
            else:
                successes += 1
                for idx in range(remove.shape[0]):
                    u = remove[idx, 0]
                    v = remove[idx, 1]
                    if u != -1 and v != -1:
                        adj[u, v] = 0
                        if u != v:
                            adj[v, u] = 0
                for idx in range(add.shape[0]):
                    u = add[idx, 0]
                    v = add[idx, 1]
                    if u != -1 and v != -1:
                        adj[u, v] = 1
                        if u != v:
                            adj[v, u] = 1

        if t % n_steps == 0:
            converged = True
            for u in range(n):
                for v in range(u + 1, n):
                    if adj[u, v] == 1 and opinions[u] != opinions[v]:
                        converged = False
                        break
                if not converged:
                    break
            if converged:
                convergence_time = float(t) / n
                break

    return attempts, successes, noops, convergence_time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph-type", choices=["ER", "WS", "BA"], default="ER")
    ap.add_argument("--search", choices=["global", "local", "community"],
                    default="community")
    ap.add_argument("--num-run", type=int, default=5)
    ap.add_argument("--num-agents", type=int, default=100)
    ap.add_argument("--k-list", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--phi-list", type=float, nargs="+", default=[0.1, 0.9])
    ap.add_argument("--homo-list", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--n-steps", type=int, default=100)
    args = ap.parse_args()

    header = (
        f"{'net':>4} {'search':>16} {'k':>3} {'h':>5} {'p':>5} {'runs':>5} "
        f"{'attempts':>9} {'noop_rate':>10} {'success':>8} "
        f"{'p_eff~':>8} {'conv':>6} {'tau':>9}"
    )
    print(header)
    print("-" * len(header))

    for k in args.k_list:
        for homo in args.homo_list:
            for phi in args.phi_list:
                attempts = 0
                successes = 0
                noops = 0
                conv = 0
                times = []
                for run_idx in range(args.num_run):
                    seed = 10_000 * k + 100 * int(homo * 10) + int(phi * 10) + run_idx
                    np.random.seed(seed)
                    graph = build_graph(args.graph_type, args.num_agents, k)
                    adj = nx.to_numpy_array(graph).astype(np.int64)
                    opinions = np.array(
                        [0] * (args.num_agents // 2) + [1] * (args.num_agents // 2),
                        dtype=np.int64,
                    )
                    np.random.shuffle(opinions)
                    np.random.seed(seed)
                    a, s, n, tconv = _run_once(
                        adj, opinions, args.steps, phi, homo, args.n_steps, args.search
                    )
                    attempts += int(a)
                    successes += int(s)
                    noops += int(n)
                    if tconv != -1.0:
                        conv += 1
                        times.append(float(tconv))

                noop_rate = noops / attempts if attempts else 0.0
                success_rate = successes / attempts if attempts else 0.0
                # Since attempts ~= phi * runtime, this is the effective
                # rewiring probability per timestep.
                p_eff_approx = success_rate * phi
                tau = float(np.mean(times)) if times else float("nan")
                print(
                    f"{args.graph_type:>4} {args.search:>16} {k:>3} {homo:>5.1f} "
                    f"{phi:>5.1f} {args.num_run:>5} {attempts:>9} "
                    f"{noop_rate:>10.3f} {success_rate:>8.3f} "
                    f"{p_eff_approx:>8.4f} {conv / args.num_run:>6.2f} "
                    f"{tau:>9.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
