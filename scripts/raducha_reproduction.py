#!/usr/bin/env python3
"""Reproduce the q=1 (linear) coevolving voter model with triadic closure of
Raducha, Min & San Miguel (EPL 124, 30001, 2018) and overlay its fragmentation
transition with the local-rewiring results of this manuscript.

Raducha et al. algorithm (q=1):
  * pick a node i uniformly;
  * with probability rho_i^q = a_i/k_i (q=1) interact, where a_i is the number
    of active (discordant) neighbours;
  * if interacting, pick a random active neighbour j;
    - with probability p remove (i,j) and connect i to a uniformly chosen node
      at distance exactly 2 with the same state (if none, nothing happens);
    - with probability 1-p copy j's state.
No homophily parameter is present (rewiring is same-state only), and only
active links are rewired.

Outputs
-------
data/raducha_q1_k8_n<N>.pkl   (p, s1, m_abs, n_components, conv_time)
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import networkx as nx
from numba import njit


@njit
def _remove(nbr, deg, a, b):
    for idx in range(deg[a]):
        if nbr[a, idx] == b:
            nbr[a, idx] = nbr[a, deg[a] - 1]
            nbr[a, deg[a] - 1] = -1
            deg[a] -= 1
            return


@njit
def _components(adj):
    N = adj.shape[0]
    seen = np.zeros(N, np.bool_)
    stack = np.empty(N, np.int32)
    max_size = 0
    ncomp = 0
    for s in range(N):
        if not seen[s]:
            top = 0
            stack[0] = s
            seen[s] = True
            count = 0
            while top >= 0:
                u = stack[top]
                top -= 1
                count += 1
                for v in range(N):
                    if adj[u, v] and not seen[v]:
                        seen[v] = True
                        top += 1
                        stack[top] = v
            if count > max_size:
                max_size = count
            ncomp += 1
    return max_size, ncomp


@njit
def _simulate(nbr, deg, adj, opinions, p, max_updates, check_every):
    N = adj.shape[0]
    # total number of active edges (count each once)
    total_active = 0
    for i in range(N):
        for idx in range(deg[i]):
            l = nbr[i, idx]
            if l > i and opinions[l] != opinions[i]:
                total_active += 1

    steps = 0
    conv = -1.0
    while steps < max_updates and total_active > 0:
        i = np.random.randint(N)
        ki = deg[i]
        if ki > 0:
            ai = 0
            for idx in range(ki):
                if opinions[nbr[i, idx]] != opinions[i]:
                    ai += 1
            if ai > 0:
                # q = 1: interact with probability rho_i = a_i / k_i
                if np.random.rand() < ai / ki:
                    r = np.random.randint(ai)
                    c = 0
                    j = -1
                    for idx in range(ki):
                        l = nbr[i, idx]
                        if opinions[l] != opinions[i]:
                            if c == r:
                                j = l
                                break
                            c += 1
                    if np.random.rand() < p:
                        # distance-2 same-opinion candidates (unique nodes)
                        cand = np.empty(N, np.int32)
                        seen = np.zeros(N, np.bool_)
                        nc = 0
                        for idx in range(ki):
                            nb = nbr[i, idx]
                            for k2 in range(deg[nb]):
                                l = nbr[nb, k2]
                                if l != i and (not adj[i, l]) and opinions[l] == opinions[i] and (not seen[l]):
                                    seen[l] = True
                                    cand[nc] = l
                                    nc += 1
                        if nc > 0:
                            l = cand[np.random.randint(nc)]
                            # remove active link i-j
                            _remove(nbr, deg, i, j)
                            _remove(nbr, deg, j, i)
                            adj[i, j] = False
                            adj[j, i] = False
                            total_active -= 1
                            # add i-l (same opinion -> not active)
                            nbr[i, deg[i]] = l
                            deg[i] += 1
                            nbr[l, deg[l]] = i
                            deg[l] += 1
                            adj[i, l] = True
                            adj[l, i] = True
                    else:
                        old = opinions[i]
                        new = opinions[j]
                        if old != new:
                            for idx in range(ki):
                                l = nbr[i, idx]
                                before = opinions[l] != old
                                after = opinions[l] != new
                                if before and not after:
                                    total_active -= 1
                                elif (not before) and after:
                                    total_active += 1
                            opinions[i] = new
        steps += 1
        if steps % check_every == 0 and total_active == 0:
            break

    max_size, ncomp = _components(adj)
    m_abs = abs(np.sum(opinions)) / N  # opinions are +1/-1
    if total_active == 0:
        conv = steps / N
    return max_size / N, m_abs, ncomp, conv


def _neighbour_lists(adj, cap):
    N = adj.shape[0]
    nbr = np.full((N, cap), -1, dtype=np.int32)
    deg = np.zeros(N, dtype=np.int32)
    for i in range(N):
        js = np.where(adj[i])[0]
        if len(js) > cap:
            raise RuntimeError("neighbour capacity too small")
        nbr[i, :len(js)] = js
        deg[i] = len(js)
    return nbr, deg


def run_point(N, k_avg, p, runs, max_updates, seed):
    s1s, ms, ncs, convs = [], [], [], []
    for r in range(runs):
        np.random.seed(seed + 100000 * r + int(round(p * 1000)))
        G = nx.erdos_renyi_graph(N, k_avg / (N - 1), seed=seed + r)
        adj = nx.to_numpy_array(G).astype(np.bool_)
        opinions = np.where(np.random.rand(N) < 0.5, -1, 1).astype(np.int64)
        nbr, deg = _neighbour_lists(adj, cap=max(100, 4 * k_avg))
        res = _simulate(nbr, deg, adj, opinions, p, max_updates, N)
        s1s.append(res[0]); ms.append(res[1]); ncs.append(res[2]); convs.append(res[3])
    return (float(np.mean(s1s)), float(np.std(s1s)),
            float(np.mean(ms)), float(np.mean(ncs)), float(np.mean(convs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        ps = [0.6, 0.8, 1.0]
        N, runs = 200, 3
    else:
        ps = [round(x, 2) for x in np.arange(0.0, 1.001, 0.05)]
        N, runs = args.n, args.runs

    max_updates = 3 * N * N
    rows = []
    for p in ps:
        s1m, s1s, mm, nc, cv = run_point(N, args.k, p, runs, max_updates, args.seed)
        print(f"p={p:.2f}  s1={s1m:.3f}+-{s1s:.3f}  |m|={mm:.3f}  ncomp={nc:.2f}  conv={cv:.1f}")
        rows.append((p, s1m, s1s, mm, nc, cv))

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"raducha_q1_k{args.k}_n{N}.pkl")
    with open(out, "wb") as f:
        pickle.dump({"N": N, "k": args.k, "runs": runs, "rows": rows}, f)
    print("wrote", out)


if __name__ == "__main__":
    main()
