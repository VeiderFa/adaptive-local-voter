"""Unit tests for the strict local and community rewiring modes.

Strict ``community`` rewiring keeps only non-neighbours with at least one
common neighbour, weighted by the common-neighbour count. Strict ``local``
rewiring keeps only distinct non-neighbours reached through an existing
neighbour, sampled uniformly. For both rules, if the selected opinion pool is
empty the event is a no-op: there is no switch to the other opinion pool and
no global fallback.
"""

from __future__ import annotations

import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from avm.avm_two_state_v2 import rewire_single_u, simulate_jit  # noqa: E402


def _adj(n, edges):
    a = np.zeros((n, n), dtype=np.int32)
    for u, v in edges:
        a[u, v] = 1
        a[v, u] = 1
    return a


def _noop(edges_to_remove, edges_to_add):
    return np.all(edges_to_remove == -1) and np.all(edges_to_add == -1)


def test_strict_no_common_neighbour_is_noop():
    # Node 0 has neighbours 1 and 2; nodes 3, 4 and 5 form a separate path.
    # No non-neighbour of 0 shares a neighbour with 0.
    adj = _adj(6, [(0, 1), (0, 2), (3, 4), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="community",
        force_replacement=True, homo_prob=1.0,
    )
    assert _noop(remove, add)


def test_strict_uses_only_common_neighbour_candidate():
    # Node 3 shares both neighbours 1 and 2 with focal node 0.
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="community",
        force_replacement=True, homo_prob=1.0,
    )
    assert not _noop(remove, add)
    assert 3 in add


def test_strict_does_not_fall_back_to_other_opinion_pool():
    # The same-opinion pool has no local candidate (4 and 5 share no
    # neighbour with 0), while the opposite-opinion pool does (node 3).
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)
    opinions[3] = 1

    remove, add = rewire_single_u(
        0, adj, opinions, search="community",
        force_replacement=True, homo_prob=1.0,
    )
    assert _noop(remove, add)


def test_strict_can_use_other_opinion_pool_when_selected():
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)
    opinions[3] = 1

    remove, add = rewire_single_u(
        0, adj, opinions, search="community",
        force_replacement=True, homo_prob=0.0,
    )
    assert not _noop(remove, add)
    assert 3 in add


def test_seeded_simulation_is_reproducible():
    n = 30
    graph = nx.erdos_renyi_graph(n, 4 / (n - 1), seed=7)
    adj = nx.to_numpy_array(graph).astype(np.int64)
    opinions = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)

    kwargs = dict(
        steps=2_000, search="community", phi=0.5,
        directed=False, force_replacement=True, track=False, ignore=True,
        n_steps=50, homo_prob=1.0, conv_check_interval=50, alpha=1.0,
        seed=1234,
    )
    first = simulate_jit(adj.copy(), opinions.copy(), **kwargs)
    second = simulate_jit(adj.copy(), opinions.copy(), **kwargs)

    assert first[3] == second[3]
    assert np.array_equal(first[1], second[1])
    assert np.array_equal(first[2], second[2])


def test_strict_local_no_two_hop_is_noop():
    # Node 0 has neighbours 1 and 2, with no further nodes at distance two.
    adj = _adj(6, [(0, 1), (0, 2), (3, 4), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="local",
        force_replacement=True, homo_prob=1.0,
    )
    assert _noop(remove, add)


def test_strict_local_uses_only_two_hop_candidates():
    # Node 3 is a two-hop neighbour of 0; node 4 is only a global candidate.
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (4, 5)])
    opinions = np.zeros(6, dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="local",
        force_replacement=True, homo_prob=1.0,
    )
    assert not _noop(remove, add)
    assert add[0, 1] == 3


def test_strict_local_does_not_fall_back_to_other_opinion_or_global_pool():
    # The same-opinion two-hop pool is empty. Node 3 is an opposite-opinion
    # two-hop candidate, while nodes 4 and 5 are same-opinion global-only
    # candidates.
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])
    opinions = np.array([0, 0, 0, 1, 0, 0], dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="local",
        force_replacement=True, homo_prob=1.0,
    )
    assert _noop(remove, add)


def test_strict_local_can_use_other_opinion_pool_when_selected():
    adj = _adj(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])
    opinions = np.array([0, 0, 0, 1, 0, 0], dtype=np.int32)

    remove, add = rewire_single_u(
        0, adj, opinions, search="local",
        force_replacement=True, homo_prob=0.0,
    )
    assert not _noop(remove, add)
    assert add[0, 1] == 3


def test_strict_local_is_uniform_over_distinct_two_hop_candidates():
    # Candidate 3 has two two-hop paths (through 1 and 2); candidate 4 has
    # one (through 1). Strict local sampling must give each probability 1/2,
    # whereas community rewiring weights them 2/3 and 1/3.
    adj = _adj(
        7,
        [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (5, 6)],
    )
    opinions = np.zeros(7, dtype=np.int32)
    n_samples = 5000

    np.random.seed(2024)
    local_counts = {3: 0, 4: 0}
    for _ in range(n_samples):
        remove, add = rewire_single_u(
            0, adj, opinions, search="local",
            force_replacement=True, homo_prob=1.0,
        )
        assert not _noop(remove, add)
        target = int(add[0, 1])
        assert target in local_counts
        local_counts[target] += 1

    local_p3 = local_counts[3] / n_samples
    assert abs(local_p3 - 0.5) < 0.04

    np.random.seed(2024)
    community_counts = {3: 0, 4: 0}
    for _ in range(n_samples):
        remove, add = rewire_single_u(
            0, adj, opinions, search="community",
            force_replacement=True, homo_prob=1.0,
        )
        assert not _noop(remove, add)
        target = int(add[0, 1])
        assert target in community_counts
        community_counts[target] += 1

    community_p3 = community_counts[3] / n_samples
    assert abs(community_p3 - 2.0 / 3.0) < 0.04
