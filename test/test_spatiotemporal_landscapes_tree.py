"""Tests for the tree-input variant of the spatiotemporal landscape pipeline.

Tree input expresses lineage data — agents that branch (mitosis) or are born
mid-stream — as per-timestep position lists plus parent indices. The vertex
set of the resulting complex is the leaves of the lineage forest (every node
with no children, including lineages that terminate before the final
timestep); a leaf's vertex is only present in time windows overlapping its
lifespan.

Most of the engine is shared with the point-cloud pipeline, so the keystone
tests are equivalence checks: any input that can be expressed both ways
should produce identical landscapes.
"""

import numpy as np
import pytest

from mph import (
    SparseLandscape,
    compute_spatiotemporal_landscapes_sparse,
    compute_spatiotemporal_landscapes_tree_sparse,
)

from _complex_fixtures import COMPLEX_FIXTURES
from test_spatiotemporal_landscapes import _assert_pairings_equal, _stationary_trajectory


# ---------- helpers ----------


def _trajectories_to_degenerate_tree(trajectories):
    """Express a (n_agents, n_timesteps, n_dims) trajectories tensor as the
    equivalent tree where every agent exists from t=0 and inherits from itself
    (no branching, no births/deaths). Output is suitable for passing to
    compute_spatiotemporal_landscapes_tree_sparse."""
    n_agents, n_timesteps, _ = trajectories.shape
    positions_per_t = [trajectories[:, t, :].copy() for t in range(n_timesteps)]
    parents_per_t = [np.full(n_agents, -1, dtype=np.int32)]
    for _ in range(n_timesteps - 1):
        parents_per_t.append(np.arange(n_agents, dtype=np.int32))
    return positions_per_t, parents_per_t


def _tree_to_far_parked_trajectories(positions_per_t, parents_per_t, far_value=1000.0):
    """Convert a tree input into the equivalent (n_leaves, T, dim) trajectory
    tensor: each leaf of the lineage tree (every node with no children, not
    just final-timestep nodes) becomes a separate trajectory. At timesteps
    where the leaf is alive, position is its ancestor's position; at timesteps
    where it isn't (before birth or after death), position is parked at a
    unique far location so the squared distance to anything else (including
    other parked leaves) exceeds any reasonable max_metric_value^2 and the
    engine treats edges to it as missing, mirroring the tree pipeline's
    sentinel.

    Each leaf gets a distinct parking location ((li+1) * far_value, repeated
    in every dim). Without that, two leaves that are both dead at the same
    timestep would share parking and produce a spurious zero-distance edge.

    Useful for equivalence tests: the tree pipeline on (positions_per_t,
    parents_per_t) should produce the same pairings as the trajectory
    pipeline on _tree_to_far_parked_trajectories(...).
    """
    T = len(positions_per_t)
    if T == 0:
        return np.zeros((0, 0, 3), dtype=np.float64)

    n_per_t = [p.shape[0] for p in positions_per_t]
    is_referenced = [np.zeros(n, dtype=bool) for n in n_per_t]
    for t in range(1, T):
        for p in parents_per_t[t]:
            if p >= 0:
                is_referenced[t - 1][int(p)] = True

    leaves = [(T - 1, idx) for idx in range(n_per_t[T - 1])]
    for t in range(T - 1):
        for idx in range(n_per_t[t]):
            if not is_referenced[t][idx]:
                leaves.append((t, idx))

    dim = positions_per_t[0].shape[1]
    park_per_leaf = (np.arange(len(leaves), dtype=np.float64) + 1.0) * far_value
    trajectories = np.broadcast_to(
        park_per_leaf[:, None, None], (len(leaves), T, dim)
    ).copy()

    for li, (t_die, idx) in enumerate(leaves):
        cur = idx
        for t in range(t_die, -1, -1):
            if cur < 0:
                break
            trajectories[li, t] = positions_per_t[t][cur]
            cur = int(parents_per_t[t][cur]) if t > 0 else -1
    return trajectories


def _random_branching_dataset(seed, T, n_roots, split_prob, drift_std, dim=3):
    """Generate a random branching tree (mitosis-style: each agent at t-1
    produces 1 or 2 children at t, with no deaths and no late births), and
    return both the tree-input form *and* the equivalent pointcloud form
    where each leaf's trajectory traces its ancestors back through time.

    Because every leaf has a non-null ancestor at every timestep (no -1s
    after t=0), the two representations describe the same system exactly,
    so the engine should produce identical landscapes on either."""
    np.random.seed(seed)

    positions_per_t = [np.random.randn(n_roots, dim).astype(np.float64)]
    parents_per_t = [np.full(n_roots, -1, dtype=np.int32)]

    for _ in range(1, T):
        prev_positions = positions_per_t[-1]
        new_positions = []
        new_parents = []
        for i in range(prev_positions.shape[0]):
            n_children = 2 if np.random.random() < split_prob else 1
            for _ in range(n_children):
                drift = drift_std * np.random.randn(dim)
                new_positions.append(prev_positions[i] + drift)
                new_parents.append(i)
        positions_per_t.append(np.array(new_positions, dtype=np.float64))
        parents_per_t.append(np.array(new_parents, dtype=np.int32))

    n_leaves = positions_per_t[-1].shape[0]
    trajectories = np.zeros((n_leaves, T, dim), dtype=np.float64)
    for leaf in range(n_leaves):
        ancestor = leaf
        trajectories[leaf, T - 1] = positions_per_t[T - 1][ancestor]
        for t in range(T - 2, -1, -1):
            ancestor = parents_per_t[t + 1][ancestor]
            trajectories[leaf, t] = positions_per_t[t][ancestor]

    return positions_per_t, parents_per_t, trajectories


# ---------- equivalence: tree should match point-cloud on identical data ----------


def test_tree_matches_pointcloud_on_stationary_square():
    trajectories = _stationary_trajectory(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        n_timesteps=2,
    )
    positions_per_t, parents_per_t = _trajectories_to_degenerate_tree(trajectories)

    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)
    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )

    _assert_pairings_equal(tree.pairings, pc.pairings)


@pytest.mark.parametrize("fixture_name", list(COMPLEX_FIXTURES))
def test_tree_matches_pointcloud_on_complex_fixture(fixture_name):
    """For any (non-tree) trajectories, the degenerate-tree representation
    should produce the exact same landscape as the point-cloud entry."""
    trajectories, max_metric_value, hom_dim = COMPLEX_FIXTURES[fixture_name]()
    positions_per_t, parents_per_t = _trajectories_to_degenerate_tree(trajectories)

    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value, hom_dim)
    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value, hom_dim
    )

    _assert_pairings_equal(tree.pairings, pc.pairings)


@pytest.mark.parametrize("seed", [1, 7, 42])
@pytest.mark.parametrize("hom_dim", [0, 1])
def test_tree_matches_pointcloud_on_random_branching(seed, hom_dim):
    """A random branching process (varying numbers of agents per timestep,
    real branching, scrambled parent indices) is the strongest equivalence
    test we have. Whatever the topology, comparing against the trace-the-
    ancestor pointcloud catches whole classes of ancestor-walk bugs.

    hom_dim=0 additionally pins that the lifespan gating of vertex births is
    inactive when every lineage spans the full sequence (no deaths or late
    births here), so degree-0 output matches the point-cloud path exactly."""
    positions_per_t, parents_per_t, trajectories = _random_branching_dataset(
        seed=seed, T=4, n_roots=3, split_prob=0.4, drift_std=0.3,
    )

    pc = compute_spatiotemporal_landscapes_sparse(
        trajectories, max_metric_value=2.0, hom_dim=hom_dim
    )
    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=hom_dim,
    )

    _assert_pairings_equal(tree.pairings, pc.pairings)


# ---------- ancestor walk + sister-cells DM ----------


def test_sister_cells_share_ancestor():
    """Mitosis tree: 1 root at t=0 → 2 cells at t=1 → 4 leaves at t=2 forming
    a unit square. We check the ancestor walk (and the sister-cells-share-an-
    ancestor invariant) by comparing against an equivalent point cloud where
    each leaf's position-over-time is its ancestor's positions: sisters then
    overlap exactly at the timesteps before they diverged."""
    positions_per_t = [
        np.array([[0.0, 0.5, 0.0]]),                              # t=0: 1 ancestor
        np.array([[0.0, 0.5, 0.0], [1.0, 0.5, 0.0]]),             # t=1: 2 cells
        np.array([                                                # t=2: square corners
            [0.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
        ]),
    ]
    parents_per_t = [
        np.array([-1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 0, 1, 1], dtype=np.int32),
    ]

    # Equivalent trajectories: leaf i's position at time t is its ancestor's position at t.
    # Leaves 0,1 descend from cell 0 at t=1; leaves 2,3 descend from cell 1.
    # All four share the single ancestor at t=0.
    trajectories = np.array([
        [[0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.5, 0.0], [1.0, 0.5, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.5, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 0.0]],
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)

    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_scrambled_parents_resolve_correctly():
    """Parent indices are not equal to (and not a simple function of) own
    indices: leaves alternate between two ancestors at the previous timestep.
    Catches the 'I assumed parent[i] = i (or i // 2)' bug class."""
    # t=0: 1 root. t=1: 2 cells at A, B. t=2: 4 leaves with parents [1, 0, 1, 0]
    # so leaves 0,2 descend from B and leaves 1,3 descend from A — opposite of
    # the natural [0,0,1,1] order.
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        np.array([
            [2.0, -0.5, 0.0],   # leaf 0: from B
            [0.0, -0.5, 0.0],   # leaf 1: from A
            [2.0,  0.5, 0.0],   # leaf 2: from B
            [0.0,  0.5, 0.0],   # leaf 3: from A
        ]),
    ]
    parents_per_t = [
        np.array([-1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([1, 0, 1, 0], dtype=np.int32),
    ]

    trajectories = np.array([
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, -0.5, 0.0]],   # leaf 0: root → B → own
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -0.5, 0.0]],   # leaf 1: root → A → own
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0,  0.5, 0.0]],   # leaf 2: root → B → own
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0,  0.5, 0.0]],   # leaf 3: root → A → own
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=3.0, hom_dim=1
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=3.0, hom_dim=1)

    _assert_pairings_equal(tree.pairings, pc.pairings)


# ---------- spatially distant dying lineages don't affect the result ----------
#
# Under the current semantics every leaf of the lineage tree is a vertex of
# the complex (not just final-timestep agents). Edges to a leaf are sentinel
# at any timestep where it isn't alive, so a leaf positioned far enough that
# its alive-timestep distances are also above max_metric_value contributes
# nothing in degree >= 1 (in degree 0 it is its own component while alive;
# see the lifespan-gating section below). These three tests confirm that a
# far-parked dying lineage produces the same H_1 pairings as an input without
# it. They predate the extension to intermediate leaves; that extension does
# not change their outcome.


def test_far_phantom_root_does_not_affect_result():
    """Adding a 'phantom' agent at a mid timestep that has no descendants in
    the final timestep, parked spatially far from everything else, should not
    change the landscape."""
    positions_per_t_clean = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    ]
    parents_per_t_clean = [
        np.array([-1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
    ]

    # Same data plus an extra t=0 agent whose lineage doesn't propagate.
    positions_per_t_phantom = [
        np.array([[0.0, 0.0, 0.0], [99.0, 99.0, 99.0]]),
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    ]
    parents_per_t_phantom = [
        np.array([-1, -1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
    ]

    clean = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t_clean, parents_per_t_clean, max_metric_value=5.0, hom_dim=1
    )
    phantom = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t_phantom, parents_per_t_phantom, max_metric_value=5.0, hom_dim=1
    )

    _assert_pairings_equal(phantom.pairings, clean.pairings)


def test_far_dying_branch_in_richer_tree_does_not_affect_result():
    """A side-lineage that splits off at t=1 and dies at t=2 (before the final
    timestep t=3), parked far from everything else, contributes only sentinel
    edges and so the result equals one computed on the same tree with that
    branch stripped out. The surviving lineages form a unit square at t=3 so
    the comparison has non-trivial H_1 to match against (otherwise the
    equivalence would be vacuous)."""
    # Surviving lineages: one root → one cell at t=1 → 4 cells (square) at t=2
    # → 4 cells (same square) at t=3. Phantom: same root produces a side cell
    # at t=1 that propagates to t=2 and then dies at t=3.
    positions_full = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0]]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [5.0, 5.0, 0.0],
        ]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
    ]
    parents_full = [
        np.array([-1], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
        np.array([0, 0, 0, 0, 1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    positions_stripped = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
    ]
    parents_stripped = [
        np.array([-1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0, 0, 0, 0], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    full = compute_spatiotemporal_landscapes_tree_sparse(
        positions_full, parents_full, max_metric_value=2.0, hom_dim=1,
    )
    stripped = compute_spatiotemporal_landscapes_tree_sparse(
        positions_stripped, parents_stripped, max_metric_value=2.0, hom_dim=1,
    )

    assert stripped.pairings, "expected non-trivial H_1 from the stripped tree"
    _assert_pairings_equal(full.pairings, stripped.pairings)


def test_far_dying_subtree_with_internal_branching_does_not_affect_result():
    """A whole sub-tree (branching internally before all branches die), parked
    far from everything else, contributes only sentinel edges and the result
    equals one with that sub-tree stripped out. Exercises a code path that a
    flat dying lineage doesn't: ancestor walks for two leaves of the dying
    subtree resolve to distinct ancestors at t=2 but a shared ancestor at t=1
    (sister-cells invariant), and we want to confirm both leaves still produce
    only sentinel edges to the rest of the tree."""
    # Surviving lineage: root_a → main → 4 cells (unit square) at t=2 → same
    # square at t=3. Dying subtree: root_b → side at t=1 → 2 side-kids at t=2
    # → both die at t=3.
    positions_full = [
        np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [10.0, 10.0, 0.0], [12.0, 10.0, 0.0],
        ]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
    ]
    parents_full = [
        np.array([-1, -1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([0, 0, 0, 0, 1, 1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    positions_stripped = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
    ]
    parents_stripped = [
        np.array([-1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([0, 0, 0, 0], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    full = compute_spatiotemporal_landscapes_tree_sparse(
        positions_full, parents_full, max_metric_value=2.0, hom_dim=1,
    )
    stripped = compute_spatiotemporal_landscapes_tree_sparse(
        positions_stripped, parents_stripped, max_metric_value=2.0, hom_dim=1,
    )

    assert stripped.pairings, "expected non-trivial H_1 from the stripped tree"
    _assert_pairings_equal(full.pairings, stripped.pairings)


# ---------- missing ancestor → max_metric_value sentinel ----------


def test_late_birth_treated_as_missing_edge():
    """A leaf born at the final timestep has no ancestor at earlier times.
    The result should equal one where an equivalent point cloud places that
    leaf so far away at t=0 that all its t=0 distances exceed
    max_metric_value — i.e. both paths see the same edges as 'missing'."""
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, -1], dtype=np.int32),
    ]

    # Equivalent point cloud: 4 agents; agent 3 is parked far enough away at t=0
    # that the squared distance exceeds max_metric_value^2, so the engine treats
    # those edges as missing — same as the tree path's max_metric_value sentinel.
    trajectories = np.array([
        [[0.0,    0.0,    0.0],    [0.0, 0.0, 0.0]],
        [[1.0,    0.0,    0.0],    [1.0, 0.0, 0.0]],
        [[1.0,    1.0,    0.0],    [1.0, 1.0, 0.0]],
        [[1000.0, 1000.0, 1000.0], [0.0, 1.0, 0.0]],
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)

    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_late_birth_propagates_through_multiple_timesteps():
    """A leaf born several timesteps after t=0 must have ancestor=-1 at *all*
    earlier timesteps, not just where parent=-1 first appears. Exercises the
    -1-propagation in build_ancestor_lookup over T > 2 (the late_birth test
    above only has T=2)."""
    # T=4. Lineages 0,1,2 form a triangle from t=0; lineage 3 is born at t=2,
    # so leaf 3 should have ancestor=-1 at both t=0 and t=1.
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1, 2, -1], dtype=np.int32),  # leaf 3 born here
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    # Equivalent point cloud: leaf 3 parked far away at t=0 and t=1.
    trajectories = np.array([
        [[0.0,    0.0,    0.0],    [0.0,    0.0,    0.0],    [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0,    0.0,    0.0],    [1.0,    0.0,    0.0],    [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[1.0,    1.0,    0.0],    [1.0,    1.0,    0.0],    [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        [[1000.0, 1000.0, 1000.0], [1000.0, 1000.0, 1000.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)

    _assert_pairings_equal(tree.pairings, pc.pairings)


# ---------- early death and intermediate-only leaves ----------


def test_early_death_treated_as_missing_edge():
    """A leaf alive only at the first timestep (dies before T-1) has no
    ancestor at later timesteps; the result equals one where an equivalent
    point cloud parks that leaf far away at later timesteps so the squared
    distance exceeds max_metric_value^2. Symmetric to late_birth."""
    # T=2. Lineages 0..2 persist; lineage 3 is alive only at t=0.
    positions_per_t = [
        np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ]),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
    ]

    # Equivalent point cloud: 4 trajectories; agent 3 parked far at t=1.
    trajectories = np.array([
        [[0.0,    0.0,    0.0],    [0.0, 0.0, 0.0]],
        [[1.0,    0.0,    0.0],    [1.0, 0.0, 0.0]],
        [[1.0,    1.0,    0.0],    [1.0, 1.0, 0.0]],
        [[0.0,    1.0,    0.0],    [1000.0, 1000.0, 1000.0]],
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1,
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)
    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_early_death_propagates_through_multiple_timesteps():
    """A leaf that dies several timesteps before T-1 must have ancestor=-1 at
    *all* later timesteps, not just where its descendants first stop appearing.
    Exercises the after-death NO_PARENT propagation in build_ancestor_lookup
    over T > 2 (symmetric to late_birth_propagates)."""
    # T=4. Lineages 0,1,2 form a triangle from t=0 through t=3. Lineage 3 is
    # alive at t=0 and t=1 only, then has no descendant at t=2 or t=3.
    square = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    positions_per_t = [
        np.array(square),
        np.array(square),
        np.array(triangle),
        np.array(triangle),
    ]
    parents_per_t = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.int32),
    ]

    trajectories = np.array([
        [[0.0, 0.0, 0.0]] * 4,
        [[1.0, 0.0, 0.0]] * 4,
        [[1.0, 1.0, 0.0]] * 4,
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1000.0, 1000.0, 1000.0],
            [1000.0, 1000.0, 1000.0],
        ],
    ], dtype=np.float64)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1,
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)
    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_intermediate_only_leaf_matches_far_parked_pointcloud():
    """A leaf born and dying at an interior timestep should match a trajectory
    pipeline where the leaf is parked far at every timestep it isn't alive.
    Uses _tree_to_far_parked_trajectories so the equivalence is constructed
    automatically from the same tree."""
    # T=3. Unit square persists throughout. Phantom at the centroid is born
    # at t=1 and has no descendant at t=2.
    square = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    positions_per_t = [
        np.array(square),
        np.array(square + [[0.5, 0.5, 0.0]]),
        np.array(square),
    ]
    parents_per_t = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, 3, -1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    trajectories = _tree_to_far_parked_trajectories(positions_per_t, parents_per_t)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1,
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)
    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_close_intermediate_leaf_changes_pairings_vs_stripped():
    """Strong test for the new feature. A phantom positioned close enough to
    participate (centroid of a unit square) and alive only at an interior
    timestep changes the resulting pairings: at that timestep the phantom
    triangulates the square cycle. Under the old final-timestep-only
    semantics this phantom would have been dropped and the result would have
    matched the stripped input, so this test would have failed there."""
    square = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    positions_full = [
        np.array(square),
        np.array(square + [[0.5, 0.5, 0.0]]),
        np.array(square),
    ]
    parents_full = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, 3, -1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]
    positions_stripped = [np.array(square), np.array(square), np.array(square)]
    parents_stripped = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    full = compute_spatiotemporal_landscapes_tree_sparse(
        positions_full, parents_full, max_metric_value=2.0, hom_dim=1,
    )
    stripped = compute_spatiotemporal_landscapes_tree_sparse(
        positions_stripped, parents_stripped, max_metric_value=2.0, hom_dim=1,
    )

    assert stripped.pairings, "expected non-trivial H_1 from the stripped tree"
    with pytest.raises(AssertionError):
        _assert_pairings_equal(full.pairings, stripped.pairings)


def test_mixed_lifetime_leaves_match_far_parked_pointcloud():
    """Multiple leaves with different birth/death times. Tree pipeline matches
    the trajectory pipeline where each leaf is parked far at timesteps it
    isn't alive. Covers the case where leaves are dispersed in time."""
    # T=4. Unit square persists. Phantom A alive only at t=1 at the centroid.
    # Phantom B alive only at t=2 at a different position.
    square = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    positions_per_t = [
        np.array(square),
        np.array(square + [[0.5, 0.5, 0.0]]),
        np.array(square + [[0.5, 0.0, 0.0]]),
        np.array(square),
    ]
    parents_per_t = [
        np.array([-1, -1, -1, -1], dtype=np.int32),
        np.array([0, 1, 2, 3, -1], dtype=np.int32),
        np.array([0, 1, 2, 3, -1], dtype=np.int32),
        np.array([0, 1, 2, 3], dtype=np.int32),
    ]

    trajectories = _tree_to_far_parked_trajectories(positions_per_t, parents_per_t)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1,
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)
    _assert_pairings_equal(tree.pairings, pc.pairings)


# ---------- degree-0 vertex births are gated by lifespan ----------
#
# A leaf's vertex is born in window [s, e] iff the leaf is alive at some
# timestep in [s, e] (the window overlaps its lifespan). Without this gating
# every leaf was present in every window at radius 0, so a leaf whose lifespan
# missed a window appeared there as a spurious isolated component: an
# essential ramp growing with r in the degree-0 landscape, stacked on top of
# the genuine finite merge tents. See notebooks/tree_vertex_birth_fix.md.
#
# Grade convention reminder: eval takes (inverted_start, end, radius) with
# inverted_start = T - 1 - start, so the single-frame slice [t, t] is the
# grade (T - 1 - t, t, r).


def test_dead_leaf_is_not_a_component_after_death():
    """Two far-separated lineages; lineage 1 dies after t=0. On the slice
    [1, 1] only lineage 0 is present, so reduced H~_0 is trivial there.
    Before the lifespan gating the dead leaf was an isolated component on
    every slice and the [1, 1] evaluation was > 0."""
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1, -1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    ]
    res = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=0.5, hom_dim=0
    )

    r = 0.49
    # Slice [1, 1]: one point, reduced rank 0.
    assert res.eval((0.0, 1.0, r), 1) == 0.0
    # Slice [0, 0]: two never-merging points, reduced rank 1.
    assert res.eval((1.0, 0.0, r), 1) > 0.0
    # Full window [0, 1] overlaps the dead leaf's lifespan, so it is still
    # present there (born once, never removed as the window grows): rank 1.
    assert res.eval((1.0, 1.0, r), 1) > 0.0


def test_dying_leaf_still_merges_while_alive():
    """Lineage 1 sits at distance 1 from lineage 0 and dies after t=0. On
    slice [0, 0] the two components merge at radius 1 (a finite tent); on
    slice [1, 1] there is a single point and the landscape is zero at every
    radius. Before the gating, the dead leaf produced an essential ramp on
    [1, 1] growing with r."""
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1, -1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    ]
    res = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=10.0, hom_dim=0
    )

    # Slice [0, 0]: finite tent between component birth (r=0) and merge (r=1).
    assert res.eval((1.0, 0.0, 0.5), 1) > 0.0
    assert res.eval((1.0, 0.0, 2.0), 1) == 0.0
    # Slice [1, 1]: zero everywhere, including far above the merge radius.
    assert res.eval((0.0, 1.0, 0.5), 1) == 0.0
    assert res.eval((0.0, 1.0, 8.0), 1) == 0.0


def test_late_born_leaf_absent_before_birth():
    """Symmetric to early death: lineage 1 is born at t=1, so slice [0, 0]
    sees only the root lineage (rank 0) while slice [1, 1] sees two
    never-merging points (rank 1). Exercises the e >= b_l half of the
    overlap condition."""
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1], dtype=np.int32),
        np.array([0, -1], dtype=np.int32),
    ]
    res = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=0.5, hom_dim=0
    )

    r = 0.49
    assert res.eval((1.0, 0.0, r), 1) == 0.0
    assert res.eval((0.0, 1.0, r), 1) > 0.0


def test_interior_lifespan_component_present_exactly_on_overlapping_windows():
    """T=3; a far-parked lineage is alive only at t=1. Its isolated component
    appears on every window overlapping {t=1} and on no window missing it,
    pinning both halves of the overlap condition and the functoriality of
    vertex presence (monotone above the minimal grades, absent below)."""
    positions_per_t = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
    ]
    parents_per_t = [
        np.array([-1], dtype=np.int32),
        np.array([0, -1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    ]
    res = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=0.5, hom_dim=0
    )

    r = 0.49
    # Windows missing t=1: the single-frame slices [0, 0] and [2, 2].
    assert res.eval((2.0, 0.0, r), 1) == 0.0
    assert res.eval((0.0, 2.0, r), 1) == 0.0
    # Windows overlapping t=1: [1, 1], [0, 1], [1, 2], [0, 2].
    assert res.eval((1.0, 1.0, r), 1) > 0.0
    assert res.eval((2.0, 1.0, r), 1) > 0.0
    assert res.eval((1.0, 2.0, r), 1) > 0.0
    assert res.eval((2.0, 2.0, r), 1) > 0.0


# ---------- boundary semantics ----------


def test_max_metric_value_is_strict_upper_bound():
    """Edges of length >= max_metric_value are rejected by the dynamic Rips
    (try_extend_at_timestep uses '>='). On a unit square, max_metric_value=1.0
    (= side length) admits no 4-cycle and produces no birth events; well above
    the boundary, the cycle becomes admissible and births appear."""
    points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    positions_per_t = [np.array(points, dtype=np.float64)]
    parents_per_t = [np.array([-1, -1, -1, -1], dtype=np.int32)]

    at_boundary = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=1.0, hom_dim=1
    )
    above = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=1.5, hom_dim=1
    )

    assert at_boundary.pairings == []
    assert above.pairings != []


# ---------- edge cases ----------


def test_empty_input_returns_empty_landscape():
    res = compute_spatiotemporal_landscapes_tree_sparse([], [], max_metric_value=1.0, hom_dim=1)
    assert isinstance(res, SparseLandscape)
    assert res.pairings == []


def test_single_timestep_matches_static_pointcloud():
    points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    positions_per_t = [np.array(points, dtype=np.float64)]
    parents_per_t = [np.array([-1, -1, -1, -1], dtype=np.int32)]

    trajectories = np.array(points, dtype=np.float64)[:, None, :]  # (4, 1, 3)

    tree = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    pc = compute_spatiotemporal_landscapes_sparse(trajectories, max_metric_value=2.0, hom_dim=1)

    _assert_pairings_equal(tree.pairings, pc.pairings)


def test_single_leaf_returns_empty_landscape():
    """One vertex → no edges or triangles → no H_1."""
    positions_per_t = [np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 1.0]])]
    parents_per_t = [np.array([-1], dtype=np.int32), np.array([0], dtype=np.int32)]
    res = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=5.0, hom_dim=1
    )
    assert res.pairings == []


# ---------- determinism ----------


def test_tree_pipeline_is_deterministic():
    trajectories = _stationary_trajectory(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        n_timesteps=2,
    )
    positions_per_t, parents_per_t = _trajectories_to_degenerate_tree(trajectories)

    a = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    b = compute_spatiotemporal_landscapes_tree_sparse(
        positions_per_t, parents_per_t, max_metric_value=2.0, hom_dim=1
    )
    _assert_pairings_equal(a.pairings, b.pairings, tol=0.0)
