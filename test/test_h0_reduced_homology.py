"""Pin the reduced-homology convention in degree 0.

The spatiotemporal pipeline computes *reduced* homology H~_0 in degree 0: a
connected input has no surviving ("infinite") component, and k connected
components give k-1 essential features rather than k. This is not the classical
unreduced convention (which would keep one infinite bar per component).

Mechanism (verified, see also the comment in src/cpp/rips.h add_boundary_columns):
for hom_dim=0 the dimension-(-1) "low" simplex list is empty, so every vertex
column of the degree-0 boundary map collapses onto a single phantom augmentation
generator. The kernel of that augmented boundary map has dimension
(#components - 1), which is exactly reduced H~_0.

These tests lock that behaviour so it cannot silently flip to unreduced (or
break) under a refactor or rebuild. If the convention is ever deliberately
changed to unreduced, update these expectations together with the code.
"""

import numpy as np
import pytest

from mph import compute_spatiotemporal_landscapes_sparse


def _stationary(points, n_timesteps=2):
    """Repeat a (n_agents, n_dims) point cloud across n_timesteps."""
    points = np.asarray(points, dtype=np.float64)
    return np.repeat(points[:, None, :], n_timesteps, axis=1)


def _n_alive_at_max_radius(landscape, n_timesteps=2, max_metric_value=0.5, n_layers=8):
    """Count landscape layers that are still positive just below the max radius,
    evaluated over the full time window. With well-separated, never-merging
    clusters this equals the number of essential (reduced) H~_0 features."""
    r = max_metric_value * 0.99
    top = float(n_timesteps - 1)
    return sum(1 for k in range(1, n_layers + 1) if landscape.eval((top, top, r), k) > 0.0)


# Clusters placed 3 apart so nothing merges below max_metric_value=0.5.
@pytest.mark.parametrize(
    "points, n_components",
    [
        ([[0.0, 0.0, 0.0]], 1),
        ([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], 2),
        ([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]], 3),
        ([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0], [9.0, 0.0, 0.0]], 4),
    ],
)
def test_reduced_h0_rank_is_components_minus_one(points, n_components):
    """k separated components => exactly k-1 essential H~_0 features (reduced)."""
    traj = _stationary(points, n_timesteps=2)
    res = compute_spatiotemporal_landscapes_sparse(traj, max_metric_value=0.5, hom_dim=0)
    alive = _n_alive_at_max_radius(res)
    assert alive == n_components - 1, (
        f"reduced H~_0 should have rank #components-1 = {n_components - 1}, "
        f"but {alive} features are alive at max radius (pairings={res.pairings})"
    )


def test_single_point_has_no_essential_h0_feature():
    """The sharpest statement of the convention: one component => zero pairings.

    Unreduced H_0 would give a single infinite feature here; reduced H~_0 of a
    connected space is trivial, so the landscape is empty.
    """
    res = compute_spatiotemporal_landscapes_sparse(
        _stationary([[0.0, 0.0, 0.0]]), max_metric_value=2.0, hom_dim=0
    )
    assert res.pairings == [], f"expected reduced (empty) H~_0, got {res.pairings}"


def test_connected_cloud_h0_landscape_collapses_past_merge():
    """A connected cloud has no surviving component: the H~_0 landscape must
    decay to 0 once every pair has merged, rather than growing like ~radius
    (which is what an unreduced essential class would do)."""
    traj = _stationary([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # merge at radius 1
    res = compute_spatiotemporal_landscapes_sparse(traj, max_metric_value=10.0, hom_dim=0)
    assert res.eval((1.0, 1.0, 2.0), 1) == 0.0
    assert res.eval((1.0, 1.0, 8.0), 1) == 0.0
