# muphasa-ls

muphasa-ls computes sparse persistence landscapes of spatiotemporal Rips trifiltrations, the 3-parameter persistent homology of point clouds that move over time. It accompanies the paper *Topology of spatiotemporal trajectories*.

It is a fork of [Muphasa](https://github.com/olivergafvert/muphasa), by Matías R. Bender, Oliver Gäfvert and Michael Lesnick, which computes minimal presentations of multiparameter persistent homology. This fork was developed by Oliver Gäfvert, Katherine Benjamin and Silviana Amethyst. It adds:

- spatiotemporal Rips trifiltrations of trajectories, and of tree- and forest-like data where points divide or appear over time;
- fast computation and evaluation of sparse persistence landscapes from the Gröbner bases of the presentation.

The code used to run the experiments in the paper is archived separately.

## Installation

You need a C++ compiler, Boost headers and Python 3. From the root of this repository:

```
pip install .
```

If Boost is not in `/opt/homebrew/include` (macOS) or `/usr/local/include` (otherwise), set `BOOST_INC_DIR` to its include directory first.

The Python package is imported as `mph`.

## Usage

A trajectory is an array of shape `(n_points, n_times, dim)`.

```python
import numpy as np
import mph

rng = np.random.default_rng(0)
traj = rng.normal(size=(20, 10, 2)).cumsum(axis=1)   # 20 points, 10 time steps, 2D

# Sparse H1 landscape, up to Rips radius 5
L = mph.compute_spatiotemporal_landscapes_sparse(traj, max_metric_value=5.0, hom_dim=1)

# Evaluate the first 3 landscape layers on a grid of grades
T = traj.shape[1]
i, j, r = np.meshgrid(np.arange(T), np.arange(T), np.linspace(0, 5, 50), indexing="ij")
grades = np.stack([i.ravel(), j.ravel(), r.ravel()], axis=1).astype(float)
values = L.eval2(grades, k_max=3)                    # shape (len(grades), 3)

# Save and reload
L.save("landscape.slan")
L = mph.SparseLandscape.load("landscape.slan")
```

A grade is `(T - 1 - start, end, radius)`, where `start` and `end` are time indices, so that the trifiltration is increasing in every coordinate.

For tree- or forest-like data, pass a list of position arrays, one per time step, and a list of parent indices into the previous time step (`-1` for points with no parent):

```python
L = mph.compute_spatiotemporal_landscapes_tree_sparse(positions_per_t, parents_per_t,
                                                      max_metric_value=5.0, hom_dim=2)
```

The original Muphasa interface (`mph.presentation`, `mph.presentation_dm`, `mph.presentation_FIrep`, `mph.groebner_bases`) is still available.

## Tests

```
pip install pytest
pytest test
```

## Console version

To compile only the original Muphasa command-line tool:

```
mkdir build; cd build
cmake ../src/cpp
cmake --build .
./mph ../examples/example1.txt
./mph --firep ../examples/example2.firep
```

## License

MIT; see `LICENSE`.
