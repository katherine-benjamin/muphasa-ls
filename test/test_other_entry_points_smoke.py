"""Smoke tests for the non-spatiotemporal Python entry points.

These exercise `presentation_dm`, `presentation_FIrep`, `presentation`, and
`groebner_bases` with small deterministic inputs. The point is to catch
regressions in code paths that the spatiotemporal char-tests don't cover —
specifically `compute_presentation_2p` and `compute_minimal_generating_set`,
which we will move out of `main.cpp` during the extraction.

These are NOT exhaustive characterisations; they're cheap shape/content checks.

Known caveat (logged in memory/project_open_questions.md): all three of
`presentation`, `presentation_dm`, `presentation_FIrep` have a bug in their
3+-param branch where the result is computed but discarded. These tests
stay in the 2-param regime to sidestep that.
"""
import numpy as np
import pytest

from mph import (
    GradedMatrix,
    groebner_bases,
    presentation,
    presentation_dm,
    presentation_FIrep,
)


# ---------- shared input: unit square in 2D ----------
#
# Vertices:    0 = (0, 0)   1 = (1, 0)   2 = (1, 1)   3 = (0, 1)
# Squared edge distances:   1   for unit edges,   2   for diagonals.
# x-coordinate filter:                  [0, 1, 1, 0].

UNIT_SQUARE_SQDIST = np.array([[
    [0, 1, 2, 1],
    [1, 0, 1, 2],
    [2, 1, 0, 1],
    [1, 2, 1, 0],
]], dtype=np.float64)  # shape (1 metric, 4 points, 4 points)

UNIT_SQUARE_X_FILTER = np.array([[0.0, 1.0, 1.0, 0.0]])  # shape (1 filter, 4)


# ---------- presentation_dm: cycle alive ----------

def test_presentation_dm_open_square_cycle_alive():
    """mmv=1.5 < sqdist of diagonal (=2), so no triangles form. The 4-edge
    cycle is born at grade [1, 1] and never killed → presentation has 1 row,
    0 cols."""
    res = presentation_dm(
        UNIT_SQUARE_SQDIST, max_metric_values=[1.5], filters=UNIT_SQUARE_X_FILTER, hom_dim=1
    )
    assert isinstance(res, GradedMatrix)
    assert res.column_grades == []
    assert res.row_grades == [[1, 1]]
    assert res.matrix == []


# ---------- presentation_dm: cycle killed ----------

def test_presentation_dm_filled_square_cycle_killed():
    """mmv=2.5 > sqdist of diagonal (=2), so triangles form at grade [2, 1].
    The cycle generator at [1, 1] gets a relation column at [2, 1]."""
    res = presentation_dm(
        UNIT_SQUARE_SQDIST, max_metric_values=[2.5], filters=UNIT_SQUARE_X_FILTER, hom_dim=1
    )
    assert isinstance(res, GradedMatrix)
    assert res.row_grades == [[1, 1]]
    assert res.column_grades == [[2, 1]]
    # one relation column with a single entry pointing at row 0
    assert res.matrix == [[(1, 0)]]


# ---------- presentation_FIrep ----------

def test_presentation_FIrep_hand_built_square():
    """Hand-build the FIrep that would describe the unit square + a dummy
    triangle at far grade. Exercises compute_presentation_2p the same way
    presentation_dm does, but with integer-valued grades supplied directly."""
    # Edges of the square as columns of low_matrix (rows = vertices)
    low_matrix = np.array([
        [1, 0, 0, 1],   # vertex 0
        [1, 1, 0, 0],   # vertex 1
        [0, 1, 1, 0],   # vertex 2
        [0, 0, 1, 1],   # vertex 3
    ])
    # Edges:    e_01     e_12     e_23     e_30
    col_grades_l = [[1, 1], [1, 1], [1, 1], [1, 0]]
    # Single dummy "triangle" at far grade — boundary touches all 4 edges.
    high_matrix = np.array([[1], [1], [1], [1]])
    col_grades_h = [[100, 100]]

    res = presentation_FIrep(high_matrix, col_grades_h, low_matrix, col_grades_l)
    assert isinstance(res, GradedMatrix)
    assert res.column_grades == [[100, 100]]
    assert res.row_grades == [[1, 1]]


# ---------- presentation (point-cloud entry) ----------

def test_presentation_open_square_cycle_alive():
    """Same setup as test_presentation_dm_open_square_cycle_alive but going
    through the point-cloud entry. The 4-edge cycle is born at grade [1, 1]
    and never killed → 1 row, 0 cols."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    res = presentation(pts, metrics=["euclidean"], max_metric_values=[1.5], filters=["0"], hom_dim=1)
    assert isinstance(res, GradedMatrix)
    assert res.column_grades == []
    assert res.row_grades == [[1, 1]]
    assert res.matrix == []


# ---------- groebner_bases ----------

def test_groebner_bases_small_random():
    """Doesn't exercise our extraction targets (uses computeGroebnerBases_gradeopt_min)
    but defends the public API surface during step 4 simplifications."""
    np.random.seed(0)
    matrix = np.random.choice([0, 1], size=(8, 12), p=[0.5, 0.5])
    column_grades = [list(np.random.choice(50, size=(2,))) for _ in range(12)]

    image, kernel = groebner_bases(matrix, column_grades)
    assert isinstance(image, GradedMatrix)
    assert isinstance(kernel, GradedMatrix)
    # Pin counts so a regression that empties the output gets caught
    assert len(image.column_grades) == 15
    assert len(image.row_grades) == 8
    assert len(kernel.column_grades) == 4
    assert len(kernel.row_grades) == 12
