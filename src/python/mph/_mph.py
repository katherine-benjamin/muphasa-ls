import functools
import math
from typing import List, Tuple

import numpy as np

from .pyMPH import (
    computeGroebnerBases,
    computeSpatiotemporalLandscapesSparse,
    computeSpatiotemporalLandscapesTreeSparse,
    doPresentation,
    doPresentationDm,
    doPresentationFIrep,
    evalSparseLandscapeBatch,
)

METRIC_DICT = {"euclidean": 0, "codensity": 1}
FILTER_DICT = {"codensity": -1}


class GradedMatrix:
    def __init__(
        self,
        matrix: List[List[Tuple[int, int]]],
        column_grades: List[List[int]],
        row_grades: List[List[int]],
    ):
        self.matrix = matrix
        self.column_grades = column_grades
        self.row_grades = row_grades

    def asnparray(self):
        _matrix = np.zeros(
            shape=(len(self.row_grades), len(self.column_grades)), dtype=np.int32
        )
        for index, entry in enumerate(self.matrix):
            _matrix[entry[1], index] = entry[0]
        return _matrix

    def __len__(self):
        return len(self.column_grades)

    def __str__(self):
        matrix = self.asnparray()
        s = [[" "] + [str(grade) for grade in self.column_grades]] + [
            [str(e) for e in [self.row_grades[i]] + matrix[i, :].tolist()]
            for i in range(matrix.shape[0])
        ]
        lens = [max(map(len, col)) for col in zip(*s)]
        fmt = "\t".join("{{:{}}}".format(x) for x in lens)
        table = [fmt.format(*row) for row in s]
        return "\n".join(table)


def parse_log_level(log_level: str) -> int:
    if log_level == "info":
        return 1
    if log_level == "debug":
        return 2
    return 0


class Grade(tuple):
    @classmethod
    def _comparison_error(cls, v, w):
        return f"Cannot compare grade of size {len(v)} with grade of size {len(w)}"

    def __getitem__(self, i):
        item = super().__getitem__(i)
        return Grade(item) if isinstance(i, slice) else item

    def __lt__(self, v) -> bool:
        if len(self) != len(v):
            raise ValueError(Grade._comparison_error(self, v))
        found_difference = False
        for x, y in zip(self, v):
            if x > y:
                return False
            if x < y:
                found_difference = True
        return found_difference

    def __le__(self, v) -> bool:
        if len(self) != len(v):
            raise ValueError(Grade._comparison_error(self, v))
        return all(self.__getitem__(i) <= v[i] for i in range(len(self)))

    def __gt__(self, v) -> bool:
        if len(self) != len(v):
            raise ValueError(Grade._comparison_error(self, v))
        found_difference = False
        for x, y in zip(self, v):
            if x < y:
                return False
            if x > y:
                found_difference = True
        return found_difference

    def __ge__(self, v) -> bool:
        if len(self) != len(v):
            raise ValueError(Grade._comparison_error(self, v))
        return all(self.__getitem__(i) >= v[i] for i in range(len(self)))

    @classmethod
    def colex_compare(cls, v, w):
        if len(v) != len(w):
            raise ValueError(Grade._comparison_error(v, w))
        for vi, wi in zip(reversed(v), reversed(w)):
            if vi < wi:
                return -1
            if vi > wi:
                return 1
        return 0

    @classmethod
    def join(cls, v, w):
        return Grade(map(max, zip(v, w)))


class SparseLandscape:
    def __init__(self, pairings: List[Tuple[Grade, List[Grade]]]):
        self.pairings = pairings

    def eval(self, grade, k):
        """Evaluate the landscape layer k at the given grade"""
        grade = Grade(grade)
        if k <= 0:
            return 0
        diffs = []
        for birth, syzygies in filter(
            lambda pairing: pairing[0] <= grade, self.pairings
        ):
            low_distance = grade[-1] - birth[-1]
            high_distance = math.inf
            for syzygy in sorted(
                syzygies, key=functools.cmp_to_key(Grade.colex_compare)
            ):
                if syzygy[:-1] <= grade[:-1]:
                    high_distance = syzygy[-1] - grade[-1]
                    break
            diffs.append(max(min(low_distance, high_distance), 0))
        return sorted(diffs, reverse=True)[k - 1] if k <= len(diffs) else 0

    def eval2(self, grades, k_max):
        """Batched eval. grades: (N, d) array; returns (N, k_max) ndarray.

        out[i, k-1] is layer k of the landscape at grades[i], matching eval(grades[i], k)
        for k in 1..k_max. Marshals pairings across the C++ boundary once per call, so the
        win over eval grows with N — use this for grid evaluations.
        """
        grades_arr = np.ascontiguousarray(grades, dtype=np.float64)
        if grades_arr.ndim != 2:
            raise ValueError(f"grades must be 2D (N, d); got shape {grades_arr.shape}")
        if k_max < 0:
            raise ValueError(f"k_max must be non-negative; got {k_max}")
        pairings_for_cpp = [
            ([float(x) for x in birth], [[float(x) for x in s] for s in syzygies])
            for birth, syzygies in self.pairings
        ]
        return np.asarray(
            evalSparseLandscapeBatch(pairings_for_cpp, grades_arr, k_max),
            dtype=np.float64,
        )

    def save(self, fname: str, precision=3):

        def grade_to_str(grade):
            return ", ".join(f"{x:.{precision}f}" for x in grade)

        with open(fname, "w", encoding="utf-8") as f:
            for v, syzygies in self.pairings:
                f.write("F " + grade_to_str(v) + "\n")
                for syzygy in syzygies:
                    f.write("S " + grade_to_str(syzygy) + "\n")

    @classmethod
    def load(cls, fname: str):

        pairings = []

        with open(fname, "r", encoding="utf-8") as f:
            syzygies = []
            generator = None

            for line in f.readlines():
                tag = line[0]
                grade = list(map(float, line[1:].rstrip().lstrip().split(", ")))

                # New generator
                if tag == "F":
                    if generator is not None:
                        pairings.append((generator, syzygies))
                    generator = grade
                    syzygies = []
                # New syzygy
                elif tag == "S":
                    if generator is None:
                        raise ValueError("Must provide a generator before a syzygy")
                    syzygies.append(grade)

            if generator is not None:
                pairings.append((generator, syzygies))

        return cls(pairings)


def translate_metrics_filters(metrics: List[str], filters: List[str]):
    for metric in metrics:
        assert metric in METRIC_DICT
    for _filter in filters:
        assert _filter in FILTER_DICT or _filter.isdigit()
    metric_trans = [METRIC_DICT[metric] for metric in metrics]
    filter_trans = [
        int(_filter) if _filter.isdigit() else FILTER_DICT[_filter]
        for _filter in filters
    ]
    return np.ascontiguousarray(metric_trans, dtype=np.int32), np.ascontiguousarray(
        filter_trans, dtype=np.int32
    )


def presentation(
    points: np.ndarray,
    metrics: List[str] = ["euclidean"],
    max_metric_values: List[float] = [100],
    filters: List[str] = ["1"],
    hom_dim: int = 1,
    log_level: str = "silent",
) -> GradedMatrix:
    _metrics, _filters = translate_metrics_filters(metrics, filters)
    ret = doPresentation(
        np.ascontiguousarray(points, dtype=np.float64),
        _metrics,
        np.ascontiguousarray(max_metric_values, dtype=np.float64),
        _filters,
        hom_dim,
    )
    return GradedMatrix(ret["matrix"], ret["column_grades"], ret["row_grades"])


def presentation_dm(
    distance_matrices: np.ndarray,
    max_metric_values: List[float] = None,
    filters: np.ndarray = np.asarray([[]]),
    hom_dim: int = 1,
    log_level: str = "silent",
) -> GradedMatrix:
    if not max_metric_values:
        max_metric_values = [
            np.max(distance_matrices[i, :, :])
            for i in range(distance_matrices.shape[0])
        ]
    ret = doPresentationDm(
        np.ascontiguousarray(distance_matrices, dtype=np.float64),
        np.ascontiguousarray(max_metric_values, dtype=np.float64),
        np.ascontiguousarray(filters, dtype=np.float64),
        hom_dim,
    )
    return GradedMatrix(ret["matrix"], ret["column_grades"], ret["row_grades"])


def presentation_FIrep(
    high_matrix: np.ndarray,
    column_grades_h: List[List[int]],
    low_matrix: np.ndarray,
    column_grades_l: List[List[int]],
    log_level: str = "silent",
) -> GradedMatrix:
    ret = doPresentationFIrep(
        np.ascontiguousarray(high_matrix.T, dtype=np.int32),
        np.ascontiguousarray(column_grades_h, dtype=np.int32),
        np.ascontiguousarray(low_matrix.T, dtype=np.int32),
        np.ascontiguousarray(column_grades_l, dtype=np.int32),
    )
    return GradedMatrix(ret["matrix"], ret["column_grades"], ret["row_grades"])


def groebner_bases(
    matrix: np.ndarray,
    column_grades: List[List[int]],
    row_grades: List[List[int]] = None,
    log_level: str = "silent",
) -> Tuple[GradedMatrix, GradedMatrix]:
    if not row_grades:
        row_grades = [[0] * len(column_grades[0])] * matrix.shape[0]
    # Transpose input matrix to simplify matrix construction in cpp
    ret = computeGroebnerBases(
        np.ascontiguousarray(matrix.T, dtype=np.int32),
        np.ascontiguousarray(row_grades, dtype=np.int32),
        np.ascontiguousarray(column_grades, dtype=np.int32),
    )
    return GradedMatrix(
        ret[0]["matrix"], ret[0]["column_grades"], ret[0]["row_grades"]
    ), GradedMatrix(ret[1]["matrix"], ret[1]["column_grades"], ret[1]["row_grades"])


def _decode_compressed_landscape(ret) -> SparseLandscape:
    # Grades come back in the layout (inverted_start_time, end_time, radius).
    # Axes 0 and 1 are integer time indices stored as floats — no unit fix needed.
    # Axis 2 is the Rips radius, computed by SquaredEuclideanMetric in C++ for
    # speed (the binding hard-codes the metric), so we sqrt it back to Euclidean.
    # Degenerate inputs (no simplices, or only vertices) produce a list shorter
    # than 3, which is fine — there's no radius axis to fix.
    index_value_lists = ret["index_value_lists"]
    if len(index_value_lists) > 2:
        index_value_lists[2] = list(map(math.sqrt, index_value_lists[2]))

    def transform_grade(grade: Grade) -> Grade:
        return Grade(
            index_value_lists[parameter][v] for parameter, v in enumerate(grade)
        )

    pairings = [
        (transform_grade(v), list(map(transform_grade, syzygies)))
        for v, syzygies in ret["pairings"]
    ]
    return SparseLandscape(pairings)


def compute_spatiotemporal_landscapes_sparse(
    trajectories: np.ndarray, max_metric_value: float, hom_dim: int
) -> SparseLandscape:
    ret = computeSpatiotemporalLandscapesSparse(
        np.ascontiguousarray(trajectories, dtype=np.float64),
        max_metric_value * max_metric_value,
        hom_dim,
    )
    return _decode_compressed_landscape(ret)


def compute_spatiotemporal_landscapes_tree_sparse(
    positions_per_t: List[np.ndarray],
    parents_per_t: List[np.ndarray],
    max_metric_value: float,
    hom_dim: int,
) -> SparseLandscape:
    positions_clean = [
        np.ascontiguousarray(p, dtype=np.float64) for p in positions_per_t
    ]
    parents_clean = [np.ascontiguousarray(p, dtype=np.int32) for p in parents_per_t]
    ret = computeSpatiotemporalLandscapesTreeSparse(
        positions_clean, parents_clean, max_metric_value * max_metric_value, hom_dim
    )
    return _decode_compressed_landscape(ret)


__all__ = [
    "presentation",
    "presentation_dm",
    "presentation_FIrep",
    "groebner_bases",
    "GradedMatrix",
    "compute_spatiotemporal_landscapes_sparse",
    "compute_spatiotemporal_landscapes_tree_sparse",
    "SparseLandscape",
]
