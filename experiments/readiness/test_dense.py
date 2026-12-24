"""Synthetic CPU-only unit tests for experiments/readiness/dense.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

READINESS_DIR = Path(__file__).resolve().parent
if str(READINESS_DIR) not in sys.path:
    sys.path.insert(0, str(READINESS_DIR))

import dense  # noqa: E402


def test_search_cosine_normalization_and_batch_order() -> None:
    corpus = np.array(
        [
            [10.0, 0.0],
            [0.6, 0.8],
            [0.0, 5.0],
            [-3.0, 0.0],
        ],
        dtype=np.float64,
    )
    queries = np.array(
        [
            [2.0, 0.0],
            [0.0, 0.25],
        ],
        dtype=np.float32,
    )
    ids = ["d_x", "d_diag", "d_y", "d_negx"]

    rankings = dense.search(queries, corpus, ids, k=3)
    assert rankings == [
        ["d_x", "d_diag", "d_y"],
        ["d_y", "d_diag", "d_negx"],
    ]


def test_search_includes_zero_and_negative_scores() -> None:
    corpus = np.array(
        [
            [-1.0, 0.0],
            [-0.6, 0.8],
            [-0.8, 0.6],
        ],
        dtype=np.float32,
    )
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    ids = ["neg_1", "neg_06", "neg_08"]

    assert dense.search(queries, corpus, ids, k=3) == [["neg_06", "neg_08", "neg_1"]]
    assert dense.search(queries, corpus, ids, k=2) == [["neg_06", "neg_08"]]


def test_search_deterministic_tie_order_within_and_across_cutoff() -> None:
    # All corpus vectors have identical cosine similarity (0.0) except "top" (1.0).
    corpus = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 3.0],
            [0.0, -2.0],
        ],
        dtype=np.float32,
    )
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    ids = ["top", "z_id", "m_id", "a_id"]

    # Boundary tie at k=2 must pick "a_id" even though it appears last in corpus.
    assert dense.search(queries, corpus, ids, k=2) == [["top", "a_id"]]
    assert dense.search(queries, corpus, ids, k=3) == [["top", "a_id", "m_id"]]

    # All-negative exact ties (collinear antipodal vectors of different norms).
    neg_corpus = np.array([[-1.0, -1.0], [-4.0, -4.0], [-2.0, -2.0]], dtype=np.float32)
    neg_query = np.array([[1.0, 1.0]], dtype=np.float32)
    assert dense.search(neg_query, neg_corpus, ["c", "a", "b"], k=2) == [["a", "b"]]


def test_search_caps_k_and_handles_extreme_scales() -> None:
    corpus = np.array([[1e-25, 0.0], [0.0, 1e25]], dtype=np.float64)
    queries = np.array([[1e-25, 0.0]], dtype=np.float64)
    assert dense.search(queries, corpus, ["small", "large"], k=5) == [["small", "large"]]


@pytest.mark.parametrize(
    ("queries", "corpus", "ids", "k"),
    [
        (np.array([1.0, 0.0]), np.array([[1.0, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.array([1.0, 0.0]), ["a"], 1),
        (np.empty((0, 2)), np.array([[1.0, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.empty((0, 2)), [], 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), ["a"], 1),
        (np.array([[np.nan, 1.0]]), np.array([[1.0, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.array([[np.inf, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.array([[-np.inf, 0.0]]), ["a"], 1),
        (np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.array([[0.0, 0.0]]), ["a"], 1),
        (np.array([[True, False]]), np.array([[1.0, 0.0]]), ["a"], 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]), ["a", "a"], 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), ["a", "b"], 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), [""], 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), "a", 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), {"a"}, 1),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), ["a"], 0),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), ["a"], True),
    ],
)
def test_search_validation_rejects_bad_inputs(
    queries: object,
    corpus: object,
    ids: object,
    k: object,
) -> None:
    with pytest.raises(ValueError):
        dense.search(queries, corpus, ids, k=k)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("queries", "corpus", "ids"),
    [
        ([[True, 1]], [[1, 1]], ["doc"]),
        ([[1, 1]], [[True, 1]], ["doc"]),
        ([[1.0, False]], [[1.0, 1.0]], ["doc"]),
        ([[1.0, 1.0]], [[False, 1.0]], ["doc"]),
        ([[np.bool_(True), 1]], [[1, 1]], ["doc"]),
        ([[1, 1]], [[1, np.bool_(False)]], ["doc"]),
        ([[1.0, np.bool_(True)]], [[1.0, 1.0]], ["doc"]),
        ([[1.0, 1.0]], [[np.bool_(False), 1.0]], ["doc"]),
        (((True, 1),), [[1, 1]], ["doc"]),
        ([np.array([True, False]), np.array([1.0, 0.0])], [[1.0, 0.0]], ["doc"]),
        ([[1.0, 0.0]], [np.array([True, False]), np.array([1.0, 0.0])], ["a", "b"]),
        (np.array([[1.0, 0.0]]), np.array([[True, False]]), ["doc"]),
    ],
)
def test_search_rejects_mixed_bool_sequences(
    queries: object,
    corpus: object,
    ids: list[str],
) -> None:
    with pytest.raises(ValueError):
        dense.search(queries, corpus, ids, k=1)


def test_search_accepts_numeric_python_sequences() -> None:
    assert dense.search([[1, 0]], [[1, 0], [0, 1.0]], ["a", "b"], k=1) == [["a"]]


def test_evaluate_metrics_exact_values() -> None:
    rankings = [
        ["a", "b", "c"],       # hit@1=1, hit@3=1, mrr=1.0, recall=2/2=1.0
        ["x", "b", "y"],       # hit@1=0, hit@3=1, mrr=0.5, recall=1/2=0.5
        ["x", "y", "c", "d"],  # hit@1=0, hit@3=1, mrr=1/3, recall=1/2=0.5 ("d" at rank 4 ignored)
        [],                    # hit@1=0, hit@3=0, mrr=0.0, recall=0.0
    ]
    relevant = [
        {"a", "c"},
        {"b", "z"},
        {"c", "d"},
        {"a"},
    ]

    metrics = dense.evaluate(rankings, relevant)
    assert set(metrics.keys()) == {"hit@1", "hit@3", "MRR@3", "recall@3"}
    assert metrics["hit@1"] == pytest.approx(0.25)
    assert metrics["hit@3"] == pytest.approx(0.75)
    assert metrics["MRR@3"] == pytest.approx((1.0 + 0.5 + 1.0 / 3.0) / 4.0)
    assert metrics["recall@3"] == pytest.approx((1.0 + 0.5 + 0.5) / 4.0)


@pytest.mark.parametrize(
    ("rankings", "relevant"),
    [
        ([], []),
        ([["a"]], [{"a"}, {"b"}]),
        ([["a", "a"]], [{"a"}]),
        ([["a", "b", "c", "a"]], [{"a"}]),
        ([["a"]], [set()]),
        ([["a"]], [["a"]]),
        ([{"a"}], [{"a"}]),
        (["a"], [{"a"}]),
        ([[""]], [{"a"}]),
        ([["a"]], [{""}]),
    ],
)
def test_evaluate_validation_rejects_bad_inputs(
    rankings: object,
    relevant: object,
) -> None:
    with pytest.raises(ValueError):
        dense.evaluate(rankings, relevant)  # type: ignore[arg-type]


def test_fuse_rrf_overlap_ties_and_asymmetric_lengths() -> None:
    left = [
        ["a", "b", "c"],
        ["b", "a"],
        ["z"],
        [],
    ]
    right = [
        ["b", "d", "a"],  # b: 1/62+1/61 > a: 1/61+1/63 > d: 1/62 > c: 1/63
        ["a", "b"],       # exact tie -> "a" before "b"
        ["a"],            # exact tie (1/61 each) -> "a" before "z"
        ["only"],
    ]

    fused = dense.fuse(left, right, k=3)
    assert fused == [
        ["b", "a", "d"],
        ["a", "b"],
        ["a", "z"],
        ["only"],
    ]
    assert dense.fuse(left, right, k=1) == [["b"], ["a"], ["a"], ["only"]]
    assert dense.fuse([[]], [[]], k=3) == [[]]


@pytest.mark.parametrize(
    ("left", "right", "k"),
    [
        ([], [], 3),
        ([["a"]], [["a"], ["b"]], 3),
        ([["a", "a"]], [["b"]], 3),
        ([["a"]], [["b", "b"]], 3),
        ([{"a"}], [["b"]], 3),
        ([["a"]], ["b"], 3),
        ([["a"]], [[""]], 3),
        ([["a"]], [["b"]], 0),
        ([["a"]], [["b"]], False),
    ],
)
def test_fuse_validation_rejects_bad_inputs(
    left: object,
    right: object,
    k: object,
) -> None:
    with pytest.raises(ValueError):
        dense.fuse(left, right, k=k)  # type: ignore[arg-type]


def test_synthetic_search_fuse_evaluate_pipeline() -> None:
    ids = ["d1", "d2", "d3", "d4"]
    corpus_a = np.array([[1, 0], [0.8, 0.6], [0, 1], [-1, 0]], dtype=np.float32)
    corpus_b = np.array([[0, 1], [1, 0], [0.9, 0.4], [-1, 0]], dtype=np.float32)
    queries = np.array([[1, 0], [0, 1]], dtype=np.float32)

    left = dense.search(queries, corpus_a, ids, k=3)
    right = dense.search(queries, corpus_b, ids, k=3)
    fused = dense.fuse(left, right, k=3)
    metrics = dense.evaluate(fused, [{"d2"}, {"d1", "d3"}])

    # q0: left=[d1, d2, d3], right=[d2, d3, d1] -> d2(1/62+1/61) > d1(1/61+1/63) > d3(1/63+1/62)
    # q1: left=[d3, d2, d1], right=[d1, d3, d2] -> d3(1/61+1/62) > d1(1/63+1/61) > d2(1/62+1/63)
    assert fused == [["d2", "d1", "d3"], ["d3", "d1", "d2"]]
    assert metrics == {
        "hit@1": 1.0,
        "hit@3": 1.0,
        "MRR@3": 1.0,
        "recall@3": 1.0,
    }
