import json
import math
from pathlib import Path

from eval.extraction_eval import abstract_f1, title_similarity
from eval.metrics import (
    average_precision, bootstrap_ci, hit_at_k, ndcg_at_k, precision_at_k,
    recall_at_k, reciprocal_rank, wilson_ci,
)
from eval.validate_labels import validate_queries

ROOT = Path(__file__).resolve().parent.parent


def test_metrics_known_values():
    flags = [False, True, False, True, False]
    assert precision_at_k(flags, 5) == 0.4
    assert recall_at_k(flags, 4, 5) == 0.5
    assert hit_at_k(flags, 1) == 0.0 and hit_at_k(flags, 2) == 1.0
    assert reciprocal_rank(flags) == 0.5
    assert math.isclose(average_precision(flags, 2, 5), (1 / 2 + 2 / 4) / 2)
    assert math.isclose(ndcg_at_k([True, False], 1, 2), 1.0)
    assert ndcg_at_k([False, False], 1, 2) == 0.0


def test_ap_penalises_missing_relevant_docs():
    assert average_precision([True, False, False], 3, 3) < 1.0
    assert average_precision([True, True, True], 3, 3) == 1.0


def test_bootstrap_ci_is_reproducible_and_brackets_mean():
    vals = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.5]
    a, b = bootstrap_ci(vals), bootstrap_ci(vals)
    assert a == b and a[1] <= a[0] <= a[2]


def test_wilson_ci_known_case():
    p, lo, hi = wilson_ci(8, 10)
    assert p == 0.8 and 0.49 < lo < 0.50 and 0.94 < hi < 0.95
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)


def test_validate_labels_catches_problems():
    files = {"a.pdf", "b.pdf"}
    good = [{"query": "x", "relevant_files": ["a.pdf"]}]
    assert validate_queries(good, files) == []
    bad = [{"query": "x", "relevant_files": ["missing.pdf"]},
           {"query": "X", "relevant_files": ["a.pdf", "a.pdf"]},
           {"query": "y"}]
    assert len(validate_queries(bad, files)) == 4


def test_committed_benchmark_labels_match_committed_pdfs():
    """The audit found 2 of 13 labels matched no paper; this keeps that from recurring."""
    queries = json.loads((ROOT / "eval" / "queries.json").read_text(encoding="utf-8"))
    pdfs = [p.name for p in (ROOT / "data" / "papers").glob("*.pdf")]
    assert validate_queries(queries, pdfs) == []


def test_extraction_eval_helpers():
    assert title_similarity("TRAIN SHORT, TEST LONG", "Train Short, Test Long") > 0.95
    assert title_similarity("Authors Foo Bar", "Train Short, Test Long") < 0.5
    assert abstract_f1("we study attention", "we study attention") == 1.0
    assert abstract_f1("", "we study") == 0.0
