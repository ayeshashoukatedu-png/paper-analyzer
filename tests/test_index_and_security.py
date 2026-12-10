import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.fusion import fuse
from src.index_check import (
    ARTIFACT_FILES, IndexProblem, build_manifest, check_counts, index_stamp,
    read_manifest, verify_files, write_manifest,
)
from src.safe_pickle import UnsafePickleError, load_pickle

ROOT = Path(__file__).resolve().parent.parent


def make_index(d: Path, n=3):
    for name in ARTIFACT_FILES:
        (d / name).write_bytes(f"{name}-{n}".encode())
    write_manifest(d, build_manifest({n_: d / n_ for n_ in ARTIFACT_FILES}, n, "m"))


# ---------------------------------------------------------------- index integrity (C11)
def test_complete_index_passes(tmp_path):
    make_index(tmp_path)
    assert verify_files(tmp_path) == []


def test_missing_file_reported(tmp_path):
    make_index(tmp_path)
    (tmp_path / "bm25.pkl").unlink()
    assert any("missing artifact: bm25.pkl" in p for p in verify_files(tmp_path))


def test_corrupted_file_detected_by_checksum(tmp_path):
    make_index(tmp_path)
    (tmp_path / "embeddings.npy").write_bytes(b"truncated")
    assert any("checksum mismatch: embeddings.npy" in p for p in verify_files(tmp_path))


def test_outdated_partial_rebuild_detected(tmp_path):
    make_index(tmp_path, n=3)
    (tmp_path / "papers.pkl").write_bytes(b"new papers from an interrupted rebuild")
    assert verify_files(tmp_path)


def test_legacy_index_without_manifest_is_accepted(tmp_path):
    for name in ARTIFACT_FILES:
        (tmp_path / name).write_bytes(b"x")
    assert verify_files(tmp_path) == []


def test_unreadable_manifest(tmp_path):
    make_index(tmp_path)
    (tmp_path / "manifest.json").write_text("{nope")
    assert verify_files(tmp_path)
    with pytest.raises(IndexProblem):
        read_manifest(tmp_path)


def test_count_mismatch_and_model_mismatch():
    assert check_counts(170, 170, 170, 170) == []
    assert check_counts(170, 150, 170, 170)
    assert check_counts(170, 170, 170, 170, manifest={"n_papers": 170, "embed_model": "a"}, embed_model="b")


def test_stamp_changes_when_file_changes(tmp_path):
    make_index(tmp_path)
    s1 = index_stamp(tmp_path)
    (tmp_path / "papers.pkl").write_bytes(b"different size content")
    assert index_stamp(tmp_path) != s1


# ---------------------------------------------------------------- safe pickle (security)
class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned > /dev/null",))


def test_malicious_pickle_is_blocked(tmp_path):
    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(UnsafePickleError):
        load_pickle(p)


def test_builtins_eval_blocked(tmp_path):
    class E:
        def __reduce__(self):
            return (eval, ("1+1",))
    p = tmp_path / "e.pkl"
    p.write_bytes(pickle.dumps(E()))
    with pytest.raises(UnsafePickleError):
        load_pickle(p)


def test_plain_data_roundtrips(tmp_path):
    p = tmp_path / "ok.pkl"
    p.write_bytes(pickle.dumps({"a": [1, 2, {3}], "b": (1.5, "x")}))
    assert load_pickle(p) == {"a": [1, 2, {3}], "b": (1.5, "x")}


def test_paper_dataclass_roundtrips(tmp_path):
    from src.extractor import Paper
    paper = Paper("id", "f.pdf", "T", "A", "M", "C", "F")
    p = tmp_path / "p.pkl"
    p.write_bytes(pickle.dumps([paper]))
    assert load_pickle(p)[0].title == "T"


def test_legacy_paper_pickle_without_new_field_loads():
    f = ROOT / "artifacts" / "papers.pkl"
    if not f.exists():
        pytest.skip("committed artifact not present")
    papers = load_pickle(f)
    assert len(papers) > 0 and papers[0].abstract_is_fallback is False   # class default


def test_committed_tfidf_artifact_loads_with_restricted_loader():
    f = ROOT / "artifacts" / "tfidf.pkl"
    if not f.exists():
        pytest.skip("committed artifact not present")
    data = load_pickle(f)
    assert set(data) == {"vectorizer", "matrix"} and data["matrix"].shape[0] > 0


def test_committed_bm25_artifact_loads_with_restricted_loader():
    pytest.importorskip("rank_bm25")
    f = ROOT / "artifacts" / "bm25.pkl"
    if not f.exists():
        pytest.skip("committed artifact not present")
    assert load_pickle(f).corpus_size > 0


def test_committed_embeddings_load_without_pickle():
    f = ROOT / "artifacts" / "embeddings.npy"
    if not f.exists():
        pytest.skip("committed artifact not present")
    assert np.load(f, allow_pickle=False).ndim == 2


# ---------------------------------------------------------------- fusion (C19)
def test_weighted_fusion_matches_original_formula():
    s, d = np.array([0.1, 0.9, 0.0]), np.array([0.5, 0.4, 0.6])
    assert np.allclose(fuse(s, d, "weighted", 0.3, 0.7), 0.3 * s + 0.7 * d)


def test_minmax_fusion_is_scale_invariant():
    s, d = np.array([0.1, 0.9, 0.0]), np.array([0.5, 0.4, 0.6])
    assert np.allclose(fuse(s, d, "minmax"), fuse(s * 10, d + 5, "minmax"))


def test_rrf_ties_share_rank():
    s = np.zeros(4)                     # all-tied sparse scores must not bias by index
    d = np.array([0.1, 0.2, 0.3, 0.4])
    out = fuse(s, d, "rrf")
    assert np.argmax(out) == 3 and np.argmin(out) == 0


def test_constant_scores_do_not_crash():
    assert np.all(np.isfinite(fuse(np.ones(3), np.ones(3), "minmax")))


def test_unknown_fusion_mode():
    with pytest.raises(ValueError):
        fuse(np.ones(2), np.ones(2), "magic")
