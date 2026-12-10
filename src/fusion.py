"""Score fusion for hybrid retrieval (issue C19).

'weighted' reproduces the original behaviour exactly (raw weighted sum).
'minmax' and 'rrf' are opt-in; choose between them with eval/evaluate.py.
"""
import numpy as np


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def fuse(sparse: np.ndarray, dense: np.ndarray, mode: str = "weighted",
         w_sparse: float = 0.3, w_dense: float = 0.7, rrf_k: int = 60) -> np.ndarray:
    sparse = np.asarray(sparse, dtype=float)
    dense = np.asarray(dense, dtype=float)
    if mode == "weighted":
        return w_sparse * sparse + w_dense * dense
    if mode == "minmax":
        return w_sparse * _minmax(sparse) + w_dense * _minmax(dense)
    if mode == "rrf":
        from scipy.stats import rankdata
        # method="min": tied scores (e.g. many zero sparse scores) share a rank
        r_sparse = rankdata(-sparse, method="min")
        r_dense = rankdata(-dense, method="min")
        return w_sparse / (rrf_k + r_sparse) + w_dense / (rrf_k + r_dense)
    raise ValueError(f"unknown fusion mode {mode!r}")
