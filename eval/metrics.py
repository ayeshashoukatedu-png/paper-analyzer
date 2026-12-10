"""Pure metric functions with confidence intervals (no heavy dependencies)."""
import math
import random


def precision_at_k(flags: list[bool], k: int) -> float:
    top = flags[:k]
    return sum(top) / len(top) if top else 0.0


def recall_at_k(flags: list[bool], n_relevant: int, k: int) -> float:
    return sum(flags[:k]) / n_relevant if n_relevant else 0.0


def hit_at_k(flags: list[bool], k: int) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: list[bool]) -> float:
    return next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0)


def average_precision(flags: list[bool], n_relevant: int, k: int) -> float:
    """Standard AP@k: sum of precision at each relevant rank / number of relevant docs."""
    if not n_relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, f in enumerate(flags[:k], 1):
        if f:
            hits += 1
            total += hits / i
    return total / min(n_relevant, k)


def ndcg_at_k(flags: list[bool], n_relevant: int, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, f in enumerate(flags[:k]) if f)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal else 0.0


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) percentile bootstrap over queries. Deterministic via seed."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(values) / n, lo, hi


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(proportion, low, high) Wilson score interval for a rate such as exact-match accuracy."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)
