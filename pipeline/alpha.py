"""
Step 4 (project spec §4) -- alpha computation with bootstrap confidence intervals.

Both alpha functions use nltk's AnnotationTask, verified correct for this exact use case (4 raters,
missing data) in tests/test_masi_alpha.py (MASI distance) and tests/test_nominal_alpha.py (nominal/
binary distance, cross-checked against the `krippendorff` package). The project spec names either
library as acceptable for the nominal case; nltk is used for both here to share one data shape
((coder, item, label) tuples) and one verified missing-data convention across the whole pipeline,
rather than maintaining two different adapters for what's already been shown to be the same statistic.
"""
import random
from typing import Callable, Optional

import numpy as np
from nltk.metrics.agreement import AnnotationTask
from nltk.metrics.distance import binary_distance, masi_distance

AlphaFn = Callable[[list], float]


def masi_alpha(data: list) -> float:
    return AnnotationTask(data=data, distance=masi_distance).alpha()


def nominal_alpha(data: list) -> float:
    return AnnotationTask(data=data, distance=binary_distance).alpha()


def bootstrap_ci(
    data: list,
    alpha_fn: AlphaFn,
    n_resamples: int = 1000,
    seed: int = 0,
    percentiles: tuple = (2.5, 97.5),
) -> tuple:
    """Resample units (items) with replacement, recompute alpha each time, return the given percentiles.

    Resampled items are given fresh synthetic ids per draw (item__0, item__1, ...) so that drawing the
    same original item twice doesn't collide into a single unit in AnnotationTask's item grouping --
    each draw must count as its own independent unit, per standard unit-level bootstrap.
    """
    by_item: dict = {}
    for coder, item, label in data:
        by_item.setdefault(item, []).append((coder, label))
    items = sorted(by_item.keys())

    if len(items) < 2:
        return (float("nan"), float("nan"))

    rng = random.Random(seed)
    results = []
    for _ in range(n_resamples):
        sampled_items = rng.choices(items, k=len(items))
        resampled_data = []
        for draw_idx, item in enumerate(sampled_items):
            synthetic_id = f"{item}__{draw_idx}"
            for coder, label in by_item[item]:
                resampled_data.append((coder, synthetic_id, label))
        try:
            results.append(alpha_fn(resampled_data))
        except (ValueError, ZeroDivisionError):
            continue  # degenerate resample (e.g. only one label value present) -- skip, don't crash

    if not results:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(results, percentiles)
    return (float(lo), float(hi))


def alpha_with_ci(
    data: list,
    alpha_fn: AlphaFn,
    n_resamples: int = 1000,
    seed: int = 0,
    all_coders: Optional[set] = None,
) -> dict:
    """Compute alpha plus its bootstrap CI and coverage in one call, for report-building convenience."""
    from pipeline.rater_matrix import coverage_stats

    try:
        point_estimate: Optional[float] = alpha_fn(data)
    except (ValueError, ZeroDivisionError) as exc:
        point_estimate = None
        error = str(exc)
    else:
        error = None

    ci_lo, ci_hi = bootstrap_ci(data, alpha_fn, n_resamples=n_resamples, seed=seed) if point_estimate is not None else (float("nan"), float("nan"))

    # nltk returns alpha=1 trivially whenever only one distinct label value appears anywhere in the
    # data (see AnnotationTask.alpha's own len(self.K) == 1 special case) -- this happens for genuinely
    # rare categories that are (almost) never/always tagged, not just for very small samples. A
    # "perfect" alpha of this kind reflects an absence of real variation to disagree about, not
    # confirmed reliability, and the spec (§4 Step 0) explicitly anticipates this for long-tail
    # categories -- flag it so a report doesn't present it as equivalent to a robust 1.0.
    distinct_labels = {label for _coder, _item, label in data}
    trivial = len(distinct_labels) <= 1

    return {
        "alpha": point_estimate,
        "error": error,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "trivial": trivial,
        **coverage_stats(data, all_coders=all_coders),
    }
