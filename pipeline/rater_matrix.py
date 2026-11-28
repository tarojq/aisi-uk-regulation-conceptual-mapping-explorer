"""
Step 3 (project spec §4) -- assemble the rater matrix from raw pilot/full-run results.

Reads the flat (recommendation_id, model_key, tags-or-None) records written by pilot_run.py and
reshapes them into the per-dimension structures alpha computation needs:
- MASI-ready data for each of the 7 multi-label dimensions: list of (coder, item, frozenset) tuples.
- Binary present/absent decomposition for one canonical label within a multi-label dimension.
- Binary yes/no data for the 2 simple binary fields.

Missing ratings (tags=None, i.e. every retry failed) are OMITTED from all of these -- never encoded as
an empty set or a placeholder value. See tests/test_masi_alpha.py for why an empty-set placeholder
would corrupt or crash the alpha computation.
"""
import json
from pathlib import Path
from typing import Optional

from pipeline.schema import BINARY_FIELDS, MULTI_LABEL_FIELDS

Rating = dict  # {"recommendation_id": str, "model_key": str, "tags": Optional[dict]}


def load_results(path: Path) -> list:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def masi_data(results: list, dimension: str) -> list:
    if dimension not in MULTI_LABEL_FIELDS:
        raise ValueError(f"{dimension!r} is not a multi-label dimension")
    data = []
    for r in results:
        if r["tags"] is None:
            continue
        labels = r["tags"][dimension]
        data.append((r["model_key"], r["recommendation_id"], frozenset(labels)))
    return data


def binary_subvariable_data(results: list, dimension: str, category: str) -> list:
    if dimension not in MULTI_LABEL_FIELDS:
        raise ValueError(f"{dimension!r} is not a multi-label dimension")
    if category not in MULTI_LABEL_FIELDS[dimension]:
        raise ValueError(f"{category!r} is not a canonical label of {dimension!r}")
    data = []
    for r in results:
        if r["tags"] is None:
            continue
        present = category in r["tags"][dimension]
        data.append((r["model_key"], r["recommendation_id"], "present" if present else "absent"))
    return data


def binary_field_data(results: list, field: str) -> list:
    if field not in BINARY_FIELDS:
        raise ValueError(f"{field!r} is not one of {BINARY_FIELDS}")
    data = []
    for r in results:
        if r["tags"] is None:
            continue
        data.append((r["model_key"], r["recommendation_id"], r["tags"][field]))
    return data


def rater_liberality(results: list, dimension: str) -> dict:
    """Average number of tags assigned per row, per model, for one multi-label dimension (project spec
    §4 Step 0: the main diagnostic for whether one rater is systematically more/less expansive than the
    others, which is the most likely cause of low alpha in a multi-label setting)."""
    if dimension not in MULTI_LABEL_FIELDS:
        raise ValueError(f"{dimension!r} is not a multi-label dimension")
    counts: dict = {}
    for r in results:
        if r["tags"] is None:
            continue
        counts.setdefault(r["model_key"], []).append(len(r["tags"][dimension]))
    return {model: sum(c) / len(c) for model, c in counts.items()}


def coverage_stats(data: list, all_coders: Optional[set] = None) -> dict:
    """Count items by how many raters covered them (full = every one of `all_coders` rated it).

    `all_coders` should normally be the pipeline's full known rater set (e.g. config.RATERS.keys()), not
    inferred from `data` itself -- if a rater failed on every single item for a dimension, it would never
    appear in `data` at all, and inferring "all coders" from the data would silently hide that as if
    every item had full coverage. Falls back to inferring from `data` only when `all_coders` is omitted.
    """
    by_item: dict = {}
    observed_coders = set()
    for coder, item, _label in data:
        by_item.setdefault(item, set()).add(coder)
        observed_coders.add(coder)
    expected_coders = all_coders if all_coders is not None else observed_coders
    n_coders = len(expected_coders)
    full = sum(1 for coders_for_item in by_item.values() if expected_coders <= coders_for_item)
    partial = sum(1 for coders_for_item in by_item.values() if not (expected_coders <= coders_for_item))
    return {
        "n_items": len(by_item),
        "n_coders": n_coders,
        "full_coverage": full,
        "partial_coverage": partial,
    }
