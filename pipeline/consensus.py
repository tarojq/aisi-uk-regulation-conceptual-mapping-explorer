"""
Step 5 (project spec §4) -- majority-vote consensus labels, gated by alpha-derived confidence tiers.

Design confirmed with the user: every category that gets a majority "present" vote is included in the
row's consensus label set -- this produces a fully tagged dataset, never silently dropping a tag because
its category's alpha happens to be low. Alpha instead attaches a confidence tier (firm/tentative/
low_confidence) to each included tag. Exact ties (2-2, or 1-1 among only 2 responding raters) and
insufficient-data cases (only 1 rater responded) are excluded from the tag set -- there's no majority
direction to trust -- but recorded separately as flagged, for the spec's optional manual-review step,
distinct from a confidently-absent (majority said "no") exclusion.

Majority rule, matching the project spec exactly: >=3 of 4 responding raters, or a unanimous 2 of 2 when
the other 2 are missing/failed. Generalizes to any number of responding raters as "strict majority of
those who responded"; an exact tie (only possible with 2 or 4 responders) is "tied", not a majority.
"""
from collections import defaultdict
from typing import Optional

FIRM_THRESHOLD = 0.80
TENTATIVE_THRESHOLD = 0.67


def confidence_tier(alpha: Optional[float]) -> str:
    if alpha is None:
        return "unknown"
    if alpha >= FIRM_THRESHOLD:
        return "firm"
    if alpha >= TENTATIVE_THRESHOLD:
        return "tentative"
    return "low_confidence"


def category_vote(votes: list) -> dict:
    """`votes` is a list of bool (True=present) from raters who actually responded -- missing raters
    must already be omitted by the caller, never passed as False."""
    n = len(votes)
    n_present = sum(votes)
    n_absent = n - n_present
    if n == 0:
        status = "no_data"
    elif n == 1:
        status = "insufficient_data"
    elif n_present > n_absent:
        status = "present"
    elif n_absent > n_present:
        status = "absent"
    else:
        status = "tied"
    return {"status": status, "n_present": n_present, "n_total": n}


def multi_label_consensus(results: list, dimension: str, canonical_labels, subvariable_alphas: dict) -> dict:
    """Returns {recommendation_id: {"consensus_labels": [...], "tag_confidence": {label: tier},
    "flagged": [{"category":..., "status":..., "n_present":..., "n_total":...}, ...]}}."""
    votes_by_item_category = defaultdict(list)
    items = set()
    for r in results:
        if r["tags"] is None:
            continue
        items.add(r["recommendation_id"])
        tagged = set(r["tags"][dimension])
        for category in canonical_labels:
            votes_by_item_category[(r["recommendation_id"], category)].append(category in tagged)

    out = {}
    for item in sorted(items):
        consensus_labels = []
        tag_confidence = {}
        flagged = []
        for category in sorted(canonical_labels):
            votes = votes_by_item_category.get((item, category), [])
            vote = category_vote(votes)
            alpha_row = subvariable_alphas.get(category, {})
            tier = confidence_tier(alpha_row.get("alpha"))
            if vote["status"] == "present":
                consensus_labels.append(category)
                tag_confidence[category] = tier
            elif vote["status"] in ("tied", "insufficient_data", "no_data"):
                flagged.append({"category": category, **vote})
        out[item] = {
            "consensus_labels": consensus_labels,
            "tag_confidence": tag_confidence,
            "flagged": flagged,
        }
    return out


def binary_field_consensus(results: list, field: str, field_alpha_row: dict) -> dict:
    """Returns {recommendation_id: {"value": "yes"|"no"|None, "confidence": tier|"unknown",
    "flag": status|None}}."""
    votes_by_item = defaultdict(list)
    for r in results:
        if r["tags"] is None:
            continue
        votes_by_item[r["recommendation_id"]].append(r["tags"][field] == "yes")

    tier = confidence_tier(field_alpha_row.get("alpha"))
    out = {}
    for item, votes in votes_by_item.items():
        vote = category_vote(votes)
        if vote["status"] == "present":
            out[item] = {"value": "yes", "confidence": tier, "flag": None}
        elif vote["status"] == "absent":
            out[item] = {"value": "no", "confidence": tier, "flag": None}
        else:
            out[item] = {"value": None, "confidence": "unknown", "flag": vote["status"]}
    return out
