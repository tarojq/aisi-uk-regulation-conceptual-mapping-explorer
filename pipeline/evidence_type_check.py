"""
Check a panel results file against the pre-registered evidence_type freeze criteria
(aisi_evidence_type_codebook_draft.md, "Freeze criteria", 2026-09-30):

1. Krippendorff's alpha (MASI) >= 0.667 (the project's "tentative" bar).
2. No-consensus rate < 15% of rows: rows where no label wins a strict majority of the raters who responded.
3. No single label on more than 40% of rows (by consensus) -- guards against a new catch-all bucket.
   Reported for obligations too, but the criterion is defined on recs.

Works on any .jsonl of {"recommendation_id", "model_key", "tags"} records whose tags carry `evidence_type`
(pilot_run.py and obligation_run.py both write that shape).

Usage: python -m pipeline.evidence_type_check data/pilot_results_v17.jsonl [--label recs]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.alpha import alpha_with_ci, masi_alpha
ALPHA_MIN = 0.667  # as pre-registered (pipeline/consensus.py rounds the tentative bar to 0.67)
NO_CONSENSUS_MAX = 0.15
LABEL_SHARE_MAX = 0.40


def evaluate(results: list, n_resamples: int = 1000, seed: int = 0) -> dict:
    data, votes = [], defaultdict(list)
    for r in results:
        if r["tags"] is None:
            continue
        labels = frozenset(r["tags"]["evidence_type"])
        data.append((r["model_key"], r["recommendation_id"], labels))
        votes[r["recommendation_id"]].append(labels)

    alpha = alpha_with_ci(data, masi_alpha, n_resamples=n_resamples, seed=seed)
    consensus, no_consensus = {}, []
    for item, sets in votes.items():
        counts = Counter(l for s in sets for l in s)
        winners = sorted(l for l, n in counts.items() if n > len(sets) / 2)
        consensus[item] = winners
        if not winners:
            no_consensus.append(item)
    n = len(votes)
    shares = Counter(l for w in consensus.values() for l in w)
    return {
        "n_items": n,
        "raters_per_item": Counter(len(s) for s in votes.values()),
        "alpha": alpha,
        "no_consensus_rate": len(no_consensus) / n if n else float("nan"),
        "no_consensus_items": sorted(no_consensus),
        "label_shares": {l: c / n for l, c in shares.most_common()},
        "rater_label_counts": {
            k: Counter(l for r in results if r["model_key"] == k and r["tags"] for l in r["tags"]["evidence_type"])
            for k in sorted({r["model_key"] for r in results})
        },
        "consensus": consensus,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    with args.results.open(encoding="utf-8") as f:
        results = [json.loads(line) for line in f]
    ev = evaluate(results)
    a = ev["alpha"]
    top_label, top_share = next(iter(ev["label_shares"].items()), (None, 0.0))
    print(f"== evidence_type check: {args.label or args.results.name} ({ev['n_items']} items) ==")
    print(f"raters per item: {dict(ev['raters_per_item'])}")
    alpha_val = a.get("alpha")
    ci = (round(a["ci_lo"], 3), round(a["ci_hi"], 3))
    print(f"1. alpha (MASI) = {alpha_val if alpha_val is None else round(alpha_val, 3)}  CI={ci}  "
          f"-> {'PASS' if alpha_val is not None and alpha_val >= ALPHA_MIN else 'FAIL'} (>= {ALPHA_MIN})")
    print(f"2. no-consensus rate = {ev['no_consensus_rate']:.1%}  "
          f"-> {'PASS' if ev['no_consensus_rate'] < NO_CONSENSUS_MAX else 'FAIL'} (< {NO_CONSENSUS_MAX:.0%})"
          f"  items: {ev['no_consensus_items']}")
    print(f"3. top label share = {top_label} {top_share:.1%}  "
          f"-> {'PASS' if top_share <= LABEL_SHARE_MAX else 'FAIL'} (<= {LABEL_SHARE_MAX:.0%})")
    print("label shares (consensus):", {l: f"{s:.0%}" for l, s in ev["label_shares"].items()})
    for k, c in ev["rater_label_counts"].items():
        print(f"  {k:10s} {dict(c.most_common())}")


if __name__ == "__main__":
    main()
