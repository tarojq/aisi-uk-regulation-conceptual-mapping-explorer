"""
RQ2 crosswalk (2026-10-20; two-hop since decision 17): rec -> evidence artefact <- obligation.

Replaces same-label matching as the main RQ2 instrument. Obligations name the artefact they ask for (a DPIA, a
clinical evaluation report, a lawful-basis record); recs name the evaluation method they use or the artefact they
evaluate. There is one kind of rec -> artefact edge: a rec label pertains to the validity of an artefact when the
label is the artefact's own label, or evaluates that artefact (rec-side safety_case is read as safety_case_eval, and
so on: see REC_EVAL). Decision 31 (2026-11-07) retired the second route, label -> artefact connections accepted in
data/rec_artefact_connections.csv: the evidence_type label already names the artefact, and the connections fanned
every label out to most artefacts (29 obligations reached by 80%+ of recs). See crosswalk_edges.

Connections were decided by the author in the Evidence Contribution Map under a recall-oriented rule: accept when the
method's output is directly included in, cited by, or used to produce the artefact, or the method's evidence
pertains to or informs it.

Rec labels are the v19 evidence_type consensus (17 labels; eval_infrastructure and other_evidence retired), with the
author's adjudicated label where the raters split (data/evidence_type_adjudication.csv). Current labels are the v17 codes; ARTEFACT_NAME and METHOD_NAME give the names both datasets will be
recoded to. Usage: imported by pipeline.dashboard; `python -m pipeline.evidence_flow` prints a summary.
"""
import csv
import json
from pathlib import Path

from pipeline.consensus import multi_label_consensus
from pipeline.crosswalk import DATA, ROOT, split
from pipeline.evidence_type_check import evaluate
from pipeline.schema import MULTI_LABEL_FIELDS

EDGES_PATH = DATA / "rec_artefact_connections.csv"
ADJUDICATION_PATH = DATA / "evidence_type_adjudication.csv"
# Decision 32 (2026-11-07): the rec-side label is evidence_artefact, the artefacts each rec pertains to the validity of
# (decision 18), drafted per rec by the assistant and accepted by the author on review. Replaces the v19 evidence_type
# consensus in the crosswalk; the panel's v20 pilot (data/artefact_results_v20.jsonl) is the independent check.
ARTEFACT_LABELS_PATH = DATA / "evidence_artefact.csv"
# Low-fit flags (2026-11-05): a link whose held-out matches fit under 5% of the time is kept in the mapping but not
# used for derived rec -> obligation mappings by default. Rec side: connections with status low_fit in EDGES_PATH.
# Obligation side: artefact -> obligation links with low_fit = yes here (written by `pipeline.fit_check lowfit`).
LINK_FIT_PATH = DATA / "obligation_link_fit.csv"

# Rec side only: an artefact label on a rec means the rec evaluates that artefact.
# incident_response and policy_procedure added 2026-10-22: like the four above, they name a subject of evaluation
# (the incident plan, the governance policy), but without an *_eval row they could only match their own label.
REC_EVAL = {
    "safety_case": "safety_case_eval",
    "safety_framework_thresholds": "safety_framework_threshold_eval",
    "risk_impact_assessment": "risk_assessment_eval",
    "documentation_disclosure": "disclosure_practice_eval",
    "incident_response": "incident_response_eval",
    "policy_procedure": "policy_procedure_eval",
}
METHODS = (
    "safety_case_eval", "safety_framework_threshold_eval", "risk_assessment_eval", "disclosure_practice_eval",
    "capability_propensity_eval", "safeguard_adversarial_test", "oversight_validation", "interpretability_analysis",
    "performance_validation", "fairness_subgroup_test", "deployment_monitoring", "training_data_process",
    "safeguard_implementation", "incident_response_eval", "policy_procedure_eval",
)
METHOD_NAME = {"safeguard_implementation": "safeguard_implementation_eval"}
# Method-type labels on the obligation side are named as the artefact the method produces.
ARTEFACT_NAME = {
    "capability_propensity_eval": "capability_eval_report", "safeguard_adversarial_test": "red_team_report",
    "oversight_validation": "oversight_validation_report", "interpretability_analysis": "interpretability_report",
    "performance_validation": "performance_validation_report", "fairness_subgroup_test": "fairness_audit_report",
    "deployment_monitoring": "monitoring_records", "training_data_process": "training_data_record",
    "safeguard_implementation": "safeguard_record",
}


def method_name(label: str) -> str:
    return METHOD_NAME.get(label, label)


def artefact_name(label: str) -> str:
    return ARTEFACT_NAME.get(label, label)


def rec_side(labels) -> set:
    """A rec's labels as the three-way crosswalk reads them (artefact labels become *_eval methods)."""
    return {REC_EVAL.get(l, l) for l in labels}


def direct_labels(artefact: str) -> set:
    """Rec-side labels that pertain to an artefact by the labels alone: the label itself, or evaluating it."""
    return {artefact, REC_EVAL[artefact]} if artefact in REC_EVAL else {artefact}


def crosswalk_edges() -> frozenset:
    """The label -> artefact connections the crosswalk uses: none since decision 31 (2026-11-07). A rec's evidence_type
    label IS its artefact, so a rec pertains to an artefact only when its label names or evaluates it (direct_labels).
    The connections in EDGES_PATH are kept as the record of the retired layer; load_edges still reads them."""
    return frozenset()


def load_edges(path: Path = EDGES_PATH, statuses=("accept",)) -> set:
    """Label -> artefact connections as decided in EDGES_PATH (retired from the crosswalk by decision 31; see
    crosswalk_edges). The label-alone edges (direct_labels) hold without being listed."""
    with path.open(encoding="utf-8") as f:
        return {(r["method"], r["artefact"]) for r in csv.DictReader(f) if r["status"] in statuses}


def low_fit_links(path: Path = LINK_FIT_PATH) -> set:
    """(obligation ID, artefact) links flagged low-fit; empty if the file has not been written yet."""
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {(r["ID"], r["artefact"]) for r in csv.DictReader(f) if r["low_fit"] == "yes"}


def pertains(label: str, artefact: str, edges: set) -> bool:
    """The rec -> artefact edge: the label names or evaluates the artefact, or has an accepted connection to it."""
    return label in direct_labels(artefact) or (label, artefact) in edges


def routes(rec_labels: set, artefacts, edges: set) -> list:
    """Every (label, artefact) edge by which a rec with these rec-side labels reaches these artefacts."""
    return [(l, a) for a in artefacts for l in sorted(rec_labels) if pertains(l, a, edges)]


def three_way(rec_labels: dict, obligations: list, edges: set, exclude: set = frozenset()) -> dict:
    """rec_labels: {rec_id: rec-side label set}; obligations: rows with ID, labels, domain_trigger.
    Returns {obligation_id: {rec_id: [(label, artefact), ...]}}, the derived rec -> obligation mappings with the
    edges each one comes through (R maps to O iff some artefact A has R -> A and A -> O; decision 19).
    exclude: (obligation ID, artefact) links not used for deriving (the low-fit flags); they stay in the mapping."""
    out = {}
    for o in obligations:
        arts = {a for a in o["labels"] if (o["ID"], a) not in exclude}
        out[o["ID"]] = {rec: rt for rec, labels in rec_labels.items()
                        if (rt := routes(labels, arts, edges))}
    return out


PROPERTIES_PATH = DATA / "relationship-properties-obligation.csv"


def load_properties(path: Path = PROPERTIES_PATH) -> dict:
    """{(obligation ID, artefact): IR 8477 property} for every artefact -> obligation link."""
    with path.open(encoding="utf-8") as f:
        return {(r["ID"], r["artefact"]): r["property"] for r in csv.DictReader(f)}


def obligation_status(oid: str, artefacts, covered: set, properties: dict) -> str:
    """Whether an obligation is reached (decision 39): by the IR 8477 property of each of its links, not by any rec at
    all. covered: the obligation's artefacts that some rec reaching it pertains to.
      integral_to links: every integral artefact must be covered (each is necessary);
      no integral_to link: at least one example_of artefact must be covered (each is one way to comply);
      precedes is a precondition and never reaches an obligation on its own.
    Returns "reached", "unmet: integral" (an integral artefact no rec covers), "unmet: example" (no example_of artefact
    covered) or "unmet: precedes only"."""
    by = {p: {a for a in artefacts if properties.get((oid, a)) == p} for p in ("integral_to", "example_of")}
    if by["integral_to"]:
        return "reached" if by["integral_to"] <= covered else "unmet: integral"
    if by["example_of"]:
        return "reached" if by["example_of"] & covered else "unmet: example"
    return "unmet: precedes only"


def statuses(tw: dict, obligations: list, properties: dict | None = None, keep=None) -> dict:
    """{obligation ID: obligation_status} for a three_way mapping. keep(rec, oid): optional filter on the rec ->
    obligation pairs counted (the dashboard's fit floor)."""
    properties = load_properties() if properties is None else properties
    out = {}
    for o in obligations:
        covered = {a for rec, rt in tw[o["ID"]].items() if keep is None or keep(rec, o["ID"]) for _l, a in rt}
        out[o["ID"]] = obligation_status(o["ID"], o["labels"], covered, properties)
    return out


def missing_integral(oid: str, artefacts, tw_entry: dict, properties: dict) -> list:
    """The integral_to artefacts of an obligation that no rec reaching it covers."""
    covered = {a for rt in tw_entry.values() for _l, a in rt}
    return sorted(a for a in artefacts if properties.get((oid, a)) == "integral_to" and a not in covered)


def load_adjudication(path: Path = ADJUDICATION_PATH) -> dict:
    """{rec_id: labels} the author chose for recs where no evidence_type label had a rater majority (2026-10-22)."""
    with path.open(encoding="utf-8") as f:
        return {r["recommendation_id"]: split(r["evidence_type"]) for r in csv.DictReader(f)}


def load_corpus(results_path: Path = DATA / "full_results_v19.jsonl", adjudication: Path | None = ADJUDICATION_PATH,
                artefact_labels: Path | None = ARTEFACT_LABELS_PATH) -> dict:
    """Everything the tool needs: recs (rec-side labels, text, source, other consensus fields) and obligations.
    Where no evidence_type label has a rater majority, the author's adjudicated label is used if there is one, and
    the rec is marked adjudicated; pass adjudication=None for the raters' consensus alone. artefact_labels (decision 32,
    the default): rec labels are the evidence_artefact labels instead; pass None for the v19 evidence_type labels."""
    with results_path.open(encoding="utf-8") as f:
        results = [json.loads(line) for line in f]
    evidence = evaluate(results, n_resamples=10)["consensus"]
    adjudicated = load_adjudication(adjudication) if adjudication else {}
    for rid, labels in adjudicated.items():
        if rid in evidence and not evidence[rid]:
            evidence[rid] = labels
    fields = {fld: {r: v["consensus_labels"] for r, v in multi_label_consensus(results, fld, labs, {}).items()}
              for fld, labs in MULTI_LABEL_FIELDS.items() if fld != "evidence_type"}
    if artefact_labels:
        with artefact_labels.open(encoding="utf-8") as f:
            evidence = {r["recommendation_id"]: split(r["evidence_artefact"]) for r in csv.DictReader(f)}
    with (ROOT / "aisi_recommendations_clean_input.csv").open(encoding="utf-8") as f:
        text = {r["recommendation_id"]: r for r in csv.DictReader(f)}
    recs = {}
    for rid, labels in evidence.items():
        if not labels:
            continue
        recs[rid] = {"labels": set(labels) if artefact_labels else rec_side(labels), "text": text[rid]["recommendation_text"], "source": text[rid]["source"],
                     "adjudicated": rid in adjudicated and labels == adjudicated[rid],
                     **{fld: set(v.get(rid, [])) for fld, v in fields.items()}}
    with (DATA / "uk-obligations.csv").open(encoding="utf-8") as f:
        obligations = [dict(r, labels=split(r["evidence_artefact"])) for r in csv.DictReader(f)]
    return {"recs": recs, "obligations": obligations, "n_recs_total": len(evidence)}


def main() -> None:
    c = load_corpus()
    edges = load_edges()
    tw = three_way({r: v["labels"] for r, v in c["recs"].items()}, c["obligations"], edges)
    st = statuses(tw, c["obligations"])
    unmet = [o for o in c["obligations"] if st[o["ID"]] != "reached"]
    print(f"{len(edges)} accepted connections; {len(c['recs'])} recs with an evidence label; {len(c['obligations'])} obligations")
    print(f"{sum(map(len, tw.values()))} rec-obligation mappings; unmet obligations (decision 39 rule): {len(unmet)}")
    for o in unmet:
        print(f"  {o['ID']:7} {o['Regulator']:9} {', '.join(artefact_name(l) for l in o['labels'])}")


if __name__ == "__main__":
    main()
