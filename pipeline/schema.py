"""
Canonical label sets and response validation for the rater output schema (prompt v9).

Mirrors the "Storage format: canonical labels" table in aisi_tagging_codebook.md exactly -- keep these
two in sync if the codebook changes.

v17 (2026-09-30, user decision): `intervention_class` dropped entirely and replaced by `evidence_type`
(the piece of evidence a recommendation is about -- see aisi_evidence_type_codebook_draft.md).
Reasons: intervention_class's ~20 labels mixed two questions (what a check looks at vs. how rigorous it
is), its reliability never got past tentative (alpha=0.51 on the full v15 run, 0.44 vs. human labels),
and its rigour labels (`eval_pipeline_meta_validation`, `completeness_coverage_check`) fit every UK
obligation family equally, so they can't route recs to obligations. evidence_type is defined from the
recommendation's own text ("name the noun"), not from the obligations. No rigour field replaces the old
verification tier -- an explicit user decision. v15 outputs keep intervention_class as the historical
record; regenerating reports from them against this schema will fail until a v17 run exists.
Same day: the label set was extended from 12 to 19 so one vocabulary covers both recs and the UK
obligations table (data/uk-obligations.csv). The seven obligation-side labels are expected to be rare
on recs; an obligation label no rec carries is a finding (evidence regulators ask for that frontier
safety research does not address).
Also v17: `risk_framework_thresholds` renamed `safety_framework_thresholds`; `model_base_type` gains
`architecture_agnostic` as its default, so `llm_chatbot` stops doubling as "not specified".
2026-10-05 (user decision, no prompt change -- v17 responses reused): `verification_target` dropped from
analysis. On the full v17 run it largely duplicated evidence_type (evidence_type predicts it 84% of the
time on single-label rows, vs. 52% for the majority class), and DeepSeek's 12 v17 failures were all
evidence_type labels written into verification_target. The one thing it carried that evidence_type
deliberately does not -- whether a rec is about checking an evaluation itself rather than the model --
is kept as the binary `eval_methodology`, now asked directly by the (unversioned) v17 tune of the prompt.
The v17 responses on file predate the tune; derive_analysis_tags maps their verification_target answer
onto eval_methodology (yes if the rater tagged `eval_methodology_validity`; alpha 0.719 on the full run).
2026-10-11 (user decision, no re-run): `domain` labels renamed to UK SIC 2026 sections so the label set rests on
an official, jurisdiction-appropriate classification rather than an ad hoc sector list. 20 labels -> 15: several
old labels merge into one section (finance + insurance -> financial_insurance, etc.); nothing is split, so the
cached v17 responses map onto the new names (DOMAIN_RENAME, applied in derive_analysis_tags). Same names are used
in the obligations' domain_trigger (data/build_regulator_v2.py). Rationale: label_naming_rationale.md.
`companion_mental_health_ai` removed the same day: no source, and no rater used it on any v17 response.

`model_deployment_pattern` was dropped in prompt v4 (2026-09-10, user decision) -- `model_type` is a
single field again (model_base_type), not two orthogonal ones. 8 dimensions, 8 variables now, not 9.

v5 (2026-09-10, user decision, based on real pilot data showing catch-all over-use):
- `harm_taxonomy`: `other_non_frontier_harm` was conflating two different situations -- genuine
  uncommon-but-specific harms (privacy leakage, robustness failure) vs. generic evaluation-methodology
  recommendations that don't target any specific harm type at all. Split into `other_specific_harm`
  (the former) and the new `harm_agnostic_methodology` (the latter).
- `model_base_type`: added `multi_agent_system` as a genuine category (not a revival of the deleted
  model_deployment_pattern field -- one field, real positive-evidence-based signal, not a default).

v6 (2026-09-10, user decision, grounded in real pilot tags): `verification_target`'s
`training_or_deployment_process` was conflating two genuinely different things -- training-stage process
checks (data curation/filtering, checkpoint selection) vs. deployment/operational-stage process checks
(monitoring cadence, safeguard calibration, incident response), which matter to different people (data/
training team vs. ops/trust-and-safety) -- exactly the distinction this field exists to preserve. Split
into `training_process` and `deployment_process`.

v7 (2026-09-10, direct user edit to this file): further label-naming and category revisions:
- `verification_target`: `safety_case_or_argument_document` -> `safety_case_structure`,
  `evaluation_methodology_validity` -> `eval_methodology_validity` (naming tweaks only), and added
  `mechanistic_interpretability` as a new category. Flagged for the user: this field's job is "what kind
  of thing is being scrutinized" (model / document / eval-process / training / deployment), not "which
  technique" -- `intervention_class` already has `interpretability_probes` for the technique itself.
  Kept as placed per explicit instruction, but worth a second look if verification_target's exhaustiveness
  claim (every row is checking one of N things) stops holding cleanly.
- `harm_taxonomy`: `human_influence_persuasion` -> `human_influence`, `societal_resilience` ->
  `societal_impacts` (naming tweaks). The v5 two-way catch-all split (`other_specific_harm` +
  `harm_agnostic_methodology`) was removed entirely and replaced with a single `multiple_harms` category
  -- an explicit, confirmed user decision, not an oversight (confirmed after being flagged: "multiple_harms
  replaces them, that's intentional"). Interpreted broadly in the prompt to also cover what
  `harm_agnostic_methodology` covered (general methodology/process recommendations not tied to one
  specific harm), since that was the dominant real case (73 of 119 pilot responses) -- if that's not the
  intended meaning of `multiple_harms`, the prompt wording needs revisiting.
- `model_base_type`: `llm` -> `llm_chatbot`, `reasoning_model` -> `llm_reasoning_model` (naming tweaks;
  underscored for consistency with every other label -- the user's edit had literal spaces in these two
  values). The catch-all `hybrid_other` was removed entirely with no replacement -- also an explicit,
  confirmed user decision. `llm_chatbot` becomes the practical fallback for genuinely architecture-
  agnostic rows (this corpus is overwhelmingly LLM-based even when the text doesn't say so explicitly --
  see the v5 note above and the prompt's model_base_type section).

v8 (2026-09-10, direct user edit to this file): `verification_target`'s `mechanistic_interpretability`
renamed to `model_weights` -- clearer, more concrete label for the same concept (checking the model's
internals/weights directly, as opposed to `model_behavior_or_capability`'s behavioral/black-box testing).
Naming-only change, same scope.

v15 (2026-09-17, same day, user decision, grounded in the v14 pilot re-run): `model_base_type`'s
`classifier` and `regression` merged into a single `narrow_predictive_model` category. Both were thin and
unstable in the v14 pilot (`classifier` alpha dropped to 0.496 from raters over-correcting away from it
post-v13; `regression` came back essentially unused, alpha=1.0 *(trivial)*) and answer the same underlying
question: is this a narrow, task-specific predictive/scoring model rather than a general-purpose chatbot.
User's own framing: wanted "another bucket for things that aren't chatbots... more data-sciency machine
learning stuff, like financial models or basic line of best fit stuff" -- classifiers (safeguard
classifiers, autograders, content filters) and regression models (risk-scoring, financial models) are both
instances of this, and splitting them was inducing false disagreement (raters agreeing "this is some kind
of classic ML model" but splitting on which subtype) without adding real analytical value. See
aisi_tagging_codebook.md and aisi_rater_system_prompt.md's v15 notes.

v13 (2026-09-17, same day, user decision -- text-only, no label set changes): `model_base_type`'s
`regression` fix in v12 generalized to the whole field. Governing question is now "could the verification
process described feasibly be carried out on / govern this model type" rather than "does the text mention
or exemplify this model type" -- most rows are process-agnostic and still default to `llm_chatbot`, but a
category is only warranted when the process is intrinsically tied to that model type. `classifier` was
tightened the same way as `regression` (a classifier can be *mentioned* without the process itself being
classifier-specific). See aisi_tagging_codebook.md and aisi_rater_system_prompt.md's v13 notes.

v12 (2026-09-17, user decisions from a full red-team pass ahead of the full-corpus run):
- `deployment_stage`: `continuous_ongoing` removed entirely. Pilot data showed it was never converging
  (`continuous_ongoing` alpha=-0.009, `post_deployment` alpha=0.172) even after the v2 fix -- e.g. a
  recommendation with the literal word "continuous" in it still split 2/3 raters onto `post_deployment`.
  User's framing, verbatim: "this label should just mean whether the verification teams have to do the
  evaluating before the model is deployed or after." That's now the field's entire job -- a two-category
  field (`pre_deployment`, `post_deployment`), multi-label so a practice that's genuinely ongoing just
  gets both, same as the existing "unstated -> tag both" convention. See aisi_tagging_codebook.md and
  aisi_rater_system_prompt.md's v12 notes for the full reasoning and the disambiguation additions to
  `verification_target` (model_weights vs. eval_methodology_validity when an experiment's *technique*
  touches weights but what's under verification is a broader claim) and the execute-vs-audit default rule.
  No schema.py changes for those two -- prompt/codebook wording only.
- `harm_taxonomy`: `safeguard_robustness`'s definition broadened to explicitly include unauthorized
  model access/extraction/exfiltration, not just jailbreaks -- closes a real gap found in the pilot data
  (rec_a44258bfa2, a model-extraction-mitigation row, got three totally different tags because none of
  the 7 specific harms named it). No new canonical label added -- folded into the existing category.
- `model_base_type`, `logs_required`, `domain`: definition-text clarifications only, no label set changes.

v9 (2026-09-10, grounded in a real disagreement investigation, not a guess): `intervention_class`'s
`other_verification` catch-all was used on 11.8% of pilot responses -- not extreme like the v5 over-use
cases, but real inspection of every such row found two genuine, recurring gaps (not scatter):
- `continuous_reporting_obligation`: checking whether the developer has to track/monitor/reassess
  something on an ongoing basis over time (triggered reassessment policies, tracking deployed-model
  diversity from live per-user updates, periodic re-audits) -- as opposed to a one-time check. Two real
  pilot rows unanimously landed in `other_verification` for exactly this reason across all 3 raters.
  User: "this is the stuff that the developer has to maintain, like, over time reporting."
- `evaluator_ethics`: checking the integrity, independence, or ethical conduct of whoever is conducting
  the evaluation -- conflicts of interest, bias disclosure, qualifications, independence from the entity
  being evaluated. Broader than just "conflict-of-interest disclosure" per the user's own widening:
  "add something more general that corresponds to evaluators? like evaluator_ethics?"
Also fixed, same pass: `safeguard_pipeline_robustness_testing` had been shortened to `safeguard_robustness`
in a direct user edit, colliding with `harm_taxonomy`'s existing `safeguard_robustness` label (same
string, different meaning per field -- jailbreak/bypass harm vs. safeguard-pipeline stress-testing
technique). Renamed to `safeguard_robustness_testing` to keep the shorter naming while avoiding the
cross-field collision -- flagged and fixed, not asked, since any distinct name resolves it correctly.
No field split was done (`intervention_class` stays one field) -- explicit user decision: "no we're not
adding any new columns, just tweaking the labels in the class."
"""

V17_DEPLOYMENT_STAGE = {"pre_deployment", "post_deployment"}

EVIDENCE_TYPE = {
    "capability_propensity_eval",
    "safeguard_adversarial_test",
    "oversight_validation",
    "safety_case",
    "safety_framework_thresholds",
    "eval_infrastructure",
    "interpretability_analysis",
    "training_data_process",
    "safeguard_implementation",
    "deployment_monitoring",
    "incident_response",
    # labels drawn from the obligation side (shared vocabulary, exhaustive over recs + obligations)
    "risk_impact_assessment",
    "performance_validation",
    "fairness_subgroup_test",
    "documentation_disclosure",
    "policy_procedure",
    "user_redress",
    "legal_regulatory_record",
    "other_evidence",
}

# v19 (2026-10-22, user decision): eval_infrastructure retired into eval_methodology (it named which part of an
# evaluation a rec checks, not what the evaluation is about) and the other_evidence catch-all dropped. EVIDENCE_TYPE
# stays the v17 vocabulary, since the v17 rec, obligation and sensitivity runs on file are validated against it.
RETIRED_V19 = {"eval_infrastructure", "other_evidence"}
EVIDENCE_TYPE_V19 = EVIDENCE_TYPE - RETIRED_V19

V17_HARM_TAXONOMY = {
    "cyber_offense",
    "chem_bio_uplift",
    "autonomy_loss_of_control",
    "safeguard_robustness",
    "strategic_deception_scheming",
    "human_influence",
    "societal_impacts",
    "multiple_harms",
}

V17_MODEL_BASE_TYPE = {
    "architecture_agnostic",
    "llm_chatbot",
    "llm_reasoning_model",
    "multi_agent_system",
    "diffusion_generative_image",
    "narrow_predictive_model",
    "computer_vision",
    "speech_audio",
    "embedding_representation_model",
}

# Domain labels renamed 2026-10-11 to UK SIC 2026 sections (ONS, published 3 Aug 2026), following the OECD
# Framework for the Classification of AI Systems, which describes a system's economic context by industrial
# sector. Section letter in each comment. SIC 62131 (general-purpose AI development) is the one subclass-level label. Old labels -> new: DOMAIN_RENAME below; see label_naming_rationale.md.
DOMAIN = {
    "agriculture_forestry_fishing",       # A
    "energy_water_supply",                # D, E
    "transportation_storage",             # H
    "publishing_broadcasting_content",    # J (incl. 6039 social network sites)
    "telecom_computing_information",      # K (incl. 621 computer programming)
    "financial_insurance",                # L
    "professional_scientific_technical",  # N (incl. 691 legal, 72 scientific R&D)
    "administrative_support",             # O (incl. 78 employment activities)
    "public_administration_defence",      # P
    "education",                          # Q
    "human_health_social_work",           # R
    "general_purpose_ai_development",     # K 62131, general-purpose AI development
    "general_purpose_domain_agnostic",
    "other",
}

# v17 rater responses on file use the pre-2026-10-11 names; derive_analysis_tags maps them. Merges only, no
# splits, so no re-rating is needed.
DOMAIN_RENAME = {
    "agriculture": "agriculture_forestry_fishing",
    "critical_infrastructure": "energy_water_supply",
    "transportation_autonomous_vehicles": "transportation_storage",
    "media_content_moderation": "publishing_broadcasting_content",
    "telecommunications": "telecom_computing_information",
    "software_engineering_coding_assistants": "telecom_computing_information",
    "finance": "financial_insurance",
    "insurance": "financial_insurance",
    "legal_judicial": "professional_scientific_technical",
    "scientific_research": "professional_scientific_technical",
    "employment_hr_hiring": "administrative_support",
    "government_public_sector": "public_administration_defence",
    "defense_military": "public_administration_defence",
    "law_enforcement_surveillance": "public_administration_defence",
    "healthcare": "human_health_social_work",
    "ai_rd_itself": "general_purpose_ai_development",
}

# International AI Safety Report 2026 (Bengio et al., DSIT 2026/001), section 2 and Table 2.5.
V18_HARM_TAXONOMY = {
    "ai_generated_content_crime",   # 2.1.1
    "influence_manipulation",       # 2.1.2
    "cyberattacks",                 # 2.1.3
    "biological_chemical",          # 2.1.4
    "reliability_challenges",       # 2.2.1
    "loss_of_control",              # 2.2.2, only when no Table 2.5 capability below is named
    "agentic_autonomy",             # Table 2.5 "agentic capabilities"
    "deception",                    # Table 2.5
    "situational_awareness",        # Table 2.5
    "oversight_evasion",            # Table 2.5
    "autonomous_replication",       # Table 2.5 "autonomous replication and adaptation"
    "labour_market",                # 2.3.1
    "human_autonomy",               # 2.3.2
    "harm_agnostic",                # default
}

# International AI Safety Report 2026, Table 1.1 and glossary.
V18_MODEL_BASE_TYPE = {
    "language_system", "reasoning_system", "ai_agent", "multi_agent_system", "image_generator",
    "video_generator", "robotics_navigation_system", "biomolecular_structure_predictor", "narrow_ai",
    "architecture_agnostic",        # default
}

# International AI Safety Report 2026, Figure 1.2 / Table 1.2 (stages of general-purpose AI development).
V18_DEPLOYMENT_STAGE = {
    "data_collection_curation", "pre_training", "post_training_fine_tuning", "system_integration",
    "deployment_release", "post_deployment_monitoring",
    "stage_unspecified",            # default
}

# The crosswalk pivot (decision 32): the 17 evidence artefacts, shared by recs (data/evidence_artefact.csv) and
# obligations (uk-obligations.csv, evidence_artefact column). Same vocabulary as the v19 rater field it replaced.
EVIDENCE_ARTEFACT = EVIDENCE_TYPE_V19

# Analysis schema (v18 merged, 2026-10-11): deployment_stage, harm_taxonomy and model_base_type come from the v18
# re-rating; domain and the binaries keep their v17 answers (merge_v18_tags); eval_methodology takes the v19
# re-rating on the recs it covered (merge_v19_tags). 2026-11-13 (user decision): the rated evidence_type field is
# dropped from the analysis and the released dataset; evidence_artefact is the only evidence field. The rater
# responses on file still carry the key, so the v17/v19 validators below keep it.
MULTI_LABEL_FIELDS = {
    "deployment_stage": V18_DEPLOYMENT_STAGE,
    "harm_taxonomy": V18_HARM_TAXONOMY,
    "model_base_type": V18_MODEL_BASE_TYPE,
    "domain": DOMAIN,
}

# The v17 prompt's own label sets, used only to validate v17 prompt responses (validate_response).
V17_MULTI_LABEL_FIELDS = dict(MULTI_LABEL_FIELDS, deployment_stage=V17_DEPLOYMENT_STAGE, evidence_type=EVIDENCE_TYPE,
                              harm_taxonomy=V17_HARM_TAXONOMY, model_base_type=V17_MODEL_BASE_TYPE)

BINARY_FIELDS = ("logs_required", "cot_access_required", "eval_methodology")

ALL_FIELDS = (*V17_MULTI_LABEL_FIELDS.keys(), *BINARY_FIELDS, "rationale")

# Default ("none of the other categories named") label per multi-label field; evidence_type has none.
FIELD_DEFAULTS = {
    "deployment_stage": "stage_unspecified",
    "harm_taxonomy": "harm_agnostic",
    "model_base_type": "architecture_agnostic",
    "domain": "general_purpose_domain_agnostic",
}


def rename_domains(labels: list) -> list:
    """Map pre-2026-10-11 domain labels to their UK SIC 2026 names, dropping duplicates created by merges."""
    out = []
    for lab in labels:
        lab = DOMAIN_RENAME.get(lab, lab)
        if lab not in out:
            out.append(lab)
    return out


def derive_analysis_tags(tags: dict) -> dict:
    """Map a v17 response onto the current fields. Responses from before the 2026-10-05 tune (verification_target,
    no eval_methodology) get eval_methodology = "yes" if the rater tagged eval_methodology_validity. Domain labels
    from before the 2026-10-11 rename are mapped to their UK SIC 2026 names (DOMAIN_RENAME)."""
    out = dict(tags)
    if "verification_target" in out and "eval_methodology" not in out:
        vt = out.pop("verification_target")
        out["eval_methodology"] = "yes" if "eval_methodology_validity" in vt else "no"
    if isinstance(out.get("domain"), list):
        out["domain"] = rename_domains(out["domain"])
    return out


class ValidationError(ValueError):
    """Raised when a rater's JSON response doesn't conform to the v1 output schema."""


def validate_response(obj: dict) -> None:
    """Validate a parsed v17-prompt rater response (v17 label sets). Raises ValidationError on failure."""
    if not isinstance(obj, dict):
        raise ValidationError(f"Response is not a JSON object: {type(obj).__name__}")

    missing = [f for f in ALL_FIELDS if f not in obj]
    if missing:
        raise ValidationError(f"Response is missing required fields: {missing}")

    for field, canonical_set in V17_MULTI_LABEL_FIELDS.items():
        value = obj[field]
        if not isinstance(value, list):
            raise ValidationError(f"Field '{field}' must be a list, got {type(value).__name__}")
        if len(value) == 0:
            raise ValidationError(
                f"Field '{field}' is an empty array -- every multi-label field must be non-empty "
                f"per prompt v1 (see aisi_tagging_codebook.md's non-empty guarantee)"
            )
        invalid = [v for v in value if v not in canonical_set]
        if invalid:
            raise ValidationError(f"Field '{field}' has labels not in the canonical set: {invalid}")
        if len(set(value)) != len(value):
            raise ValidationError(f"Field '{field}' has duplicate labels: {value}")

    for field in BINARY_FIELDS:
        value = obj[field]
        if value not in ("yes", "no"):
            raise ValidationError(f"Field '{field}' must be 'yes' or 'no', got {value!r}")

    if not isinstance(obj["rationale"], str):
        raise ValidationError(f"Field 'rationale' must be a string, got {type(obj['rationale']).__name__}")


# ---------------------------------------------------------------------------------------------------------------
# v18 (2026-10-11, user decision): four fields re-rated with single-source label sets; see label_naming_rationale.md.
# The v18 prompt (aisi_rater_system_prompt_v18.md) asks only three fields: deployment_stage, harm_taxonomy,
# model_base_type. Every other field keeps its v17 answer, so the crosswalk is unaffected. Merged into the analysis
# schema the same day (MULTI_LABEL_FIELDS above, merge_v18_tags below).
# ---------------------------------------------------------------------------------------------------------------

# access_required (Casper et al. 2024 access levels) was piloted in v18 and dropped 2026-10-11: alpha 0.504 on the
# 2-rater pilot, and it largely restates evidence_type. A coarser access level may later be derived from
# evidence_type in code instead of rated. logs_required and cot_access_required keep their v17 answers.

V18_MULTI_LABEL_FIELDS = {
    "deployment_stage": V18_DEPLOYMENT_STAGE,
    "harm_taxonomy": V18_HARM_TAXONOMY,
    "model_base_type": V18_MODEL_BASE_TYPE,
}

# Default labels must stand alone: they mean "no category named", so they cannot be combined with one.
V18_DEFAULTS = {
    "deployment_stage": "stage_unspecified",
    "harm_taxonomy": "harm_agnostic",
    "model_base_type": "architecture_agnostic",
}


def validate_v18_response(obj: dict) -> None:
    """Validate a v18 rater response (three multi-label fields plus rationale). Raises ValidationError."""
    if not isinstance(obj, dict):
        raise ValidationError(f"Response is not a JSON object: {type(obj).__name__}")
    missing = [f for f in (*V18_MULTI_LABEL_FIELDS, "rationale") if f not in obj]
    if missing:
        raise ValidationError(f"Response is missing required fields: {missing}")
    for field, canonical_set in V18_MULTI_LABEL_FIELDS.items():
        value = obj[field]
        if not isinstance(value, list):
            raise ValidationError(f"Field '{field}' must be a list, got {type(value).__name__}")
        if len(value) == 0:
            raise ValidationError(f"Field '{field}' is an empty array")
        invalid = [v for v in value if v not in canonical_set]
        if invalid:
            raise ValidationError(f"Field '{field}' has labels not in the canonical set: {invalid}")
        if len(set(value)) != len(value):
            raise ValidationError(f"Field '{field}' has duplicate labels: {value}")
        default = V18_DEFAULTS.get(field)
        if default in value and len(value) > 1:
            raise ValidationError(f"Field '{field}': default '{default}' must not be combined with other labels")
    if not isinstance(obj["rationale"], str):
        raise ValidationError(f"Field 'rationale' must be a string, got {type(obj['rationale']).__name__}")


def merge_v18_tags(v17_tags: dict | None, v18_tags: dict | None) -> dict | None:
    """One rater's analysis tags for one rec: its v17 answer (mapped by derive_analysis_tags) with deployment_stage,
    harm_taxonomy and model_base_type replaced by its v18 answer. None if either response failed, so a rater
    counts on a rec only when it answered both prompts."""
    if v17_tags is None or v18_tags is None:
        return None
    out = derive_analysis_tags(v17_tags)
    out.update({f: v18_tags[f] for f in V18_MULTI_LABEL_FIELDS})
    out["rationale_v18"] = v18_tags.get("rationale", "")
    return out


# ---------------------------------------------------------------------------------------------------------------
# v19 (2026-10-22, user decision): evidence_type re-rated without eval_infrastructure or other_evidence, on the
# 196 recs where any rater used either in v17. The v19 prompt (aisi_rater_system_prompt_v19.md) asks evidence_type
# and eval_methodology only; every other field keeps its v18 answer.
# ---------------------------------------------------------------------------------------------------------------

V19_FIELDS = ("evidence_type", "eval_methodology")


def validate_v19_response(obj: dict) -> None:
    """Validate a v19 rater response (evidence_type, eval_methodology, rationale). Raises ValidationError."""
    if not isinstance(obj, dict):
        raise ValidationError(f"Response is not a JSON object: {type(obj).__name__}")
    missing = [f for f in (*V19_FIELDS, "rationale") if f not in obj]
    if missing:
        raise ValidationError(f"Response is missing required fields: {missing}")
    value = obj["evidence_type"]
    if not isinstance(value, list):
        raise ValidationError(f"Field 'evidence_type' must be a list, got {type(value).__name__}")
    if len(value) == 0:
        raise ValidationError("Field 'evidence_type' is an empty array")
    invalid = [v for v in value if v not in EVIDENCE_TYPE_V19]
    if invalid:
        raise ValidationError(f"Field 'evidence_type' has labels not in the canonical set: {invalid}")
    if len(set(value)) != len(value):
        raise ValidationError(f"Field 'evidence_type' has duplicate labels: {value}")
    if obj["eval_methodology"] not in ("yes", "no"):
        raise ValidationError(f"Field 'eval_methodology' must be 'yes' or 'no', got {obj['eval_methodology']!r}")
    if not isinstance(obj["rationale"], str):
        raise ValidationError(f"Field 'rationale' must be a string, got {type(obj['rationale']).__name__}")


def merge_v19_tags(v18_tags: dict | None, v19_tags: dict | None) -> dict | None:
    """One rater's analysis tags for one re-rated rec: its v18 merged answer with evidence_type and eval_methodology
    replaced by its v19 answer. None if either failed, so a rater counts on a rec only when it answered both."""
    if v18_tags is None or v19_tags is None:
        return None
    out = dict(v18_tags)
    out.update({f: v19_tags[f] for f in V19_FIELDS})
    out["rationale_v19"] = v19_tags.get("rationale", "")
    return out
