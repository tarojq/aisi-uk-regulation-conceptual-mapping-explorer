"""
RQ2/RQ3 dashboard: the crosswalk from recs to UK regulator obligations, browsed from either end.

Browse (default tab): regulator cards -> obligations -> the evidence artefacts that support each obligation -> the recs
in each artefact bucket. One kind of rec -> artefact link (decisions 25, 31): the label names or evaluates the
artefact. Bars show where recs are dense (colour = evidence artefact, one fixed colour each); obligations and artefact
buckets no rec reaches are shown in red. Each bucket gives the artefact's IR 8477 role in the obligation (decisions
23-24: integral_to, precedes, example_of). Recs in a bucket sort by their fit-check score for that obligation
(decision 33: DeepSeek, 0-3, data/fit_check_pairs.csv) or by how many obligations they reach. An opened rec shows its
source and everything it covers, by regulator.

Reach (decision 39): each obligation carries a Reached / Not reached pill, and opened, lists its evidence grouped by
IR 8477 role with what each role takes: integral_to (every one needs a rec), example_of (one is enough), precedes (a
precondition; never counts on its own). Regulator cards, the summary line and the coverage panel count reached
obligations by the same rule (pipeline.evidence_flow.obligation_status), under the current rec filters and fit floor.

Coverage panel (beside Browse, hideable): the crosswalk read from the rec's side. Tick recs in Browse and they are
drawn to the regulators they reach (a derived mapping wherever R -> A and A -> O, decision 19); each regulator bucket
says how many of its obligations the picked recs cover: red none, orange some, green all. Click buckets to open
them (several at once): each lists its obligations, covered or not, and lines then run only to the open regulators'
obligations (width by fit score); closed buckets stay as headers.

Nothing in the mapping is hidden by fit (decision 37 retires decision 27's low-fit hiding). Filters: legal force
(obligations), then a text search and domain, model type, harm and deployment stage (recs). Filters cascade: each
offers only the values left by the filters above it, with a count, and drops selections that no longer apply. All
counts follow pipeline.evidence_flow. Regulator, obligation, artefact, property, method and
source keys remain in select() for pipeline.fit_check and the RQ3 journeys in report/figures.ipynb.

LLM fit (decisions 36-37), "All" by default: keeps only the mapped rec-obligation pairs the fit check (DeepSeek, 0-3,
every pair scored) rates at or above the chosen floor (1+, 2+ or 3 only), for the obligations and recs the filters
keep. The old on/off LLM view (llm=["on"]) still means 2+. Pairs DeepSeek rates 2+ that no
evidence path reaches have no artefact to be drawn through and are not shown.

Usage: python -m pipeline.dashboard [--port 8050]   then open http://127.0.0.1:8050
The camera icon on the coverage figure saves an SVG for the report.
"""
import argparse
import csv
import json
import math
import re
import textwrap
from collections import Counter, defaultdict

import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from pipeline.crosswalk import DATA, REGULATORS
from pipeline.evidence_flow import (METHODS, artefact_name, crosswalk_edges, load_corpus, method_name,
                                    obligation_status, statuses, three_way)

CORPUS = load_corpus()
EDGES = set(crosswalk_edges())  # empty since decision 31: a rec reaches only its own label's artefact
RECS, OBLS = CORPUS["recs"], CORPUS["obligations"]
OBL_BY_ID = {o["ID"]: o for o in OBLS}
# The whole mapping: nothing is hidden by fit (decision 37 retires decision 27's low-fit hiding).
TW = three_way({r: v["labels"] for r, v in RECS.items()}, OBLS, EDGES)
LLM_AT = 2  # LLM view: DeepSeek fit score at or above this
# IR 8477 property of each artefact -> obligation link, strongest first.
PROPERTIES = ("integral_to", "precedes", "example_of")
with (DATA / "relationship-properties-obligation.csv").open(encoding="utf-8") as fh:
    PROP = {(r["ID"], r["artefact"]): r["property"] for r in csv.DictReader(fh)}


def prop_ok(f, oid, a):
    return not f["properties"] or PROP[(oid, a)] in f["properties"]


def strongest(props):
    return min(props, key=PROPERTIES.index)
ARTEFACTS = sorted({l for o in OBLS for l in o["labels"]}, key=artefact_name)

# Ranking (decision 33): each rec by its own fit-check scores (DeepSeek fit_v2, 0-3, every rec x obligation pair;
# pipeline.fit_check report). Since decision 31 every rec at an artefact shares one link, so link rates cannot rank.
PAIR_FIT, PAIR_REASON = {}, {}
if (DATA / "fit_check_pairs.csv").exists():
    with (DATA / "fit_check_pairs.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            PAIR_FIT[(r["rec"], r["obligation"])] = int(r["score"])
            PAIR_REASON[(r["rec"], r["obligation"])] = r["reason"]


LLM_FLOORS = {"0": "All", "1": "1+", "2": "2+", "3": "3 only"}  # the LLM fit control: lowest DeepSeek score kept


def llm(f):
    """The lowest DeepSeek fit score kept: 0 = the whole mapping. A list is the old on/off switch (on = LLM_AT)."""
    v = f.get("llm")
    if isinstance(v, (list, tuple, set)):
        return LLM_AT if v else 0
    return int(v or 0)


def llm_ok(r, oid, at=LLM_AT):
    return PAIR_FIT.get((r, oid), -1) >= at


# Obligations not reached at each fit floor (0: the whole mapping), by the decision 39 rule: every integral_to artefact
# covered, else at least one example_of artefact; precedes alone never reaches (evidence_flow.obligation_status).
UNMET = {k: {oid for oid, s in statuses(TW, OBLS, PROP, keep=(lambda r, oid, k=k: llm_ok(r, oid, k)) if k else None)
             .items() if s != "reached"} for k in range(4)}


def rec_score(r, rts):
    """(best, mean) fit score over the obligations a rec reaches through these (label, artefact, obligation) routes;
    pairs without a score are left out, (-1, -1) if none has one."""
    s = [PAIR_FIT[(r, o)] for o in {o for *_, o in rts} if (r, o) in PAIR_FIT]
    return (max(s), sum(s) / len(s)) if s else (-1, -1.0)


def by_fit(r, rts):
    best, avg = rec_score(r, rts)
    return -best, -avg

DIRECT, GREY, INK, MUTED, MISS = "#2a78d6", "#b8bfca", "#1b2230", "#5d6677", "#e34948"
# One fixed colour per artefact, so a colour means the same artefact under every filter.
PALETTE = ["#2a78d6", "#eb6834", "#1f9e5a", "#8a4fd1", "#8c5a2b", "#d94fa5", "#13a3b8", "#a8a21a", "#4b5bb5",
           "#e0a100", "#5b8c2a", "#b5446e", "#2f6f6a", "#f08a8a", "#0a3d91"]
ART_COLOR = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(ARTEFACTS)}

DEFAULTS = {"regulators": [], "force": [], "artefacts": [], "properties": [], "obligations": [], "unmet": [], "methods": [],
            "domains": [], "model_types": [], "harms": [], "stages": [], "sources": [], "llm": [], "search": "",
            "relation": "supportive", "rec_sort": "fit"}


def opts(values, label=lambda x: x):
    return [{"label": label(v), "value": v} for v in values]


def values_of(field):
    return sorted({l for v in RECS.values() for l in v[field]})


def short(t, n):
    return t if len(t) <= n else t[: n - 1] + "…"


def wrap(t, width, lines):
    out = textwrap.wrap(t, width)
    if len(out) > lines:
        out = out[:lines]
        out[-1] = short(out[-1], width - 1) + "…"
    return "<br>".join(out)


def src_short(s):
    m = re.search(r"\(([^()]*\d{4}[^()]*)\)\s*$", s)
    return m.group(1) if m else short(s, 40)


def rec_ok(f, v):
    """A rec passes the rec-side facet filters (domain, model type, harm, stage), the source filter, and the search
    (every word must appear in the rec's text or source)."""
    words = (f.get("search") or "").lower().split()
    hay = f"{v['text']} {v['source']}".lower() if words else ""
    return all(not f[k] or v[fld] & set(f[k]) for k, fld in
               (("domains", "domain"), ("model_types", "model_base_type"), ("harms", "harm_taxonomy"),
                ("stages", "deployment_stage"))) and (not f["sources"] or v["source"] in f["sources"])         and all(w in hay for w in words)


def select(f):
    """Apply the filters (with an LLM fit floor, only pairs DeepSeek rates at or above it). Returns (obligations, artefacts in play,
    {rec: [(label, artefact, obligation)]})."""
    obls = [o for o in OBLS
            if (not f["regulators"] or o["Regulator"] in f["regulators"])
            and (not f["force"] or o["legal_force"] in f["force"])
            and (not f["artefacts"] or o["labels"] & set(f["artefacts"]))
            and any(prop_ok(f, o["ID"], a) for a in o["labels"])
            and (not f["obligations"] or o["ID"] in f["obligations"])
            and (not f["unmet"] or o["ID"] in UNMET[llm(f)])]
    arts = set(f["artefacts"]) if f["artefacts"] else {l for o in obls for l in o["labels"]}

    hits = defaultdict(list)
    for o in obls:
        for r, rts in TW[o["ID"]].items():
            if not rec_ok(f, RECS[r]) or (llm(f) and not llm_ok(r, o["ID"], llm(f))):
                continue
            for m, a in rts:
                if a in arts and prop_ok(f, o["ID"], a) and (not f["methods"] or m in f["methods"]):
                    hits[r].append((m, a, o["ID"]))
    return obls, sorted(arts, key=artefact_name), dict(hits)


REC_FACETS = (("domains", "domain"), ("model_types", "model_base_type"), ("harms", "harm_taxonomy"),
              ("stages", "deployment_stage"))
REC_FILTERS = [k for k, _ in REC_FACETS] + ["sources"]


def cascade(f):
    """Top-down filter options: each level's options come only from the levels above it, so later choices never
    narrow earlier lists. Returns ({filter id: dropdown options with counts}, f with stale selections dropped).
    Obligation-side counts are obligations; method and rec-side counts are recs."""
    f = dict(f)
    out = {}

    def level(key, counts, name, order=None):
        vals = sorted(counts, key=order or name)
        out[key] = [{"label": f"{name(v)} ({counts[v]})", "value": v} for v in vals]
        f[key] = [v for v in f[key] if v in counts]

    pool = OBLS
    level("regulators", Counter(o["Regulator"] for o in pool), str, REGULATORS.index)
    pool = [o for o in pool if not f["regulators"] or o["Regulator"] in f["regulators"]]
    level("force", Counter(o["legal_force"] for o in pool), str)
    pool = [o for o in pool if not f["force"] or o["legal_force"] in f["force"]]
    level("artefacts", Counter(l for o in pool for l in o["labels"]), artefact_name)
    pool = [o for o in pool if (not f["artefacts"] or o["labels"] & set(f["artefacts"]))
            and (not f["unmet"] or o["ID"] in UNMET[llm(f)])]
    level("properties", Counter(PROP[(o["ID"], a)] for o in pool for a in o["labels"]
                                if not f["artefacts"] or a in f["artefacts"]), str, PROPERTIES.index)
    pool = [o for o in pool if any(prop_ok(f, o["ID"], a) for a in o["labels"])]

    open_recs = dict(f, obligations=[], methods=[], **{k: [] for k in REC_FILTERS})
    reaching = defaultdict(set)
    for r, rts in select(open_recs)[2].items():
        for *_, o in rts:
            reaching[o].add(r)
    level("obligations", Counter({o["ID"]: len(reaching[o["ID"]]) for o in pool}),
          lambda oid: f"{oid} {OBL_BY_ID[oid]['Obligation_Name']}", lambda oid: oid)

    hits = select(dict(open_recs, obligations=f["obligations"]))[2]
    # Labels outside METHODS (recs labelled with an artefact name) sort after the methods.
    level("methods", Counter(m for rts in hits.values() for m in {m for m, *_ in rts}), method_name,
          lambda m: (METHODS.index(m) if m in METHODS else len(METHODS), m))
    recs = [r for r, rts in hits.items() if not f["methods"] or any(m in f["methods"] for m, *_ in rts)]
    for key, fld in REC_FACETS:
        level(key, Counter(v for r in recs for v in RECS[r][fld]), str)
        recs = [r for r in recs if not f[key] or RECS[r][fld] & set(f[key])]
    level("sources", Counter(RECS[r]["source"] for r in recs), src_short)
    return out, f


def bezier(x1, y1, x2, y2, n=14):
    mx = (x1 + x2) / 2
    xs, ys = [], []
    for i in range(n + 1):
        t = i / n
        xs.append((1 - t) ** 3 * x1 + 3 * (1 - t) ** 2 * t * mx + 3 * (1 - t) * t ** 2 * mx + t ** 3 * x2)
        ys.append((1 - t) ** 3 * y1 + 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3 * y2)
    return xs, ys


REC_SORTS = {"fit": "fit score", "reach": "obligations reached"}


REACHED = "#2e9e5b"
# The reach rule (decision 39) as the dashboard explains it: IR 8477 role -> (heading, what it takes)
ROLE_RULE = {"integral_to": ("integral_to", "every integral_to artefact must be covered"),
             "example_of": ("example_of", "with no integral_to link, one covered example_of artefact is enough"),
             "precedes": ("precedes", "a precondition; never reaches the obligation on its own")}
ROLE_ORDER = ("integral_to", "example_of", "precedes")
FORCE_LABEL = {"binding": "Binding", "statutory_code": "Statutory code", "soft": "Soft", "voluntary": "Voluntary"}


def obl_status(f, oid, recs=None):
    """The obligation's reach under decision 39, counting only the recs the rec filters and fit floor keep (and, with
    recs given, only those). The obligation's own artefacts are all considered, whatever the artefact or property
    filters show. Returns (status, covered artefacts, integral artefacts no kept rec covers)."""
    covered = {a for r, rts in TW[oid].items()
               if (recs is None or r in recs) and rec_ok(f, RECS[r]) and (not llm(f) or llm_ok(r, oid, llm(f)))
               for _m, a in rts}
    labels = OBL_BY_ID[oid]["labels"]
    missing = sorted((a for a in labels if PROP.get((oid, a)) == "integral_to" and a not in covered), key=artefact_name)
    return obligation_status(oid, labels, covered, PROP), covered, missing


def status_text(status, missing):
    """One line saying why an obligation is or is not reached."""
    if status == "reached":
        return "Reached: every integral_to artefact is covered, or (with no integral_to link) at least one example_of"
    if status == "unmet: integral":
        return "Not reached: integral_to " + ", ".join(artefact_name(a) for a in missing) + " has no rec"
    if status == "unmet: example":
        return "Not reached: no example_of artefact has a rec"
    return "Not reached: linked only by precedes"


def status_pill(status, missing):
    ok = status == "reached"
    return html.Span("✓ Reached" if ok else "✗ Not reached", title=status_text(status, missing),
                     style={"fontSize": 11, "fontWeight": 700, "padding": "2px 8px", "borderRadius": 10,
                            "whiteSpace": "nowrap", "color": "white", "background": REACHED if ok else MISS})


def n_reached(rts):
    return len({o for *_, o in rts})


def sort_label(f):
    return {"fit": "fit score (best, then mean)", "reach": "obligations reached"}[f["rec_sort"]]


REG_COLOR = dict(zip(REGULATORS, ["#3b6fb6", "#c2571a", "#2f8a57", "#7a4fb0", "#a0522d", "#1f8fa3"]))
LINK = "#6f86a8"  # one colour for every coverage line


def completeness(k, n):
    """Three steps, so the state reads at a glance: red = none covered, orange = some, green = all."""
    return "#c93a3a" if k == 0 else "#2e9e5b" if k >= n else "#e07b00"


def tint(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {a})"


def coverage_figure(f, recs, opened=()):
    """The picked recs (cards, left) drawn to the regulators they reach (buckets, right). Each bucket says how many of
    its obligations the picked recs reach together under decision 39: red none, orange some, green all. Click buckets
    to open them (several at once): each open one lists its obligations, green reached, orange mapped but not reached,
    red not mapped, and the lines then run from the recs to those obligations. Click an obligation to open its links:
    each artefact it is linked to, labelled with the IR 8477 relationship type (integral_to, example_of, precedes) and
    marked ✓ covered by a picked rec, ✗ an uncovered integral_to link, – otherwise; the recs' lines then run to the
    links they cover, as in the reach-rule figure. opened: "reg:<regulator>" / "obl:<obligation>" (bare names are
    regulators). Line width: share of obligations reached (none open) or fit score (open)."""
    obls, _, hits = select(f)
    recs = [r for r in recs if r in RECS]
    picked = set(recs)
    reached = {r: {o for *_, o in hits.get(r, [])} for r in recs}
    mapped = set().union(*reached.values()) if recs else set()
    st = {o["ID"]: obl_status(f, o["ID"], picked) for o in obls}  # (status, covered artefacts, missing integral)
    covered = {o for o, (s, *_rest) in st.items() if s == "reached" and o in mapped}
    rec_arts = defaultdict(set)  # (rec, obligation) -> artefacts the rec covers there
    for r in recs:
        for _m, a, o in hits.get(r, []):
            rec_arts[(r, o)].add(a)
    reg_obls = defaultdict(list)
    for o in obls:
        reg_obls[o["Regulator"]].append(o["ID"])
    regs = [g for g in REGULATORS if g in reg_obls]
    opened = list(opened or ())
    open_regs = [g for g in regs if g in opened or f"reg:{g}" in opened]
    open_obls = {x[4:] for x in opened if x.startswith("obl:")}
    any_open = bool(open_regs)

    def links_of(o):
        return sorted(OBL_BY_ID[o]["labels"], key=lambda a: (ROLE_ORDER.index(PROP.get((o, a), "precedes")),
                                                             artefact_name(a)))

    rowpx, card_rows = 26, 3.4
    rows = []  # right column, top down: ("g", regulator), ("o", obligation), ("a", (obligation, artefact))
    for g in regs:
        rows.append(("g", g))
        if g in open_regs:
            for o in sorted(reg_obls[g]):
                rows.append(("o", o))
                if o in open_obls:
                    rows += [("a", (o, a)) for a in links_of(o)]
    y = {}
    yy = 0.0
    for i, (k, v) in enumerate(rows):
        nxt = rows[i + 1][0] if i + 1 < len(rows) else "g"
        y[(k, v)] = yy
        if k == "g":
            yy -= (2.2 if not any_open else 1.6) if nxt == "g" else 1.4
        elif nxt == "g":
            yy -= 1.6
        elif nxt == "a":
            yy -= 0.85
        elif k == "a":
            yy -= 0.85 if nxt == "a" else 1.15
        else:
            yy -= 1
    n = max(-yy, len(recs) * card_rows, 4)
    y_rec = {r: -(i * card_rows + 0.6) for i, r in enumerate(recs)}
    XR, XA = 1.0, 1.12  # regulator / obligation nodes, link nodes (indented under their obligation)
    H = int(rowpx * n + 60)

    fig = go.Figure()
    hx, hy, ht = [], [], []
    widths = defaultdict(lambda: ([], []))

    def line(x2, y1, y2, w, tip):
        bx, by = bezier(0.02, y1, x2 - 0.02, y2)
        wx, wy = widths[w]
        wx += bx + [None]
        wy += by + [None]
        hx.append(bx[9])
        hy.append(by[9])
        ht.append(tip)

    for r in recs:
        if any_open:
            for o in sorted(reached[r] & {o for g in open_regs for o in reg_obls[g]}):
                s = PAIR_FIT.get((r, o), -1)
                w = {3: 2.6, 2: 1.9}.get(s, 1.0)
                fit = f"fit {s}/3: {wrap(PAIR_REASON.get((r, o), ''), 80, 3)}" if s >= 0 else "unscored"
                if o in open_obls:
                    for a in sorted(rec_arts[(r, o)], key=artefact_name):
                        line(XA, y_rec[r], y[("a", (o, a))], w,
                             f"{short(RECS[r]['text'], 70)}<br>→ <b>{o}</b> via {PROP.get((o, a))} "
                             f"{artefact_name(a)}<br>{fit}")
                else:
                    line(XR, y_rec[r], y[("o", o)], w,
                         f"{short(RECS[r]['text'], 70)}<br>→ <b>{o}</b> {OBL_BY_ID[o]['Obligation_Name']}<br>{fit}")
        else:
            for g in regs:
                k = len(reached[r] & set(reg_obls[g]))
                if k:
                    line(XR, y_rec[r], y[("g", g)], round(1 + 3 * k / len(reg_obls[g]), 1),
                         f"{short(RECS[r]['text'], 70)}<br>maps to {k} of {len(reg_obls[g])} {g} obligations")
    for w, (wx, wy) in widths.items():
        fig.add_trace(go.Scatter(x=wx, y=wy, mode="lines", line=dict(color=LINK, width=w), opacity=0.45,
                                 hoverinfo="skip", showlegend=False))
    if ht:
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", marker=dict(size=9, opacity=0), hoverinfo="text",
                                 hovertext=ht, showlegend=False))

    # regulator buckets (clickable annotations)
    for g in regs:
        k = sum(1 for o in reg_obls[g] if o in covered)
        fig.add_annotation(
            x=XR, y=y[("g", g)], xanchor="left", yanchor="middle", showarrow=False, align="left", width=250,
            text=f"<b style='color:{REG_COLOR[g]}'>{'▾' if g in open_regs else '▸'} {g}</b>   "
                 f"<b style='color:{completeness(k, len(reg_obls[g]))}'>{k} of {len(reg_obls[g])} reached</b>",
            font=dict(size=13, color=INK), bgcolor=tint(REG_COLOR[g], 0.08), bordercolor=REG_COLOR[g],
            borderwidth=1.5, borderpad=7, captureevents=True, name=f"reg:{g}",
            hovertext=f"click to {'close' if g in open_regs else 'open'} {g}")
    # obligations of the open regulators (clickable: open to show their links)
    for k, o in rows:
        if k != "o":
            continue
        status, _cov, missing = st[o]
        col = REACHED if o in covered else "#e07b00" if o in mapped else MISS
        verdict = "✓ reached" if o in covered else "✗ not reached"
        why = ("reached by the picked recs" if o in covered else status_text(status, missing) if o in mapped
               else "no picked rec maps to it")
        fig.add_annotation(
            x=XR + 0.02, y=y[("o", o)], xanchor="left", yanchor="middle", showarrow=False, align="left",
            text=f"{'▾' if o in open_obls else '▸'} <b>{o}</b> {OBL_BY_ID[o]['Obligation_Name']}  "
                 f"<b style='color:{col}'>{verdict}</b>",
            font=dict(size=11, color=INK), captureevents=True, name=f"obl:{o}",
            hovertext=f"<b>{o} {OBL_BY_ID[o]['Obligation_Name']}</b><br>"
                      f"{wrap(OBL_BY_ID[o]['Operational_Obligation'], 80, 40)}<br>{wrap(why, 80, 4)}<br>"
                      f"click to {'hide' if o in open_obls else 'show'} its links")
    # links of the open obligations: the relationship type, the artefact, and whether a picked rec covers it
    arows = [v for k, v in rows if k == "a"]
    if arows:
        cov = [a in st[o][1] for o, a in arows]
        roles = [PROP.get((o, a), "precedes") for o, a in arows]
        cols = [link_colour(rl, c) for rl, c in zip(roles, cov)]
        fig.add_trace(go.Scatter(
            x=[XA] * len(arows), y=[y[("a", v)] for v in arows], mode="markers+text", textposition="middle right",
            marker=dict(size=8, symbol="square", color=[c if ok else "white" for c, ok in zip(cols, cov)],
                        line=dict(color=cols, width=1.5)),
            text=[f"{rl}  {artefact_name(a)}  <b>{link_mark(rl, c)}</b>" for (o, a), rl, c in zip(arows, roles, cov)],
            textfont=dict(size=10, color=cols), hoverinfo="text",
            hovertext=[f"<b>{o}</b> {rl} <b>{artefact_name(a)}</b><br>"
                       + (f"covered by {sum(1 for r in recs if a in rec_arts[(r, o)])} of the picked recs" if c
                          else "no picked rec covers it") + f"<br>{ROLE_RULE[rl][1]}"
                       for (o, a), rl, c in zip(arows, roles, cov)],
            showlegend=False))
    # rec cards
    for r in recs:
        arts = sorted({a for _, a, _ in hits.get(r, [])}, key=artefact_name)
        k = len(reached[r])
        fig.add_annotation(
            x=0, y=y_rec[r], xanchor="right", yanchor="middle", showarrow=False, align="left", width=230,
            height=int(rowpx * card_rows) - 22, valign="middle", bgcolor="white",
            bordercolor=ART_COLOR[arts[0]] if arts else MISS, borderwidth=1.2, borderpad=6,
            text=f"{wrap(RECS[r]['text'], 40, 2)}<br><span style='color:{MUTED}'>{k} obligations · "
                 f"{short(src_short(RECS[r]['source']), 30)}</span>",
            font=dict(size=11, color=INK), hovertext=wrap(RECS[r]["text"], 80, 10))
    fig.update_layout(height=H, margin=dict(l=6, r=6, t=10, b=6), plot_bgcolor="white", paper_bgcolor="white",
                      xaxis=dict(visible=False, range=[-1.45, XR + 1.75]),
                      yaxis=dict(visible=False, range=[-(n + 0.2), 1.0]), hovermode="closest",
                      font=dict(family="Helvetica, Arial, sans-serif"))
    return fig


def coverage_note(f, recs):
    obls, _, hits = select(f)
    recs = [r for r in recs if r in RECS]
    if not recs:
        return ""
    mapped = {o for r in recs for *_, o in hits.get(r, [])}
    covered = [o for o in mapped if obl_status(f, o, set(recs))[0] == "reached"]
    return (f"{len(recs)} rec{'s' * (len(recs) != 1)} map to {len(mapped)} of {len(obls)} obligations and together "
            f"reach {len(covered)}. Click a regulator to open it: green reached, orange mapped but missing integral "
            "evidence, red not mapped.")


def rec_label(r):
    return f"{short(RECS[r]['text'], 110)} — {src_short(RECS[r]['source'])}"


def rec_detail(r, f, hits, current=None):
    """One rec in full: text, source, labels, then its coverage: every obligation it reaches in this selection,
    grouped by regulator, each with the IR 8477 property of its strongest route and the fit check's score (reason on
    hover). `current` is the obligation it was opened from, highlighted. This is the crosswalk read from the rec's
    side: what else the same evidence covers."""
    rts = hits.get(r, [])
    props = defaultdict(set)
    for _, a, o in rts:
        props[o].add((PROP[(o, a)], a))
    by_reg = defaultdict(list)
    for o in props:
        by_reg[OBL_BY_ID[o]["Regulator"]].append(o)
    v = RECS[r]
    regs = sorted(by_reg, key=REGULATORS.index)

    def obl(o):
        s = PAIR_FIT.get((r, o))
        pr, a = min(props[o], key=lambda x: PROPERTIES.index(x[0]))
        here = o == current
        return html.Div(title=PAIR_REASON.get((r, o), "not scored"), style={
            "display": "grid", "gridTemplateColumns": "10px 60px 1fr auto auto", "gap": 8, "alignItems": "baseline",
            "padding": "3px 6px", "borderRadius": 4, "background": "#eaf2fc" if here else "transparent"}, children=[
            html.Span("●", style={"color": ART_COLOR[a], "fontSize": 10}, title=artefact_name(a)),
            html.B(o),
            html.Span([OBL_BY_ID[o]["Obligation_Name"], html.Span("  (this obligation)" if here else "",
                                                                  style={"color": DIRECT})]),
            html.Span(pr, style={"color": MUTED, "fontSize": 11}),
            fit_pill(s, PAIR_REASON.get((r, o), ""))])

    good = sum(1 for o in props if PAIR_FIT.get((r, o), -1) >= 2)
    return [html.Div(v["text"], style={"fontWeight": 600, "lineHeight": 1.45}),
            html.Div([html.Span("Source: ", style={"color": MUTED}), v["source"]], style={"marginTop": 6}),
            html.Div([html.Span("Labels: ", style={"color": MUTED}),
                      ", ".join(sorted(method_name(m) for m in v["labels"]))], style={"marginTop": 2}),
            html.Div([html.B(f"Covers {len(props)} obligation{'s' * (len(props) != 1)} across {len(regs)} "
                             f"regulator{'s' * (len(regs) != 1)}"),
                      html.Span(f"  ·  {good} rated 2+ by the fit check  ·  hover a row for the judge's reason",
                                style={"color": MUTED, "fontSize": 12})],
                     style={"margin": "12px 0 6px"}),
            html.Div([html.Div([html.Div(g, style={"fontSize": 11, "fontWeight": 700, "color": MUTED,
                                                   "textTransform": "uppercase", "letterSpacing": ".05em",
                                                   "margin": "6px 0 2px"}),
                                *[obl(o) for o in sorted(by_reg[g])]])
                      for g in regs], style={"display": "grid", "gap": 2})]


BROWSE_PAGE = 25  # recs shown per page under an opened artefact in the browse view


def tree_of(f):
    """Returns ({regulator: {obligation: {artefact: [recs]}}}, {regulator: [obligation ids]}, hits). Every filtered
    obligation is listed, reached or not."""
    obls, _, hits = select(f)
    reg_obls = defaultdict(list)
    for o in sorted(obls, key=lambda o: o["ID"]):
        reg_obls[o["Regulator"]].append(o["ID"])
    tree = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r, rts in hits.items():
        for _, a, o in rts:
            tree[OBL_BY_ID[o]["Regulator"]][o][a].append(r)
    return tree, reg_obls, hits


def bar(parts, height=8):
    """A stacked bar from [(share 0-1, colour, tooltip)]."""
    return html.Div([html.Div(title=tip, style={"width": f"{share * 100:.2f}%", "background": col})
                     for share, col, tip in parts if share > 0],
                    style={"display": "flex", "height": height, "borderRadius": 4, "overflow": "hidden",
                           "background": "#eef0f4"})


def chip(o, color):
    return html.Span(o, title=f"{OBL_BY_ID[o]['Obligation_Name']}: {OBL_BY_ID[o]['Operational_Obligation']}",
                     style={"fontSize": 11, "padding": "1px 6px", "borderRadius": 10, "border": f"1px solid {color}",
                            "color": color, "whiteSpace": "nowrap"})


def stat(n, what):
    return html.Span([html.B(f"{n:,}"), f" {what}"], style={"whiteSpace": "nowrap"})


def sort_bucket(recs, o, hits, how):
    """Recs in one obligation's artefact bucket. "fit": DeepSeek's score for this rec and obligation, then the rec's
    best and mean; "reach": obligations the rec reaches in the selection, then fit."""
    fit = lambda r: -PAIR_FIT.get((r, o), -1)
    if how == "reach":
        return sorted(recs, key=lambda r: (-n_reached(hits[r]), fit(r), r))
    return sorted(recs, key=lambda r: (fit(r), *by_fit(r, hits[r]), r))


FIT_PILL = {0: "#e07b00", 1: "#c9a400", 2: "#7cb82f", 3: "#1fae4b"}  # LLM fit 0-3: orange to bright green
REC_GRID = "28px 76px 1fr"  # rank, LLM fit, recommendation (inside the 26px pick column)


def fit_pill(s, why=""):
    """The LLM (DeepSeek) fit score as a pill, orange (0) to bright green (3); grey when the pair wasn't scored."""
    col = FIT_PILL.get(s, "#b8bec9")
    return html.Span(f"{s} / 3" if s is not None else "n/a", className="pill", title=why or "not scored",
                     style={"background": col})


def rec_header():
    """Column headers over a bucket's rec rows."""
    h = {"fontSize": 11, "color": MUTED, "fontWeight": 600, "textTransform": "uppercase", "letterSpacing": ".03em"}
    return html.Div(style={"display": "grid", "gridTemplateColumns": "26px 1fr", "padding": "4px 0 2px"}, children=[
        html.Span("Pick", style=h, title="Tick to add the rec to the coverage view"),
        html.Div(style={"display": "grid", "gridTemplateColumns": REC_GRID, "gap": 10, "padding": "0 4px"}, children=[
            html.Span("#", style={**h, "textAlign": "right"}),
            html.Span("LLM fit", style=h, title="DeepSeek's 0-3 score for how well this rec fits this obligation"),
            html.Span("Recommendation · source paper", style=h)])])


def rec_row(i, r, o, a, f, hits):
    """One rec in a bucket: a tick box to pick it for the coverage view, then rank, its fit to this obligation, text;
    opens to the judge's reason for this obligation and the rec in full."""
    s = PAIR_FIT.get((r, o))
    pick = dcc.Checklist(id={"type": "pick", "r": r, "k": f"{o}|{a}"}, className="pick",
                         options=[{"label": "", "value": "on"}], value=["on"] if r in f.get("picked", ()) else [])
    return html.Div(className="rec", style={"display": "grid", "gridTemplateColumns": "26px 1fr",
                                            "alignItems": "start"}, children=[pick, html.Details(children=[
        html.Summary(style={"display": "grid", "gridTemplateColumns": REC_GRID, "gap": 10,
                            "alignItems": "start", "cursor": "pointer", "padding": "6px 4px"}, children=[
            html.Span(f"{i}", style={"color": MUTED, "textAlign": "right", "paddingTop": 2}),
            html.Span(fit_pill(s, PAIR_REASON.get((r, o), ""))),
            html.Div([html.Div(RECS[r]["text"], style={"lineHeight": 1.4}),
                      html.Div(RECS[r]["source"], style={"fontSize": 12, "color": MUTED, "fontStyle": "italic",
                                                         "marginTop": 3})])]),
        html.Div([html.Div([html.B(f"Fit to {o}: "), PAIR_REASON.get((r, o), "not scored")],
                           style={"marginBottom": 8}),
                  *rec_detail(r, f, hits, current=o)[2:]],
                 style={"padding": "4px 4px 10px 52px", "fontSize": 13}),
    ])])


def role_mark(role, has_recs):
    """What this artefact contributes to the reach rule: integral ✓/✗ (each is needed), example ✓ (one is enough),
    precedes · (never counts on its own)."""
    return html.Span(f"{role} {link_mark(role, has_recs)}", title=f"IR 8477 relationship type: {role}",
                     style={"fontSize": 11, "color": link_colour(role, has_recs), "fontWeight": 600})


def link_mark(role, covered):
    """✓ covered; ✗ an uncovered integral_to link (it stops the obligation being reached); – otherwise."""
    return "✓" if covered and role != "precedes" else "✗" if role == "integral_to" else "–"


def link_colour(role, covered):
    return REACHED if covered and role != "precedes" else MISS if role == "integral_to" else MUTED


def artefact_bucket(o, a, recs, f, hits, is_open, shown, max_recs):
    col = ART_COLOR[a] if recs else MISS
    head = html.Div(id={"type": "art", "o": o, "a": a}, n_clicks=0, className="row" if recs else "",
                    style={"display": "grid", "gridTemplateColumns": "16px minmax(180px, 240px) 150px 1fr auto",
                           "gap": 12, "alignItems": "center", "padding": "7px 10px",
                           "cursor": "pointer" if recs else "default",
                           "borderLeft": f"4px solid {col}", "background": "#fafbfc" if is_open else "white"},
                    children=[
        html.Span(("▾" if is_open else "▸") if recs else "", style={"color": col}),
        html.Span(artefact_name(a), style={"fontWeight": 600, "color": col}),
        role_mark(PROP[(o, a)], bool(recs)),
        bar([(len(recs) / max_recs, col, f"{len(recs)} recs")], 8),
        html.Span(stat(len(recs), "recs") if recs else "no recs", style={"fontSize": 13, "color": INK if recs else MISS}),
    ])
    if not (is_open and recs):
        return html.Div(head, style={"borderTop": "1px solid #eef0f4"})
    ranked = sort_bucket(recs, o, hits, f["rec_sort"])
    body = [rec_header(),
            *[rec_row(i + 1, r, o, a, f, hits) for i, r in enumerate(ranked[:shown])]]
    if len(ranked) > shown:
        body.append(html.Button(f"Show {min(BROWSE_PAGE, len(ranked) - shown)} more ({len(ranked) - shown} not shown)",
                                id={"type": "more", "o": o, "a": a}, n_clicks=0, className="more",
                                style={"color": col, "borderColor": col}))
    return html.Div([head, html.Div(body, style={"padding": "0 10px 10px 30px", "fontSize": 13})],
                    style={"borderTop": "1px solid #eef0f4"})


def obligation_block(o, buckets, f, hits, is_open, open_arts, shown):
    ob = OBL_BY_ID[o]
    recs = {r for rs in buckets.values() for r in rs}
    # The artefacts that support it, within the artefact and IR 8477 filters; ones no rec reaches show as gaps.
    arts = sorted((a for a in ob["labels"] if (not f["artefacts"] or a in f["artefacts"]) and prop_ok(f, o, a)), key=lambda a: (-len(buckets.get(a, [])), artefact_name(a)))
    total = sum(len(buckets.get(a, [])) for a in arts) or 1
    status, _covered, missing = obl_status(f, o)
    head = html.Div(id={"type": "obl", "o": o}, n_clicks=0, className="row",
                    style={"display": "grid", "gridTemplateColumns": "16px 64px 1fr 110px 160px 80px", "gap": 12,
                           "alignItems": "center", "padding": "9px 10px", "cursor": "pointer",
                           "background": "#fafbfc" if is_open else "white"},
                    children=[
        html.Span("▾" if is_open else "▸", style={"color": MUTED}),
        html.B(o, style={"color": INK if status == "reached" else MISS}),
        html.Div([html.Div([html.Span(ob["Obligation_Name"], style={"fontWeight": 600}),
                            html.Span(FORCE_LABEL.get(ob["legal_force"], ob["legal_force"]), title="legal force",
                                      style={"fontSize": 11, "padding": "1px 8px", "borderRadius": 10,
                                             "marginLeft": 8, "border": "1px solid #c9ced8", "color": MUTED,
                                             "whiteSpace": "nowrap"})]),
                  html.Div(ob["Operational_Obligation"],
                           style={"fontSize": 12, "color": MUTED, "marginTop": 2, "lineHeight": 1.4})],
                 style={"minWidth": 0}),
        status_pill(status, missing),
        bar([(len(buckets.get(a, [])) / total, ART_COLOR[a], f"{artefact_name(a)}: {len(buckets.get(a, []))} recs")
             for a in arts], 8),
        html.Span(stat(len(recs), "recs") if recs else "no recs",
                  style={"fontSize": 13, "textAlign": "right", "color": INK if recs else MISS}),
    ])
    if not is_open:
        return html.Div(head, style={"borderTop": "1px solid #eef0f4"})
    mx = max((len(buckets.get(a, [])) for a in arts), default=1) or 1
    # One list, most recs first; each row carries its IR 8477 relationship type and mark (role_mark)
    groups = [artefact_bucket(o, a, buckets.get(a, []), f, hits, f"{o}|{a}" in open_arts,
                              shown.get(f"{o}|{a}", BROWSE_PAGE), mx) for a in arts]
    body = html.Div(groups, style={"padding": "4px 10px 12px 34px"})
    return html.Div([head, body], style={"borderTop": "1px solid #eef0f4"})


def regulator_card(g, obls, obl_ids, f, hits, is_open, open_obls, open_arts, shown):
    recs = {r for b in obls.values() for rs in b.values() for r in rs}
    per_art = defaultdict(set)
    for b in obls.values():
        for a, rs in b.items():
            per_art[a].update(rs)
    order = sorted(per_art, key=lambda a: (-len(per_art[a]), artefact_name(a)))
    total = sum(len(per_art[a]) for a in order) or 1
    unreached = [o for o in obl_ids if obl_status(f, o)[0] != "reached"]  # decision 39 rule
    head = html.Div(id={"type": "reg", "g": g}, n_clicks=0, style={"cursor": "pointer", "display": "grid", "gap": 8},
                    children=[
        html.Span(("▾ " if is_open else "▸ ") + g, style={"fontSize": 17, "fontWeight": 700}),
        html.Div([stat(len(obl_ids) - len(unreached), f"of {len(obl_ids)} obligations reached"),
                  html.Span(" · ", style={"color": MUTED}), stat(len(recs), "recs")], style={"fontSize": 13}),
        bar([(len(per_art[a]) / total, ART_COLOR[a], f"{artefact_name(a)}: {len(per_art[a])} recs") for a in order], 10),
        html.Div([html.Span("Not reached: ", style={"color": MISS}), *[chip(o, MISS) for o in unreached]]
                 if unreached and not is_open else [],
                 style={"display": "flex", "flexWrap": "wrap", "gap": 6, "alignItems": "center", "fontSize": 12}),
    ])
    children = [head]
    if is_open:
        children.append(html.Div([obligation_block(o, obls.get(o, {}), f, hits, o in open_obls, open_arts, shown)
                                  for o in obl_ids], style={"marginTop": 12}))
    return html.Div(children, className="regcard",
                    style={**CARD, "padding": 14, "gridColumn": "1 / -1" if is_open else "auto",
                           "boxShadow": "0 2px 10px rgba(0,0,0,.06)" if is_open else "none"})


def browse(f, open_regs, open_obls, open_arts, shown):
    tree, reg_obls, hits = tree_of(f)
    regs = sorted(reg_obls, key=REGULATORS.index)
    # Open regulators first, so the expanded card sits at the top of the grid.
    regs = [g for g in regs if g in open_regs] + [g for g in regs if g not in open_regs]
    if not regs:
        return html.Div("No obligations match these filters.", style={"color": MUTED})
    return html.Div([regulator_card(g, tree[g], reg_obls[g], f, hits, g in open_regs, open_obls, open_arts, shown)
                     for g in regs],
                    style={"display": "grid", "gap": 12, "gridTemplateColumns": "repeat(auto-fill, minmax(320px, 1fr))"})


def dd(id_, options, placeholder):
    return dcc.Dropdown(id=id_, options=options, multi=True, placeholder=placeholder, style={"fontSize": 13})


def label(t):
    return html.Div(t, style={"fontSize": 11, "fontWeight": 600, "color": MUTED, "textTransform": "uppercase",
                              "letterSpacing": ".05em", "marginBottom": 6, "whiteSpace": "nowrap",
                              "overflow": "hidden", "textOverflow": "ellipsis"})


def field(t, *children):
    return html.Div([label(t), *children], style={"minWidth": 0})


def switch(id_, text, value):
    return dcc.Checklist(id=id_, className="switch", options=[{"label": text, "value": "on"}], value=value,
                         style={"fontSize": 13})


def segmented(id_, choices, value):
    return dcc.RadioItems(id=id_, className="seg", value=value,
                          options=[{"label": v, "value": k} for k, v in choices.items()])


# Regulator is a top-level toggle row (none ticked = all). Obligation, artefact and IR 8477 role are browsed, not
# filtered; evaluation method repeats the artefact (decision 31) and the source paper is shown on each rec. Their keys
# stay in DEFAULTS so select() and its callers (pipeline.fit_check, the RQ3 journeys in report/figures.ipynb) still take
# them.
FILTERS = [
    ("force", dd("force", opts(sorted({o["legal_force"] for o in OBLS})), "Any legal force")),
    ("domains", dd("domains", opts(values_of("domain")), "Any domain")),
    ("model_types", dd("model_types", opts(values_of("model_base_type")), "Any model type")),
    ("harms", dd("harms", opts(values_of("harm_taxonomy")), "Any harm")),
    ("stages", dd("stages", opts(values_of("deployment_stage")), "Any stage")),
]
FILTER_IDS = [k for k, _ in FILTERS] + ["search", "llm", "regulators"]  # recs always sort by fit (DEFAULTS["rec_sort"])

app = Dash(__name__, title="AISI Eval Recommendation to UK Regulator Obligation Dashboard")
# Switches (checkbox restyled) and a segmented control (radio restyled), so every control in the bar matches.
app.index_string = """<!DOCTYPE html>
<html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
.switch label{display:flex;align-items:center;cursor:pointer;min-height:32px}
.switch input{appearance:none;-webkit-appearance:none;flex:none;width:32px;height:18px;border-radius:9px;
  background:#c9ced8;position:relative;cursor:pointer;margin:0 10px 0 0;transition:background .15s}
.switch input::before{content:"";position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;
  background:#fff;transition:transform .15s}
.switch input:checked{background:#2a78d6}
.switch input:checked::before{transform:translateX(14px)}
.seg{display:inline-flex;border:1px solid #c9ced8;border-radius:6px;overflow:hidden;min-height:32px}
.seg label{display:flex;align-items:center;padding:0 12px;cursor:pointer;font-size:13px;margin:0}
.seg label+label{border-left:1px solid #c9ced8}
.seg input{display:none}
.fitseg{display:inline-flex;gap:3px;padding:3px;background:#eef0f4;border-radius:999px}
.fitseg label{display:flex;align-items:center;gap:6px;padding:5px 13px;border-radius:999px;cursor:pointer;
  font-size:13px;font-weight:600;color:#5d6677;margin:0;transition:background .15s,color .15s,box-shadow .15s}
.fitseg label::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--c)}
.fitseg label:hover{background:#fff}
.fitseg input{display:none}
.fitseg label:nth-of-type(1){--c:#b8bec9}
.fitseg label:nth-of-type(2){--c:#c9a400}
.fitseg label:nth-of-type(3){--c:#7cb82f}
.fitseg label:nth-of-type(4){--c:#1fae4b}
.fitseg label:has(input:checked){background:var(--c);color:#fff;box-shadow:0 1px 3px rgba(0,0,0,.18)}
.regseg{display:inline-flex;flex-wrap:wrap;gap:3px;padding:3px;background:#eef0f4;border-radius:999px}
.regseg label{display:flex;align-items:center;padding:5px 13px;border-radius:999px;cursor:pointer;font-size:13px;
 font-weight:600;color:#5d6677}
.regseg label:hover{background:#fff}
.regseg input{display:none}
.regseg label:has(input:checked){background:#2a78d6;color:#fff;box-shadow:0 1px 3px rgba(0,0,0,.18)}
.fitseg label:has(input:checked)::before{background:#fff}
.seg label:has(input:checked){background:#2a78d6;color:#fff}
.row:hover{background:#f6f7f9 !important}
.rec{border-top:1px solid #f0f2f5}
.rec summary{list-style:none}
.rec summary::-webkit-details-marker{display:none}
.rec summary:hover{background:#f6f7f9}
.rec[open] summary{background:#f6f7f9}
.more{margin-top:8px;background:white;border:1px solid;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
.regcard:hover{border-color:#c9ced8 !important}
.bar{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:10px;flex-wrap:wrap;background:#f6f7f9;
  padding:8px 0;border-bottom:1px solid #e6e9ef}
.main{display:grid;gap:14px;align-items:start;grid-template-columns:minmax(0,1fr) minmax(420px,44%)}
.main.solo{grid-template-columns:minmax(0,1fr)}
.panel{position:sticky;top:56px;max-height:calc(100vh - 70px);overflow-y:auto;background:white;
  border:1px solid #dde1e8;border-radius:8px;padding:12px;display:grid;gap:8px;align-content:start}
.main.solo .panel{display:none}
@media (max-width: 900px){.main{grid-template-columns:minmax(0,1fr)}.panel{position:static;max-height:none}}
.pick{padding-top:6px}
.pill{display:inline-block;min-width:44px;text-align:center;color:white;font-weight:700;font-size:12px;
  padding:2px 9px;border-radius:999px;box-shadow:inset 0 -1px 0 rgba(0,0,0,.12)}
.pick input{width:15px;height:15px;cursor:pointer;accent-color:#2a78d6}
</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""
fd = dict(FILTERS)
CARD = {"background": "white", "border": "1px solid #dde1e8", "borderRadius": 8}
RULE = {"borderTop": "1px solid #e6e9ef", "paddingTop": 14}
app.layout = html.Div(style={"fontFamily": "Helvetica, Arial, sans-serif", "padding": 16, "color": INK,
                             "background": "#f6f7f9", "minHeight": "100vh", "display": "grid", "gap": 12,
                             "alignContent": "start"}, children=[
    html.Details(open=True, style={**CARD, "padding": "10px 14px"}, children=[
        html.Summary(style={"cursor": "pointer", "display": "flex", "alignItems": "center", "gap": 16,
                            "flexWrap": "wrap"}, children=[
            html.Span("AISI Eval Recommendation to UK Regulator Obligation Dashboard", style={"fontSize": 18, "fontWeight": 700}),
            html.Span("Filters (click to show / hide)", style={"fontSize": 12, "color": DIRECT, "marginLeft": "auto"}),
        ]),
        html.Div(style={"display": "grid", "gap": 14, "marginTop": 14}, children=[
            # One row of view controls, four equal cells.
            html.Div(style={"display": "grid", "gap": "12px 14px", "alignItems": "start",
                            "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))"}, children=[
                html.Div(title="DeepSeek's 0-3 fit score for each rec and obligation: keep only pairs at or "
                               "above this", children=field("LLM fit (DeepSeek, 0-3)",
                                                            dcc.RadioItems(id="llm", className="fitseg", value="0",
                                                                           options=[{"label": v, "value": k}
                                                                                    for k, v in LLM_FLOORS.items()]))),
                html.Div(title="Show only these regulators' obligations; none ticked shows all",
                         style={"gridColumn": "span 2"},
                         children=field("Regulators  ·  none ticked = all",
                                        dcc.Checklist(id="regulators", className="regseg", value=[],
                                                      options=[{"label": g, "value": g} for g in REGULATORS]))),
            ]),
            html.Div(style={**RULE, "display": "grid", "gap": "12px 14px",
                            "gridTemplateColumns": "repeat(auto-fill, minmax(220px, 1fr))"}, children=[
                field("Search recs (text or source)",
                      dcc.Input(id="search", type="search", debounce=True, placeholder="e.g. red team, Buhl",
                                value=DEFAULTS["search"],
                                style={"width": "100%", "height": 36, "boxSizing": "border-box", "fontSize": 13,
                                       "padding": "0 10px", "border": "1px solid #ccc", "borderRadius": 4})),
                field("Legal force  ·  (n) = obligations", fd["force"]),
                field("Domain  ·  (n) = recs", fd["domains"]),
                field("Model type", fd["model_types"]), field("Harm", fd["harms"]),
                field("Deployment stage", fd["stages"]),
            ]),
        ]),
    ]),
    html.Div(id="summary", style={"fontSize": 14}),
    # Sticky bar: what is picked, and the coverage panel's toggle.
    html.Div(className="bar", children=[
        html.Span("Browse", style={"fontWeight": 700, "fontSize": 15}),
        html.Span(id="pick_count", style={"color": MUTED, "fontSize": 13, "marginLeft": "auto"}),
        html.Button("Clear", id="pick_clear", n_clicks=0, className="more", style={"marginTop": 0}),
        html.Button("Hide coverage", id="cov_toggle", n_clicks=0, className="more", style={"marginTop": 0, "display": "none"}),
    ]),
    html.Div(id="main", className="main solo", children=[
        html.Div(id="browse_view", style={"display": "grid", "gap": 10, "alignContent": "start", "minWidth": 0},
                 children=[
            html.Div(id="browse"),
        ]),
        html.Div(id="cov_panel", className="panel", children=[
            html.Div("Coverage", style={"fontWeight": 700, "fontSize": 15}),
            dcc.Dropdown(id="cov_pick", multi=True, value=[], placeholder="Tick recs in Browse, or type to add one…",
                         options=[{"label": rec_label(r), "value": r}
                                  for r in sorted(RECS, key=lambda r: RECS[r]["text"].lower())],
                         style={"fontSize": 12}),
            html.Div(id="cov_note", style={"fontSize": 13, "color": MUTED}),
            dcc.Graph(id="cov_fig", config={"displaylogo": False, "toImageButtonOptions":
                                            {"format": "svg", "filename": "rec_coverage"}}),
        ]),
    ]),
    dcc.Store(id="cov_shown", data=True),
    dcc.Store(id="cov_open", data=[]),
    dcc.Store(id="b_regs", data=[]),
    dcc.Store(id="b_obls", data=[]),
    dcc.Store(id="b_arts", data=[]),
    dcc.Store(id="b_shown", data={}),
])


def filters_of(vals):
    return dict(DEFAULTS, **{k: DEFAULTS[k] if v is None else v for k, v in zip(FILTER_IDS, vals)})


@app.callback([Output(k, "value") for k in FILTER_IDS] + [Output(k, "options") for k, _ in FILTERS],
              [Input(k, "value") for k in FILTER_IDS])
def apply_filters(*vals):
    """The cascade prunes each filter's options to what the filters above it leave, and drops stale selections."""
    options, f = cascade(filters_of(vals))
    return ([no_update if f[k] == vals[i] else f[k] for i, k in enumerate(FILTER_IDS)]
            + [options[k] for k, _ in FILTERS])


@app.callback(Output("cov_fig", "figure"), Output("cov_fig", "style"), Output("cov_note", "children"),
              [Input(k, "value") for k in FILTER_IDS] + [Input("cov_pick", "value"), Input("cov_open", "data")])
def update_coverage(*vals):
    *vals, recs, open_regs = vals
    f = filters_of(vals)
    recs = recs or []
    if not recs:
        return go.Figure(), {"display": "none"}, "Tick recs in Browse to see which obligations they cover."
    return coverage_figure(f, recs, open_regs or []), {}, coverage_note(f, recs)


@app.callback(Output("cov_open", "data"), Input("cov_fig", "clickAnnotationData"), State("cov_open", "data"),
              prevent_initial_call=True)
def open_regulator(click, current):
    """Click a regulator bucket or an obligation to open it (several can be open); click again to close."""
    name = ((click or {}).get("annotation") or {}).get("name") or ""
    if not name.startswith(("reg:", "obl:")):
        return no_update
    current = [x if x.startswith(("reg:", "obl:")) else f"reg:{x}" for x in (current or [])]
    return [x for x in current if x != name] if name in current else current + [name]


@app.callback(Output("cov_shown", "data"), Input("cov_toggle", "n_clicks"), Input("cov_pick", "value"),
              State("cov_shown", "data"), prevent_initial_call=True)
def toggle_panel(_, picked, shown):
    """The hide button flips the panel; emptying the pick list resets it, so the next tick opens it again."""
    if ctx.triggered_id == "cov_pick":
        return True if not picked else no_update
    return not shown


@app.callback(Output("main", "className"), Output("cov_toggle", "children"), Output("cov_toggle", "style"),
              Output("pick_count", "children"), Output("pick_clear", "style"),
              Input("cov_shown", "data"), Input("cov_pick", "value"))
def show_panel(shown, picked):
    """Coverage stays hidden until a rec is ticked, then opens by itself (unless hidden with the button)."""
    n = len(picked or [])
    count = f"{n} rec{'s' * (n != 1)} picked" if n else "Tick recs to see their coverage"
    on = shown and n > 0
    btn = {"marginTop": 0} if n else {"marginTop": 0, "display": "none"}
    return ("main" if on else "main solo", "Hide coverage" if on else f"Show coverage ({n})", btn, count, btn)


@app.callback(Output("cov_pick", "value"),
              Input({"type": "pick", "r": ALL, "k": ALL}, "value"), Input("pick_clear", "n_clicks"),
              State("cov_pick", "value"), prevent_initial_call=True)
def pick_recs(_, __, picked):
    """Tick boxes in Browse add or drop a rec. Re-rendered boxes fire too, but they already agree with the pick list,
    so only a box that disagrees with it changes anything (a drop counts only when one box fired: a real click)."""
    picked = list(picked or [])
    if ctx.triggered_id == "pick_clear":
        return []
    changed = False
    for trig in ctx.triggered:
        if not trig["prop_id"].startswith("{"):
            continue
        r = json.loads(trig["prop_id"].rsplit(".", 1)[0])["r"]
        on = bool(trig["value"])
        if on and r not in picked:
            picked, changed = picked + [r], True
        elif not on and r in picked and len(ctx.triggered) == 1:
            picked, changed = [x for x in picked if x != r], True
    return picked if changed else no_update


@app.callback(Output("summary", "children"), [Input(k, "value") for k in FILTER_IDS])
def update_summary(*vals):
    f = filters_of(vals)
    obls, _, hits = select(f)
    reached = [o for o in obls if obl_status(f, o["ID"])[0] == "reached"]
    regs = {o["Regulator"] for o in obls}
    return (f"{len(hits):,} recs map to these obligations; {len(reached)} of {len(obls)} are reached across "
            f"{len(regs)} regulator{'s' * (len(regs) != 1)} (every integral artefact covered, or with none "
            "integral, at least one example).")


@app.callback(Output("browse", "children"), Output("b_regs", "data"), Output("b_obls", "data"),
              Output("b_arts", "data"), Output("b_shown", "data"),
              [Input(k, "value") for k in FILTER_IDS]
              + [Input({"type": "reg", "g": ALL}, "n_clicks"), Input({"type": "obl", "o": ALL}, "n_clicks"),
                 Input({"type": "art", "o": ALL, "a": ALL}, "n_clicks"),
                 Input({"type": "more", "o": ALL, "a": ALL}, "n_clicks"), Input("cov_pick", "value")],
              State("b_regs", "data"), State("b_obls", "data"), State("b_arts", "data"), State("b_shown", "data"))
def update_browse(*args):
    vals, (_, _, _, _, picked, regs, obls, arts, shown) = args[:len(FILTER_IDS)], args[len(FILTER_IDS):]
    f = dict(filters_of(vals), picked=set(picked or []))
    regs, obls, arts, shown = list(regs or []), list(obls or []), list(arts or []), dict(shown or {})

    def toggle(xs, x):
        return [y for y in xs if y != x] if x in xs else xs + [x]

    tid = ctx.triggered_id
    # Pattern-matched inputs also fire when new components appear; act only on a real click.
    if isinstance(tid, dict) and ctx.triggered and ctx.triggered[0]["value"] and len(ctx.triggered) == 1:
        if tid["type"] == "reg":
            regs = toggle(regs, tid["g"])
        elif tid["type"] == "obl":
            obls = toggle(obls, tid["o"])
        else:
            key = f"{tid['o']}|{tid['a']}"
            if tid["type"] == "art":
                arts = toggle(arts, key)
                shown.pop(key, None)
            else:
                shown[key] = shown.get(key, BROWSE_PAGE) + BROWSE_PAGE
    return browse(f, regs, obls, arts, shown), regs, obls, arts, shown


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8050)
    app.run(debug=False, port=p.parse_args().port)


if __name__ == "__main__":
    main()
