#!/usr/bin/env python3
"""Render repository-only figures and an untracked, exhaustive value audit."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dk-figure-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
DATA = ROOT / "results/figure_data"
THEMES = {
    "light": dict(bg="#ffffff", fg="#191919", secondary="#666666", grid="#e6e6e6",
                  colors=["#257de0", "#f47230", "#00b894"], ramp=["#cce3fd", "#0e3d7e"]),
    "dark": dict(bg="#0d1117", fg="#efefef", secondary="#9c9c9c", grid="#30363d",
                 colors=["#338ced", "#e76624", "#00a888"], ramp=["#0e3d7e", "#cce3fd"]),
}
LABELS = {
    "D1": "Gemma 26B default", "D2": "Gemma 4B default", "D3": "Gemma 2B default",
    "D4": "Hydrogen default", "D5": "Gemini 3.8 Flash default",
    "G1": "Hydrogen agent · Gemini", "G2": "Gemini 3.8 Flash agent",
    "G3": "Neon agent", "G4": "Gemini 3.5 Flash agent",
    "G5": "Hydrogen agent · Nomic", "G6": "Gemma 26B agent · 32k",
    "G7": "Gemma 4B agent", "G8": "Gemma 2B agent", "G9": "Gemma 26B agent · 131k",
}
GROUPS = {
    "claim_check": "Claim checking", "metadata_oot": "Metadata", "numeric_compare": "Numeric comparison",
    "evolution": "Research evolution", "expertise": "Expertise", "list_all": "List-all",
    "methods_data": "Methods", "synthesis": "Synthesis", "inventory": "Inventory",
}
FINDINGS = {
    "cost_vs_quality": "Hydrogen agent gives the highest scores for about $0.60.",
    "agent_vs_default": "Agent mode adds 14 to 33 points for models that can drive search.",
    "reading_vs_search": "Strong agents retrieve all the evidence; default mode finds under half.",
    "reranker": "The shipped reranker erases Gemini’s embedding advantage.",
    "list_ladder": "Strong agents keep list recall high as the required list grows.",
    "group_heatmap": "Vertex agents win every question group except metadata.",
    "turn_ladder": "More than six turns raises cost without improving scores.",
    "agent_behavior": "Strong agents make multiple tool calls in most turns.",
}
AUDIT: list[tuple[str, str, str, str, str]] = []
EDITS = [
    "README.md: replace the retrieval/oracle row with same-set v2 evidence-retrieval coverage (16 questions).",
    "README.md: replace the oracle-versus-agent small-model row with v2 early-stop and tool-call facts.",
    "README.md: add a standalone oracle paragraph naming v1 q01–q37, n=37, two passes / 74 runs per model and all five scores; cite FINAL_REPORT.md §8.",
    "docs/EVALUATION.md, At a glance: replace the retrieval/oracle row with the v2 evidence-retrieval result.",
    "docs/EVALUATION.md, At a glance: replace the small-model cross-set comparison with v2 trace facts.",
    "docs/EVALUATION.md, Round 2: specify the oracle set (v1 q01–q37), n=37 and two passes / 74 runs per model; retain only same-set oracle scores.",
    "docs/EVALUATION.md, Final results introduction: explicitly separate the 674 v2 answers from the 148 v1 oracle runs and name the oracle set and n.",
    "docs/EVALUATION.md, Paired comparisons: replace the oracle-versus-final-run inference with a standalone v1-only oracle item naming the shared set and n for all five models.",
    "docs/EVALUATION.md, Paired comparisons: add a separate v2 search-behavior item (17/18 of 33 runs; no multiple calls in a Gemma turn).",
    "docs/EVALUATION.md, Cross-cutting findings #1: replace mixed oracle/final-run evidence with v2 retrieval coverage on 16 questions.",
    "docs/EVALUATION.md, Cross-cutting findings #3: make the Carbon/Gemma 26B oracle comparison explicitly v1 q01–q37, n=37, two passes; give the same-set means and paired CI.",
    "docs/EVALUATION.md, Cross-cutting findings #11: replace the oracle/agent score comparison with same-set v2 trace facts.",
]


def doc_rows(path: str, section: str):
    active = False
    for line_no, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if line.startswith("#"):
            if active:
                break
            active = line.strip() == section
        elif active and line.startswith("|"):
            yield line_no, [v.strip() for v in line.strip("|").split("|")]


def source(path: str, section: str, line: int) -> str:
    return f"{path}:{line} ({section.lstrip('# ')})"


def snapshot(name: str, rows: list[dict], origin: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    payload = f"# Source: {origin}\n" + frame.to_csv(index=False, lineterminator="\n")
    target = DATA / f"{name}.csv"
    if not target.exists() or target.read_text() != payload:
        target.write_text(payload)
    return pd.read_csv(target, comment="#")


def extract_tables():
    """Doc-only numbers are materialized with row-level provenance before use."""
    rows = []
    path, section = "docs/FINAL_REPORT.md", "## 2. Headline Table per Arm"
    for ln, c in doc_rows(path, section):
        arm = c[0].strip("* ")
        if arm in LABELS:
            mean, lo, hi = map(float, re.findall(r"[\d.]+", c[2]))
            rows.append(dict(arm=arm, score_pct=mean, ci_lo_pct=lo, ci_hi_pct=hi,
                             source=source(path, section, ln)))
    headline = snapshot("score_intervals", rows, f"{path}, §2 Headline Table per Arm (post-run corrections)").set_index("arm")
    rows = []
    path, section = "docs/FINAL_REPORT.md", "## 5. Paired Comparisons (Mean Δ Key-Fact & 95% Paired Bootstrap CI)"
    for ln, c in doc_rows(path, section):
        pair = c[0].strip("` ")
        if pair in ["G1 - D4", "G2 - D5", "G6 - D1"]:
            lo, hi = map(float, re.findall(r"[+-]?[\d.]+", c[6]))
            rows.append(dict(pair=pair, delta_pct=float(re.search(r"[\d.]+", c[5])[0]),
                             ci_lo_pct=lo, ci_hi_pct=hi, n=int(c[2]), source=source(path, section, ln)))
    paired = snapshot("paired_intervals", rows, f"{path}, §5 Paired Comparisons (post-run corrections)").set_index("pair")
    rows = []
    path, section = "docs/EVALUATION.md", "## 6. Why agents win: trace analysis"
    denominator_line = next(line for line in (ROOT / path).read_text().splitlines()
                            if line.startswith("Share of gold key facts"))
    evidence_n = int(re.search(r"\((\d+) questions", denominator_line)[1])
    for ln, c in doc_rows(path, section):
        if c[0].startswith(("G", "D")) and len(c) == 2:
            rows.append(dict(setup=c[0].split(" ")[0], setup_group=c[0], evidence_pct=float(c[1].strip("%")),
                             n_questions=evidence_n, source=source(path, section, ln)))
    evidence = snapshot("evidence_retrieved", rows, f"{path}, §6 evidence-retrieved table (16 gold-evidence qset_v2 questions)")
    rows = []
    for ln, c in doc_rows(path, section):
        if c[0].startswith("G") and len(c) == 7:
            rows.append(dict(arm=c[0].split(" ")[0], multi_call_pct=float(c[5].strip("%")),
                             denominator="all agent turns in completed final-run traces", source=source(path, section, ln)))
    behavior = snapshot("agent_behavior", rows, f"{path}, §6 tool-call trace table (all agent turns)").set_index("arm")
    return headline, paired, evidence, behavior


def table_lookup(path: str, section: str, key: str):
    for ln, cells in doc_rows(path, section):
        if cells[0] == key:
            return ln, cells
    raise ValueError(f"Missing source row: {path}, {section}, {key}")


def record(fig, item, value, origin, matches=True):
    AUDIT.append((fig, item, str(value), origin, "Y" if matches else "N"))


def load_data():
    headline, paired, evidence, behavior = extract_tables()
    raw = pd.read_csv(ROOT / "results/runs.csv")
    runs = raw.copy()
    corrected = ["G1:p2:v2_33", "G2:p2:v2_33", "G5:p1:v2_33"]
    assert runs.run_id.is_unique
    assert set(corrected) <= set(runs.run_id)
    assert runs.loc[runs.run_id.isin(corrected), "score"].isin([0.5, 1.0]).all()
    runs.loc[runs.run_id.isin(corrected), "score"] = 1.0
    excluded = runs.run_id == "G3:p1:v2_05"
    assert excluded.sum() == 1
    runs = runs.loc[~excluded].copy()
    q = runs.groupby(["setup", "question_id"], sort=True).score.mean().unstack(0)
    scores = q.mean() * 100
    costs = runs.groupby("setup").cost.mean()
    # Means and cost agree with the corrected narrative; published intervals are
    # used verbatim, rather than re-estimated from six-decimal telemetry scores.
    np.testing.assert_allclose(scores.loc[headline.index], headline.score_pct, atol=0.051, rtol=0)
    for arm in LABELS:
        assert q[arm].count() == (32 if arm == "G3" else 33)
    ep = "docs/EVALUATION.md"
    for ln, c in doc_rows(ep, "### Headline"):
        arm = c[0].split(" ")[0]
        if arm in LABELS and " / " not in c[0]:
            assert abs(scores[arm] - float(re.search(r"[\d.]+", c[1])[0])) <= .051
            assert abs(costs[arm] - float(c[3].strip("$"))) <= .0051
            if "(" in c[1]:
                ci = list(map(float, re.findall(r"[\d.]+", c[1])))[1:]
                np.testing.assert_allclose(headline.loc[arm, ["ci_lo_pct", "ci_hi_pct"]].astype(float), ci, atol=.051, rtol=0)
    telemetry = pd.read_csv(ROOT / "results/per_run_telemetry.csv")
    # Validate both public telemetry exports before borrowing categories/recall.
    np.testing.assert_allclose(raw.score, telemetry.key_fact_score, atol=0, rtol=0)
    assert (raw.question_id == telemetry.qid).all() and (raw.setup == telemetry.arm).all()
    runs = runs.merge(telemetry[["arm", "pass_idx", "qid", "category"]],
                      left_on=["setup", "pass", "question_id"], right_on=["arm", "pass_idx", "qid"], validate="one_to_one")
    for pair, ref in paired.iterrows():
        a, b = pair.split(" - ")
        assert abs((q[a] - q[b]).mean() * 100 - ref.delta_pct) <= .051
        assert (q[a] - q[b]).notna().sum() == ref.n
        assert all(f"{v:+.1f}" in (ROOT / ep).read_text() for v in [ref.ci_lo_pct, ref.ci_hi_pct])
    return runs, q, scores, costs, headline, paired, evidence, behavior


def style(theme):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "text.color": t["fg"],
                        "axes.labelcolor": t["secondary"], "axes.labelsize": 16,
                        "xtick.color": t["secondary"], "ytick.color": t["secondary"],
                        "axes.facecolor": t["bg"], "figure.facecolor": t["bg"],
                        "savefig.facecolor": t["bg"], "grid.color": t["grid"], "grid.linewidth": .7,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "axes.spines.bottom": False, "axes.spines.left": False,
                        "lines.linewidth": 1.44, "lines.markersize": 7.2,
                        "xtick.major.size": 0, "ytick.major.size": 0,
                        "svg.fonttype": "path", "svg.hashsalt": "dk-reproducible-figures",
                        "axes.unicode_minus": False})
    return t


def canvas(name, subtitle, t):
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fs = 25 if name == "reading_vs_search" else 28
    fig.text(.055, .925, FINDINGS[name], fontsize=fs, weight="bold", va="top")
    fig.text(.055, .858, subtitle, fontsize=16, color=t["secondary"], va="top")
    return fig


def foot(fig, text, t, note=None):
    if note:
        fig.text(.055, .098, note, fontsize=13, color=t["secondary"], va="bottom")
    fig.text(.055, .045, f"Source: {text}", fontsize=12, color=t["secondary"], va="bottom")


def axes(fig, rect, t, grid="y"):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid)
    return ax


def percent(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(100, decimals=0))


def leader(ax, xy, xytext, text, t, **kwargs):
    return ax.annotate(text, xy=xy, xytext=xytext, fontsize=14, va="center", ha="left",
                       arrowprops=dict(arrowstyle="-", color=t["secondary"], lw=.65),
                       color=t["fg"], **kwargs)


def f1(d, t):
    runs, q, scores, costs, ref, *_ = d
    name = "cost_vs_quality"
    fig = canvas(name, "Cached cost/question × key-fact score with 95% CI · n=33 questions/setup; Neon n=32", t)
    local = axes(fig, [.08, .22, .24, .55], t)
    cloud = axes(fig, [.38, .22, .565, .55], t)
    for ax in [local, cloud]:
        ax.set_ylim(0, 120); ax.set_yticks([0, 25, 50, 75, 100]); percent(ax)
    local.set_xlim(0, 1); local.set_xticks([])
    local.set_ylabel("Key-fact score", labelpad=10)
    local.text(.5, 1.045, "local, $0", transform=local.transAxes, ha="center", fontsize=18, weight="bold")
    cloud.set_xscale("log"); cloud.set_xlim(.012, 4.5)
    cloud.set_xticks([.02, .05, .1, .2, .5, 1, 2]); cloud.set_xticklabels(["$0.02", "$0.05", "$0.10", "$0.20", "$0.50", "$1", "$2"])
    cloud.xaxis.set_minor_locator(NullLocator()); cloud.set_yticklabels([])
    cloud.set_xlabel("Cost per question (cached USD, log scale)", labelpad=16)
    local_order = ["G9", "G6", "D1", "D2", "G7", "D3", "G8"]
    for i, arm in enumerate(local_order):
        x, y = .055 + .029 * i, scores[arm]
        color = t["colors"][0 if arm.startswith("G") else 1]
        local.errorbar(x, y, yerr=[[y-ref.loc[arm,"ci_lo_pct"]], [ref.loc[arm,"ci_hi_pct"]-y]],
                       fmt="o", color=color, mfc=t["bg"], mec=color, mew=1.44, capsize=3, elinewidth=1.44, zorder=4)
        label = LABELS[arm].replace(" · ", "\n") + f" · {y:.1f}%"
        leader(local, (x, y), (.34, 108-15*i), label, t)
    positions = {"G5": (.14, 112), "G1": (.8, 112), "G3": (1.7, 91), "G2": (.06, 82),
                 "G4": (.65, 66), "D4": (.045, 55), "D5": (.013, 38)}
    for arm, pos in positions.items():
        y, x = scores[arm], costs[arm]
        color = t["colors"][0 if arm.startswith("G") else 1]
        cloud.errorbar(x, y, yerr=[[y-ref.loc[arm,"ci_lo_pct"]], [ref.loc[arm,"ci_hi_pct"]-y]],
                       fmt="o", color=color, mfc=color, capsize=3, elinewidth=1.44, zorder=4)
        leader(cloud, (x, y), pos, LABELS[arm] + f"\n{y:.1f}% · ${x:.2f}", t)
    foot(fig, "results/runs.csv (corrected); results/figure_data/score_intervals.csv; EVALUATION.md §5", t,
         "Blue = agent · Orange = default · Filled = Vertex · Hollow = local · Local x positions separate overlapping intervals.")
    for arm in LABELS:
        record("F1", LABELS[arm], f"score={scores[arm]:.6f}%; 95% CI=[{ref.loc[arm,'ci_lo_pct']}, {ref.loc[arm,'ci_hi_pct']}]%; cost=${costs[arm]:.6f}; n={q[arm].count()}",
               f"results/runs.csv setup={arm}, mean across question means / mean cached cost; {ref.loc[arm,'source']}; docs/EVALUATION.md §5 Headline")
    return fig


def f2(d, t):
    _, q, scores, _, _, paired, *_ = d
    fig = canvas("agent_vs_default", "Key-fact score · n=33 paired questions/model · paired differences with published 95% CI", t)
    ax = axes(fig, [.23, .23, .49, .52], t, "x")
    ax.set_xlim(30, 106); ax.set_ylim(-.65, 2.6)
    ax.set_xticks([40, 60, 80, 100]); percent(ax, "x"); ax.set_xlabel("Key-fact score", labelpad=18)
    models = ["Hydrogen", "Gemini 3.8 Flash", "Gemma 26B"]
    ax.set_yticks([2, 1, 0], models)
    for y, (agent, default) in zip([2, 1, 0], [("G1", "D4"), ("G2", "D5"), ("G6", "D1")]):
        a, b = scores[agent], scores[default]
        ax.plot([b, a], [y, y], color=t["grid"], lw=1.44, zorder=2)
        for v, mode, color in [(b, "default", t["colors"][1]), (a, "agent", t["colors"][0])]:
            ax.plot(v, y, "o", color=color, ms=9)
            ax.text(v, y+.22, f"{mode}\n{v:.1f}%", ha="center", fontsize=15)
        ref = paired.loc[f"{agent} - {default}"]
        fig.text(.765, .23+.52*(y+.65)/3.25, f"+{ref.delta_pct:.1f} pts\n[{ref.ci_lo_pct:+.1f}, {ref.ci_hi_pct:+.1f}]", fontsize=20, va="center")
        record("F2", f"{agent} vs {default}", f"default={b:.6f}%; agent={a:.6f}%; delta=+{ref.delta_pct} pts; CI=[{ref.ci_lo_pct}, {ref.ci_hi_pct}]; n={ref.n}",
               f"results/runs.csv corrected question means; {ref.source}; docs/EVALUATION.md §5 Paired comparisons")
    fig.text(.765, .79, "Agent − default", fontsize=16, color=t["secondary"])
    foot(fig, "results/runs.csv (corrected); results/figure_data/paired_intervals.csv; EVALUATION.md §5", t,
         "Gemma 26B agent uses the paired 32k-context setup; all three comparisons use the same 33 questions.")
    return fig


def f3(d, t):
    evidence = d[6]
    fig = canvas("reading_vs_search", "Gold-fact evidence retrieved · denominator: 16 gold-evidence questions from the final qset_v2 run", t)
    ax = axes(fig, [.49, .20, .42, .58], t, "x")
    labels = ["Hydrogen agent · Gemini", "Hydrogen agent · Nomic", "Neon agent",
              "Gemini 3.8 Flash agent", "Gemini 3.5 Flash agent",
              "Gemma 26B agent (32k and 131k, pooled)",
              "Default mode, Gemini embeddings (Hydrogen, 3.8 Flash)",
              "Default mode, Nomic embeddings (Gemma 26B, 4B, 2B)"]
    assert len(evidence) == len(labels)
    for i, (row, label) in enumerate(zip(evidence.itertuples(), labels)):
        y = len(labels)-1-i
        color = t["colors"][0 if row.setup.startswith("G") else 1]
        ax.barh(y, row.evidence_pct, height=.22, color=color)
        ax.text(row.evidence_pct+1.6, y, f"{row.evidence_pct:g}%", va="center", fontsize=17)
        record("F3", label, f"evidence={row.evidence_pct}%; n={row.n_questions} questions", row.source)
    ax.set_yticks(range(len(labels)), labels[::-1]); ax.tick_params(axis="y", labelsize=14); ax.set_ylim(-.65, len(labels)-.35)
    ax.set_xlim(0, 110); ax.set_xticks([0, 25, 50, 75, 100]); percent(ax, "x")
    ax.set_xlabel("Share of gold key facts with evidence retrieved", labelpad=16)
    foot(fig, "results/figure_data/evidence_retrieved.csv ← EVALUATION.md §6, evidence-retrieved table", t,
         "One bar per published row, preserving pooled setups. All bars use the same 16 gold-evidence questions.")
    return fig


def f4(d, t):
    b = pd.read_csv(ROOT / "results/partB_summary.csv")
    c = pd.read_csv(ROOT / "results/partC_summary.csv").set_index("run")
    n = int(c.n_gold.iloc[0])
    fig = canvas("reranker", f"Hit@5 · n={n:,} query–question pairs with gold evidence per method and embedding setup", t)
    ax = axes(fig, [.12, .34, .80, .43], t)
    ax.set_xlim(-.5, 1.5); ax.set_ylim(0, .53); ax.set_yticks([0, .1, .2, .3, .4, .5]); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    width = .085; gap = 2 * 2 / (16*100*.80)
    methods = ["Semantic\nonly", "Shipped\nreranker", "RRF"]
    for group, (prefix, label) in enumerate([("gem", "Gemini"), ("nom", "Nomic")]):
        semantic = b[(b.run == f"partB_{'gemini' if prefix=='gem' else 'nomic'}") & (b.method == "semantic")].iloc[0]
        rows = [semantic, c.loc[f"{prefix}_rerank_ettin_f0"], c.loc[f"{prefix}_rrf_f0"]]
        for j, row in enumerate(rows):
            x = group + (j-1)*(width+gap)
            ax.bar(x, row["hit@5"], width=width, color=t["colors"][j])
            # Direct labels sit in separate columns to keep the bars thin.
            lx = group + (j-1)*.235
            leader(ax, (x, row["hit@5"]), (lx-.07, row["hit@5"]+.055), f"{100*row['hit@5']:.2f}%", t)
            ax.annotate(methods[j], xy=(x, 0), xytext=(lx, -.08),
                        textcoords=ax.get_xaxis_transform(), ha="center", va="top", fontsize=14,
                        arrowprops=dict(arrowstyle="-", color=t["secondary"], lw=.65))
            if j:
                ax.text(lx, -.25, f"{row.med_ms:,.0f} ms", ha="center", va="top", fontsize=14, transform=ax.get_xaxis_transform())
            origin = f"results/partB_summary.csv partB_{'gemini' if prefix=='gem' else 'nomic'}, semantic" if j == 0 else f"results/partC_summary.csv run={prefix}_{'rerank_ettin_f0' if j==1 else 'rrf_f0'}"
            doc_key = f"{label}, " + ["semantic only", "current hybrid (Ettin)", "RRF, no reranker"][j]
            ln, cells = table_lookup("docs/EVALUATION.md", "## 7. Hybrid search: the reranker problem", doc_key)
            assert abs(row["hit@5"]-float(cells[1])) <= .00051
            if j:
                assert abs(row.med_ms-float(cells[4].replace(",", "").replace(" ms", ""))) <= 1
            record("F4", f"{label}, {methods[j].replace(chr(10),' ')}", f"Hit@5={row['hit@5']}; n={int(row.n_gold)}" + (f"; median latency={row.med_ms} ms" if j else ""), origin+f"; docs/EVALUATION.md:{ln} §7 table (rounded)")
        ax.text(group, -.40, label, ha="center", va="top", fontsize=20, weight="bold", transform=ax.get_xaxis_transform())
    ax.set_xticks([]); ax.set_ylabel("Hit@5", labelpad=16)
    foot(fig, "results/partB_summary.csv (semantic); results/partC_summary.csv (reranker / RRF); EVALUATION.md §7", t,
         "Latency labels are medians. RRF uses equal weights with no candidate floor, matching the narrative table.")
    return fig


def f5(d, t):
    runs = d[0]
    line = next(x for x in (ROOT / "docs/EVALUATION.md").read_text().splitlines() if x.startswith("| List-all ladder"))
    sizes = list(map(int, re.findall(r"\d+", line.split("|")[1])))
    assert len(sizes) == 5
    ladder = runs[runs.category == "list_all"].groupby(["setup", "question_id"]).list_recall.mean().unstack(0) * 100
    assert len(ladder) == len(sizes)
    fig = canvas("list_ladder", "Extracted list recall by required list size · n=5 final-run questions (5, 20, 27, 60 and 93 required items)", t)
    for panel, arms in enumerate([["G1", "G2", "G9"], ["D4", "D1"]]):
        ax = axes(fig, [.095+panel*.47, .24, .335, .51], t)
        ax.set_xlim(0, 143); ax.set_ylim(-5, 117); ax.set_xticks(sizes); ax.set_yticks([0, 25, 50, 75, 100]); percent(ax)
        ax.tick_params(axis="x", labelrotation=45, labelsize=15)
        ax.set_xlabel("Required list size", labelpad=15)
        ax.text(0, 1.07, "Agent mode" if panel==0 else "Default mode", transform=ax.transAxes, fontsize=20, weight="bold")
        if panel == 0: ax.set_ylabel("List recall", labelpad=12)
        for j, arm in enumerate(arms):
            y = ladder[arm].to_numpy(); color = t["colors"][{"G1": 0, "G2": 1, "G9": 2, "D4": 0, "D1": 2}[arm]]
            ln, cells = table_lookup("docs/FINAL_REPORT.md", "## 4. List Ladder (Recall / Precision by Rung)", f"**{arm}**")
            expected = [float(c.split("%", 1)[0]) for c in cells[1:]]
            np.testing.assert_allclose(y, expected, atol=.051, rtol=0)
            ax.plot(sizes, y, "o-", color=color)
            target = {"G1": 108, "G2": 87, "G9": 25, "D4": 25, "D1": 3}[arm]
            label = LABELS[arm].replace("Hydrogen agent · Gemini", "Hydrogen").replace("Gemini 3.8 Flash agent", "3.8 Flash").replace("Gemma 26B agent · 131k", "Gemma 26B\n131k").replace(" default", "")
            leader(ax, (sizes[-1], y[-1]), (99, target), f"{label}\n{y[-1]:.1f}%", t)
            for size, qid, value in zip(sizes, ladder.index, y):
                record("F5", f"{arm}, required list={size}", f"recall={value:.6f}%", f"results/runs.csv setup={arm}, question_id={qid}, mean list_recall across passes; docs/FINAL_REPORT.md:{ln} §4; required sizes: docs/EVALUATION.md §3 Two question sets", False)
    foot(fig, "results/runs.csv (list_recall); EVALUATION.md §3 (required sizes); FINAL_REPORT.md §4", t,
         "Sizes 27 and 93 are the actual required counts; telemetry’s legacy rung labels are 30 and 100.")
    return fig


def f6(d, t):
    runs = d[0]; arms = ["D1", "D4", "D5", "G1", "G2", "G9"]
    perq = runs.groupby(["setup", "category", "question_id"]).score.mean()
    data = perq.groupby(["category", "setup"]).mean().unstack("setup").loc[list(GROUPS), arms] * 100
    counts = runs.groupby("category").question_id.nunique()
    # Confirm the finding for the six setups shown, before creating the figure.
    for group, values in data.iterrows():
        vertex_agent = values[["G1", "G2"]].max()
        other_setup = values[["D1", "D4", "D5", "G9"]].max()
        assert (vertex_agent >= other_setup - 1e-6) if group != "metadata_oot" else (vertex_agent < other_setup)

    for key, label in GROUPS.items():
        ln, cells = table_lookup("docs/EVALUATION.md", "### Score by question group", label)
        expected = np.array([float(x.strip("%")) for x in cells[1:]])
        np.testing.assert_allclose(data.loc[key].to_numpy(), expected, atol=.51, rtol=0)
        for arm, value in data.loc[key].items():
            record("F6", f"{label}, {arm}", f"score={value:.6f}%; n={counts[key]} questions", f"results/runs.csv corrected per-question scores; results/per_run_telemetry.csv category join; docs/EVALUATION.md:{ln} Score by question group (whole-percent display)")
    fig = canvas("group_heatmap", "Mean key-fact score · n=33 final-run questions across nine groups; each row names its question count", t)
    ax = axes(fig, [.26, .22, .66, .56], t, None)
    cmap = LinearSegmentedColormap.from_list("evidence_blue", t["ramp"])
    ax.imshow(data, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    column_labels = ["Gemma 26B\ndefault", "Hydrogen\ndefault", "3.8 Flash\ndefault", "Hydrogen\nagent", "3.8 Flash\nagent", "Gemma 26B\nagent · 131k"]
    ax.set_xticks(range(6), column_labels); ax.tick_params(axis="x", pad=14, labelsize=14)
    ax.set_yticks(range(9), [f"{GROUPS[k]}  (n={counts[k]})" for k in GROUPS]); ax.tick_params(axis="y", pad=12, labelsize=15)
    for y in range(9):
        for x in range(6):
            val = data.iloc[y,x]
            # White/near-black text selected by relative luminance of the cell.
            rgb = cmap(val/100)[:3]
            linear = [v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in rgb]
            lum = sum(a*b for a,b in zip(linear, [.2126,.7152,.0722]))
            color = "#191919" if (lum+.05)/(.0091+.05) >= 4.5 else "#efefef"
            ax.text(x,y,f"{val:.0f}%",ha="center",va="center",fontsize=17,color=color)
    foot(fig, "results/runs.csv (corrected); results/per_run_telemetry.csv; EVALUATION.md §5, question-group table", t,
         "Blue intensity encodes score; every cell is labeled. Higher scores are darker in light mode and brighter in dark mode.")
    return fig


def f7(d, t):
    data = pd.read_csv(ROOT / "results/turn_ladder.csv")
    caps = data.point.str.extract(r"(\d+)")[0].astype(int).to_numpy()
    fig = canvas("turn_ladder", "Hydrogen agent · same n=7 list and inventory questions at each cap · key-fact score and mean USD/question", t)
    ax = axes(fig, [.10, .24, .32, .51], t)
    costax = axes(fig, [.56, .24, .37, .51], t)
    for a in [ax, costax]:
        a.set_xlim(2, 45); a.set_xticks(caps); a.set_xlabel("Turn cap",labelpad=15)
    score = data.mean_kf.to_numpy()*100
    ax.plot(caps,score,"o-",color=t["colors"][0]); ax.set_ylim(0,110); ax.set_yticks([0,25,50,75,100]); percent(ax); ax.set_ylabel("Key-fact score",labelpad=12)
    for x,y in zip(caps,score): ax.text(x,y+5,f"{y:.1f}%",ha="center",fontsize=18)
    for j,(col,label) in enumerate([("mean_cost_cached","Cached"),("mean_cost_no_disc","Uncached")]):
        vals=data[col].to_numpy();costax.plot(caps,vals,"o-",color=t["colors"][j])
        for x,y in zip(caps,vals): costax.text(x,y+(.15 if j else -.28),f"${y:.2f}",ha="center",fontsize=16)
        costax.text(caps[-1]-2, vals[-1]+.5, label, ha="right",fontsize=18)
    costax.set_ylim(0,5.6);costax.set_yticks([0,1,2,3,4,5], ["$0","$1","$2","$3","$4","$5"]);costax.set_ylabel("Mean cost per question",labelpad=12)
    for row,cap in zip(data.itertuples(),caps):
        record("F7",f"cap={cap}",f"score={row.mean_kf*100:.4f}%; cached=${row.mean_cost_cached}; uncached=${row.mean_cost_no_disc}; n={row.n_qs}","results/turn_ladder.csv; docs/EVALUATION.md §5 Turn ladder (rounded)")
    foot(fig,"results/turn_ladder.csv; EVALUATION.md §5, Turn ladder",t,
         "The 20-turn point is restricted to the same seven questions; it is not the 33-question headline score.")
    return fig


def f8(d,t):
    data=d[7]
    fig=canvas("agent_behavior","Agent turns with 2+ tool calls · denominator: all agent turns in completed final-run traces",t)
    ax=axes(fig,[.33,.22,.56,.56],t,"x")
    for i,(arm,row) in enumerate(data.iterrows()):
        y=len(data)-1-i
        ax.barh(y,row.multi_call_pct,height=.22,color=t["colors"][0])
        ax.text(row.multi_call_pct+1.6,y,f"{row.multi_call_pct:g}%",va="center",fontsize=18)
        record("F8",LABELS[arm],f"turns with 2+ calls={row.multi_call_pct}%; denominator=all agent turns",row.source)
    ax.set_yticks(range(len(data)),[LABELS[a] for a in data.index][::-1]);ax.set_ylim(-.65,len(data)-.35);ax.set_xlim(0,110);ax.set_xticks([0,25,50,75,100]);percent(ax,"x")
    ax.set_xlabel("Share of agent turns with 2+ tool calls",labelpad=16)
    foot(fig,"results/figure_data/agent_behavior.csv ← EVALUATION.md §6, tool-call trace table",t,
         "All seven setups published in the trace table are shown. Absolute turn counts are not published; no question count is substituted.")
    return fig


BUILDERS=[f1,f2,f3,f4,f5,f6,f7,f8]


def report():
    lines=["# Figure report", "", "## Oracle audit (completed before documentation edits)", "",
           "All five oracle results use the same v1 q01–q37 set: n=37 questions, two passes / 74 runs per model. No oracle score is plotted or compared with a final-run score.", "",
           "| Model | Oracle key-fact score | Set / n / runs | Source |", "| --- | --- | --- | --- |",
           "| Gemma 4B | 91.8% | v1 q01–q37 / 37 / 74 | docs/FINAL_REPORT.md §8; eval/harness/run_step6_final.py run_oracle_for_model |",
           "| Gemma 2B | 85.5% | v1 q01–q37 / 37 / 74 | docs/FINAL_REPORT.md §8; eval/harness/run_step6_final.py run_oracle_for_model |",
           "| Gemma 26B | 92.0% | v1 q01–q37 / 37 / 74 | docs/FINAL_REPORT.md §8; docs/history/round2_followup_report.md Part D / D.5 |",
           "| Carbon | 98.0% | v1 q01–q37 / 37 / 74 | docs/FINAL_REPORT.md §8; docs/history/round2_followup_report.md Part D / D.5 |",
           "| Neon | 97.5% | v1 q01–q37 / 37 / 74 | docs/FINAL_REPORT.md §8; docs/history/round2_followup_report.md Part D / D.5 |", "",
           "Round 2 supplied-context completeness has caveats for q33 and q36; see its Part D.5. The shared set supports within-v1 comparisons only.","", "## Figures", ""]
    for i,(name,finding) in enumerate(FINDINGS.items(),1): lines.append(f"- F{i} `{name}`: {finding}")
    lines += ["", "## Values", "", "Y means the displayed value agrees with EVALUATION.md at its published precision. N means it is not individually tabulated there; every N below is a per-question F5 recall checked against FINAL_REPORT.md §4 and the public telemetry. Source CSV values retain their precision in the marks. Axis ticks and layout coordinates are presentation choices, not observations.", "",
              "| Figure | Each plotted value / setup | Value | Source file + section/line | Matches EVALUATION.md (Y/N) |", "| --- | --- | --- | --- | --- |"]
    for row in AUDIT:
        lines.append("| "+" | ".join(str(v).replace("|","/").replace("\n"," ") for v in row)+" |")
    lines += ["", "## Corrections and statistical handling", "",
              "- `results/runs.csv` is copied in memory; v2_33 scores are set to 1.00 for G1:p2, G2:p2 and G5:p1. G3:p1:v2_05 is excluded before score and cost aggregation. Raw CSVs are unchanged.",
              "- Scores first average passes within each question. The corrected score means match EVALUATION.md. Published post-correction intervals are extracted verbatim from FINAL_REPORT.md, checked against EVALUATION.md where printed, and materialized in results/figure_data/. They are not re-estimated from rounded telemetry.",
              "- Neon’s cached cost is $1.336559/question (rounds to EVALUATION.md’s $1.34) after excluding the failed run; the old aggregate CSV’s $1.425 is not used.",
              "- F2 uses the published paired difference intervals, never differences of unpaired interval endpoints. Gemma uses G6 (32k), matching the published paired comparison.",
              "- F4 uses partB semantic and partC shipped reranker / equal-weight RRF, no candidate floor, matching EVALUATION.md §7. Semantic latency is intentionally not plotted because the summary med_ms is shared across search methods.",
              "- F5 uses actual required sizes 5, 20, 27, 60, 93 from EVALUATION.md rather than legacy nominal rungs 5, 20, 30, 60, 100. Recalls average passes per question.",
              "- F6 uses all nine question groups and the six requested setups; row counts are unique questions, not runs.",
              "- F7 restricts every cap, including 20 turns, to the same seven questions.",
              "- F3 uses the published 16-question evidence-retrieval denominator only. F8 uses all agent turns only; absolute turn counts are not available in the aggregate trace table.", "",
              "## Replaced or skipped", "",
              "- Original F3 score/retrieval scatter: unavailable gold-question membership and per-question retrieval data (analysis/trace/README.md). Oracle fallback rejected because v1 and v2 denominators differ; replaced with the user-requested evidence bars.",
              "- Original F8 scatter: replaced with multi-call bars at the user’s request to keep different question sets separate. F8 includes exactly the seven published trace-table setups; G6 and G8 have no row in that table.",
              "- No oracle figure. No requested final figure is skipped.", "", "## Documentation edits", ""]
    lines += [f"- {edit}" for edit in EDITS]
    lines += ["", "## Validation", "", "Automated: input joins, unique run IDs, exact correction membership, per-setup denominators, corrected headline means and costs, published paired deltas, heatmap agreement, source-derived tables, 1600×900 exports, SVG path fonts and deterministic SVG output. Visual review and repository checks are appended after inspection.", ""]
    (ROOT/"figures-report.md").write_text("\n".join(lines))


def social_card(d, t):
    """Dedicated share card; assertions tie its rounded statistics to repo data."""
    evaluation = (ROOT / "docs/EVALUATION.md").read_text()
    assert "97 to 99%" in evaluation and "about $0.60" in evaluation and "63%" in evaluation
    assert "674" in evaluation
    semantic = pd.read_csv(ROOT / "results/partB_summary.csv")
    semantic = semantic[(semantic.run == "partB_gemini") & (semantic.method == "semantic")]["hit@5"].iloc[0]
    shipped = pd.read_csv(ROOT / "results/partC_summary.csv").set_index("run").loc["gem_rerank_ettin_f0", "hit@5"]
    assert abs((shipped-semantic)*100 - (-11.7)) < .051
    # EVALUATION §7 prints the same Hit@5 values to three decimals.
    assert "0.444" in evaluation and "0.327" in evaluation
    headline_line = next(line for line in evaluation.splitlines() if line.startswith("| Best configuration found"))
    low, high = map(int, re.search(r"(\d+) to (\d+)%", headline_line).groups())
    cost = float(re.search(r"about \$(\d+\.\d+)", headline_line)[1])
    cached_line = next(line for line in evaluation.splitlines() if line.startswith("| Agent cost is a software problem"))
    savings = int(re.search(r"about (\d+)%", cached_line)[1])
    n_runs = len(pd.read_csv(ROOT / "results/runs.csv"))
    card = snapshot("social_preview", [
        dict(metric="evaluation_runs", value=n_runs, source="docs/EVALUATION.md §5; results/runs.csv row count"),
        dict(metric="hydrogen_score_low_pct", value=low, source="docs/EVALUATION.md At a glance, Best configuration found"),
        dict(metric="hydrogen_score_high_pct", value=high, source="docs/EVALUATION.md At a glance, Best configuration found"),
        dict(metric="hydrogen_cost_usd", value=cost, source="docs/EVALUATION.md At a glance, Best configuration found"),
        dict(metric="shipped_reranker_delta_pts", value=round((shipped-semantic)*100, 1), source="docs/EVALUATION.md §7 table; results/partB_summary.csv semantic; results/partC_summary.csv gem_rerank_ettin_f0"),
        dict(metric="cached_cost_reduction_pct", value=savings, source="docs/EVALUATION.md At a glance, Agent cost is a software problem"),
    ], "docs/EVALUATION.md, At a glance and §§5, 7, 8; cited repository CSVs").set_index("metric").value
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=t["bg"])
    fig.text(.055, .88, "What actually moves RAG quality", fontsize=32, weight="bold")
    fig.text(.055, .76, "674-run evaluation of Deployable Knowledge:\nlocal vs Vertex AI, single-search vs agent", fontsize=20, color=t["secondary"], linespacing=1.5)
    stats = [(f"{card.hydrogen_score_low_pct:g} to {card.hydrogen_score_high_pct:g}%", f"Hydrogen agent at about\n${card.hydrogen_cost_usd:.2f} per question"),
             (f"{card.shipped_reranker_delta_pts:g} pts", "Hit@5 lost to the shipped\nreranker (Gemini)"),
             (f"{card.cached_cost_reduction_pct:g}%", "agent cost cut by fixing\nprompt caching")]
    for i, (number, label) in enumerate(stats):
        x = .055 + i*.315
        fig.text(x, .43, number, fontsize=36, weight="bold", color=t["fg"])
        fig.text(x, .29, label, fontsize=17, color=t["fg"], linespacing=1.5)
    fig.text(.055, .08, "Source: docs/EVALUATION.md, final results, search bench and caching fix", fontsize=12, color=t["secondary"])
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theme",choices=["light","dark","both"],default="both")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    d=load_data()
    for theme in (["light","dark"] if args.theme=="both" else [args.theme]):
        t=style(theme)
        for (name,_),builder in zip(FINDINGS.items(),BUILDERS):
            before=len(AUDIT)
            fig=builder(d,t)
            if theme=="dark" and args.theme=="both": del AUDIT[before:]
            svg = OUT/f"{name}-{theme}.svg"
            fig.savefig(svg,metadata={"Date":None,"Creator":"Repository figure generator"})
            # Matplotlib leaves trailing spaces inside path attributes; newlines
            # still separate coordinates after normalization.
            svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
            fig.savefig(OUT/f"{name}-{theme}.png",dpi=100,metadata={"Software":"Repository figure generator"})
            if name=="cost_vs_quality" and theme=="light":
                preview = social_card(d, t)
                preview.savefig(OUT/"social-preview.png", dpi=100,
                                metadata={"Software": "Repository figure generator"})
                plt.close(preview)
            plt.close(fig)
            print(f"Rendered {name}-{theme}")
    report()
    print("Wrote figures-report.md (leave uncommitted).")


if __name__=="__main__": main()
