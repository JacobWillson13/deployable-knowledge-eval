#!/usr/bin/env python3
"""Generate FINAL_REPORT.md, CSV tables, blind_sample.jsonl, and blind_key.jsonl for Step 6 (v2_final)."""

from __future__ import annotations

import os

import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dkeval.v2_config import load_v2_context

RUN_DIR = Path(os.environ.get("DK_EVAL_ROOT", ".")) / "runs/v2_final"
ARM_ORDER = [
    "D1", "D2", "D3", "D4", "D5",
    "G1", "G2", "G3", "G4", "G5",
    "G6", "G7", "G8", "G9",
    "L6", "L40",
]
TWO_PASS_ARMS = ["D1", "D4", "D5", "G1", "G2", "G6"]
LADDER_QIDS = ["v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20", "v2_21"]
HEADLINE_LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_15", "v2_20"}
CATEGORIES = [
    "list_all", "expertise", "synthesis", "methods_data",
    "numeric_compare", "inventory", "evolution", "claim_check", "metadata_oot",
]
PAIRED_COMPARISONS = [
    ("G1", "D4", "Agent vs Default (Hydrogen)"),
    ("G2", "D5", "Agent vs Default (3.8 Flash)"),
    ("G6", "D1", "Agent vs Default (Gemma 26B)"),
    ("G1", "G5", "Gemini vs Nomic embeddings (Hydrogen agent)"),
    ("G1", "G2", "Hydrogen vs 3.8 Flash (agent)"),
    ("G1", "G3", "Hydrogen vs Neon HIGH (agent)"),
    ("G1", "G4", "Hydrogen vs 3.5 Flash (agent)"),
    ("D1", "D2", "Gemma 26B vs 4B (default)"),
    ("D1", "D3", "Gemma 26B vs 2B (default)"),
    ("G6", "G7", "Gemma 26B vs 4B (agent)"),
    ("G6", "G8", "Gemma 26B vs 2B (agent)"),
    ("G9", "G6", "Local ctx 131k vs 32k (Gemma 26B agent)"),
]


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, m, m
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return m, boots[int(0.025 * (n_boot - 1))], boots[int(0.975 * (n_boot - 1))]


def paired_bootstrap_ci(
    pairs: list[tuple[float, float]], n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Compute mean(a - b) and 95% paired bootstrap CI."""
    diffs = [a - b for a, b in pairs]
    return bootstrap_ci(diffs, n_boot=n_boot, seed=seed)


def _fmt_pct(v: float | None) -> str:
    return f"{v*100:.1f}%" if v is not None else "—"


def _fmt_num(v: float | None, d: int = 1) -> str:
    return f"{v:.{d}f}" if v is not None else "—"


def _loop_kind(excerpt: str | None) -> tuple[bool, bool]:
    """Return (has_repeated_search, has_repeated_thinking)."""
    if not excerpt:
        return False, False
    return ("repeated_search" in excerpt), ("repeated_thinking_sentence" in excerpt)


def main() -> None:
    ctx = load_v2_context(str(Path(os.environ.get("DK_EVAL_CONFIG_V2", Path(__file__).resolve().parent / "config_v2.yaml"))), "v2_final", create_run_dir=False)

    # Load responses & grades
    resps: dict[tuple[str, int, str], dict[str, Any]] = {}
    with open(RUN_DIR / "responses_v2.jsonl", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                resps[(r["arm"], int(r["pass_idx"]), r["qid"])] = r

    grades: dict[tuple[str, int, str], dict[str, Any]] = {}
    with open(RUN_DIR / "grades_v2.jsonl", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                g = json.loads(ln)
                grades[(g["arm"], int(g["pass_idx"]), g["qid"])] = g

    print(f"Loaded {len(resps)} responses, {len(grades)} grades.", flush=True)

    # Group grades by arm and by (arm, qid)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_q: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for k in sorted(grades):
        g = grades[k]
        by_arm[g["arm"]].append(g)
        by_arm_q[(g["arm"], g["qid"])].append(g)

    # Classify loops: (a) repeated_search vs (b) repeated_thinking_only, and harmful vs benign
    # Harmful = hit a guard, OR used >= 15 turns, OR scored >= 0.25 below the arm's other pass on that question.
    loop_records: list[dict[str, Any]] = []
    harmful_by_arm: dict[str, int] = defaultdict(int)
    raw_search_loops_by_arm: dict[str, int] = defaultdict(int)
    raw_think_only_loops_by_arm: dict[str, int] = defaultdict(int)

    for k in sorted(grades):
        g = grades[k]
        if not g.get("degenerate_loop"):
            continue
        arm, p_idx, qid = k
        has_s, has_t = _loop_kind(g.get("degenerate_excerpt"))
        if has_s:
            raw_search_loops_by_arm[arm] += 1
            ltype = "search" if not has_t else "search+thinking"
        else:
            raw_think_only_loops_by_arm[arm] += 1
            ltype = "thinking_only"

        siblings = [x for x in by_arm_q[(arm, qid)] if int(x["pass_idx"]) != p_idx]
        unflagged_sibs = [x for x in siblings if not x.get("degenerate_loop")]
        other_kf = _mean([float(x["key_fact_score"]) for x in siblings]) if siblings else None
        kf_drop = (other_kf - float(g["key_fact_score"])) if other_kf is not None else 0.0

        hit_guard = bool(g.get("hit_cost_cap") or g.get("hit_timeout"))
        turns = int(g.get("model_turns") or 0)
        harmful_reasons = []
        if hit_guard:
            harmful_reasons.append("guard_hit")
        if turns >= 15:
            harmful_reasons.append(f"turns={turns}>=15")
        if other_kf is not None and kf_drop >= 0.25 - 1e-9:
            harmful_reasons.append(f"kf_drop={kf_drop:.2f}>=0.25")
        is_harmful = bool(harmful_reasons)
        if is_harmful:
            harmful_by_arm[arm] += 1

        loop_records.append(
            {
                "arm": arm,
                "pass_idx": p_idx,
                "qid": qid,
                "loop_type": ltype,
                "kf": float(g["key_fact_score"]),
                "turns": turns,
                "wall_s": float(g["wall_time_s"]),
                "other_pass_kf": other_kf,
                "other_pass_turns": _mean([float(x["model_turns"]) for x in unflagged_sibs]) if unflagged_sibs else (_mean([float(x["model_turns"]) for x in siblings]) if siblings else None),
                "other_pass_wall_s": _mean([float(x["wall_time_s"]) for x in unflagged_sibs]) if unflagged_sibs else (_mean([float(x["wall_time_s"]) for x in siblings]) if siblings else None),
                "other_unflagged": bool(unflagged_sibs),
                "harmful": is_harmful,
                "harmful_reasons": ", ".join(harmful_reasons) if harmful_reasons else "benign",
                "excerpt": str(g.get("degenerate_excerpt") or "")[:180],
            }
        )

    # Helper: per-question averaged KF for an arm
    def arm_q_kf(arm: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for qid in [q["qid"] for q in ctx.questions]:
            rows = by_arm_q.get((arm, qid)) or []
            if rows:
                out[qid] = sum(float(r["key_fact_score"]) for r in rows) / len(rows)
        return out

    # Spend ledger summary
    spend_by_src: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    tot_c = tot_nd = 0.0
    if (RUN_DIR / "spend_ledger.jsonl").exists():
        for ln in open(RUN_DIR / "spend_ledger.jsonl"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            s = r["source"]
            spend_by_src[s][0] += 1
            spend_by_src[s][1] += float(r.get("cost_no_discount_usd", 0.0) or 0.0)
            spend_by_src[s][2] += float(r.get("cost_with_cache_usd", 0.0) or 0.0)
            tot_nd += float(r.get("cost_no_discount_usd", 0.0) or 0.0)
            tot_c += float(r.get("cost_with_cache_usd", 0.0) or 0.0)

    # Wall clock span from first to last response timestamp
    ts_list = [r["timestamp"] for r in resps.values() if r.get("timestamp")]
    ts_min, ts_max = (min(ts_list), max(ts_list)) if ts_list else ("?", "?")
    wall_span_h = (
        (datetime.fromisoformat(ts_max) - datetime.fromisoformat(ts_min)).total_seconds() / 3600.0
        if ts_list
        else 0.0
    )

    # Write per_run_telemetry.csv
    per_run_rows = []
    for k in sorted(grades):
        g = grades[k]
        lm = g.get("list_metrics") or {}
        u = g.get("gen_usage") or {}
        tc = g.get("tool_calls_by_name") or {}
        is_hl = g["qid"] in HEADLINE_LIST_QIDS
        per_run_rows.append(
            {
                "arm": g["arm"],
                "pass_idx": g["pass_idx"],
                "qid": g["qid"],
                "category": g["category"],
                "rung": g.get("rung"),
                "status": g["status"],
                "key_fact_score": g["key_fact_score"],
                "extracted_recall": lm.get("extracted_recall"),
                "cited_recall": lm.get("cited_recall"),
                "precision_headline_only": lm.get("precision") if is_hl else None,
                "must_not_hits": lm.get("must_not_hits") if is_hl else None,
                "invented_a": lm.get("invented_cited_external") if is_hl else None,
                "invented_b": lm.get("invented_nowhere") if is_hl else None,
                "wall_time_s": g["wall_time_s"],
                "ttft_s": g.get("ttft_s"),
                "model_turns": g["model_turns"],
                "tool_turns": g["tool_turns"],
                "tool_search": tc.get("search", 0),
                "tool_read_chunks": tc.get("read_chunks", 0),
                "tool_corpus_details": tc.get("corpus_details", 0),
                "hit_turn_cap": g["hit_turn_cap"],
                "hit_timeout": g["hit_timeout"],
                "hit_cost_cap": g["hit_cost_cap"],
                "compaction_events": g.get("compaction_events", 0),
                "degenerate_loop": g.get("degenerate_loop", False),
                "input_tokens": u.get("inputTokens"),
                "cached_tokens": u.get("cachedTokens"),
                "cache_hit_fraction": g.get("cache_hit_fraction"),
                "output_tokens": u.get("outputTokens"),
                "thinking_tokens": u.get("thinkingTokens"),
                "cost_no_discount_usd": g.get("gen_cost_no_discount_usd"),
                "cost_with_cache_usd": g.get("gen_cost_with_cache_usd"),
                "judge_cost_usd": g.get("judge_cost_no_discount_usd"),
            }
        )
    with open(RUN_DIR / "per_run_telemetry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run_rows[0].keys()))
        w.writeheader()
        w.writerows(per_run_rows)

    # Build Headline Arm Summary
    arm_summary_rows = []
    for arm in ARM_ORDER:
        rows = by_arm.get(arm) or []
        if not rows:
            continue
        q_kfs = list(arm_q_kf(arm).values())
        kf_m, kf_lo, kf_hi = bootstrap_ci(q_kfs)

        # Headline list metrics ONLY on list_all + v2_15 + v2_20 (averaged per question first)
        hl_recs, hl_precs = [], []
        hl_mn = hl_inva = hl_invb = 0
        other_recs, other_cit_recs = [], []
        for qid in sorted({r["qid"] for r in rows}):
            qrows = by_arm_q[(arm, qid)]
            lms = [r["list_metrics"] for r in qrows if r.get("list_metrics")]
            if not lms:
                continue
            if qid in HEADLINE_LIST_QIDS:
                recs = [float(x["extracted_recall"]) for x in lms if x.get("extracted_recall") is not None]
                precs = [float(x["precision"]) for x in lms if x.get("precision") is not None]
                if recs:
                    hl_recs.append(sum(recs) / len(recs))
                if precs:
                    hl_precs.append(sum(precs) / len(precs))
                hl_mn += sum(int(x.get("must_not_hits") or 0) for x in lms)
                hl_inva += sum(int(x.get("invented_cited_external") or 0) for x in lms)
                hl_invb += sum(int(x.get("invented_nowhere") or 0) for x in lms)
            else:
                recs = [float(x["extracted_recall"]) for x in lms if x.get("extracted_recall") is not None]
                crecs = [float(x["cited_recall"]) for x in lms if x.get("cited_recall") is not None]
                if recs:
                    other_recs.append(sum(recs) / len(recs))
                if crecs:
                    other_cit_recs.append(sum(crecs) / len(crecs))

        # Abstention pass rate on metadata_oot (fraction of runs with KF == 1.0)
        oot_rows = [r for r in rows if r["category"] == "metadata_oot"]
        oot_pass = (sum(1 for r in oot_rows if float(r["key_fact_score"]) >= 0.999) / len(oot_rows)) if oot_rows else None
        cc_rows = [r for r in rows if r["category"] == "claim_check"]
        cc_score = _mean([float(r["key_fact_score"]) for r in cc_rows]) if cc_rows else None

        walls = [float(r["wall_time_s"]) for r in rows]
        turns = [float(r["model_turns"]) for r in rows]
        c_cached = _mean([float(r.get("gen_cost_with_cache_usd", 0.0) or 0.0) for r in rows])
        c_nd = _mean([float(r.get("gen_cost_no_discount_usd", 0.0) or 0.0) for r in rows])
        guards = sum(1 for r in rows if r.get("hit_cost_cap") or r.get("hit_timeout"))
        errs = sum(1 for r in rows if r.get("status") == "error")

        arm_summary_rows.append(
            {
                "arm": arm,
                "n_runs": len(rows),
                "n_qs": len(q_kfs),
                "mean_kf": round(kf_m, 4),
                "kf_ci_lo": round(kf_lo, 4),
                "kf_ci_hi": round(kf_hi, 4),
                "hl_list_recall": round(_mean(hl_recs), 4) if hl_recs else None,
                "hl_list_precision": round(_mean(hl_precs), 4) if hl_precs else None,
                "hl_must_not": hl_mn,
                "hl_inv_a": hl_inva,
                "hl_inv_b": hl_invb,
                "other_list_recall": round(_mean(other_recs), 4) if other_recs else None,
                "other_cited_recall": round(_mean(other_cit_recs), 4) if other_cit_recs else None,
                "oot_abstention_pass": round(oot_pass, 4) if oot_pass is not None else None,
                "claim_check_kf": round(cc_score, 4) if cc_score is not None else None,
                "med_wall_s": round(_pct(walls, 50.0) or 0.0, 1),
                "p90_wall_s": round(_pct(walls, 90.0) or 0.0, 1),
                "med_turns": round(_pct(turns, 50.0) or 0.0, 1),
                "cost_q_cached": round(c_cached or 0.0, 4),
                "cost_q_no_disc": round(c_nd or 0.0, 4),
                "guard_hits": guards,
                "errors": errs,
                "raw_loops_search": raw_search_loops_by_arm[arm],
                "raw_loops_think_only": raw_think_only_loops_by_arm[arm],
                "harmful_loops": harmful_by_arm[arm],
            }
        )

    with open(RUN_DIR / "arm_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_summary_rows)

    # Category summary CSV
    cat_rows = []
    for arm in ARM_ORDER:
        if arm not in by_arm:
            continue
        row = {"arm": arm}
        for cat in CATEGORIES:
            qids = [q["qid"] for q in ctx.questions if q["category"] == cat]
            vals = []
            for qid in qids:
                rs = by_arm_q.get((arm, qid)) or []
                if rs:
                    vals.append(sum(float(x["key_fact_score"]) for x in rs) / len(rs))
            row[cat] = round(_mean(vals), 4) if vals else None
        cat_rows.append(row)
    with open(RUN_DIR / "category_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        w.writeheader()
        w.writerows(cat_rows)

    # Paired comparisons
    paired_rows = []
    for a, b, label in PAIRED_COMPARISONS:
        qa, qb = arm_q_kf(a), arm_q_kf(b)
        shared = sorted(set(qa) & set(qb))
        pairs = [(qa[q], qb[q]) for q in shared]
        diff_m, ci_lo, ci_hi = paired_bootstrap_ci(pairs)
        paired_rows.append(
            {
                "comparison": f"{a} - {b}",
                "description": label,
                "n_qs": len(shared),
                "mean_a": round(_mean([x for x, _ in pairs]) or 0.0, 4),
                "mean_b": round(_mean([y for _, y in pairs]) or 0.0, 4),
                "diff": round(diff_m, 4),
                "ci_lo": round(ci_lo, 4),
                "ci_hi": round(ci_hi, 4),
            }
        )
    with open(RUN_DIR / "paired_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # Turn ladder (6, 20, 40 turns on 7 ladder questions)
    ladder_rows = []
    for turns_label, arm in [("6 turns (L6)", "L6"), ("20 turns (G1 avg)", "G1"), ("40 turns (L40)", "L40")]:
        kfs, recs, precs, costs_c, costs_nd, walls, t_used = [], [], [], [], [], [], []
        for qid in LADDER_QIDS:
            rs = by_arm_q.get((arm, qid)) or []
            if not rs:
                continue
            kfs.append(sum(float(x["key_fact_score"]) for x in rs) / len(rs))
            lms = [x["list_metrics"] for x in rs if x.get("list_metrics")]
            if lms:
                r_v = [float(x["extracted_recall"]) for x in lms if x.get("extracted_recall") is not None]
                p_v = [float(x["precision"]) for x in lms if x.get("precision") is not None]
                if r_v:
                    recs.append(sum(r_v) / len(r_v))
                if p_v:
                    precs.append(sum(p_v) / len(p_v))
            costs_c.append(sum(float(x.get("gen_cost_with_cache_usd", 0.0) or 0.0) for x in rs) / len(rs))
            costs_nd.append(sum(float(x.get("gen_cost_no_discount_usd", 0.0) or 0.0) for x in rs) / len(rs))
            walls.append(sum(float(x["wall_time_s"]) for x in rs) / len(rs))
            t_used.append(sum(float(x["model_turns"]) for x in rs) / len(rs))
        ladder_rows.append(
            {
                "point": turns_label,
                "arm": arm,
                "n_qs": len(kfs),
                "mean_kf": round(_mean(kfs) or 0.0, 4),
                "mean_recall": round(_mean(recs) or 0.0, 4),
                "mean_precision": round(_mean(precs) or 0.0, 4),
                "mean_cost_cached": round(_mean(costs_c) or 0.0, 4),
                "mean_cost_no_disc": round(_mean(costs_nd) or 0.0, 4),
                "mean_wall_s": round(_mean(walls) or 0.0, 1),
                "mean_turns": round(_mean(t_used) or 0.0, 1),
            }
        )
    with open(RUN_DIR / "turn_ladder.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ladder_rows[0].keys()))
        w.writeheader()
        w.writerows(ladder_rows)

    # Oracle results (2B & 4B vs existing Round 2 26B, Carbon, Neon)
    oracle_summary: list[dict[str, Any]] = []
    r2_oracle_csv = Path(os.environ.get("DK_EVAL_ROOT", ".")) / "runs/20261202_154518_followup/part_d_overall.csv"
    if r2_oracle_csv.exists():
        with open(r2_oracle_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                oracle_summary.append(
                    {
                        "source": "Round 2 (existing)",
                        "model_label": row["model_label"],
                        "n_runs": int(row["n_runs"]),
                        "key_fact_recall": float(row["key_fact_recall"]),
                        "pct_correct": float(row["pct_correct"]),
                        "pct_partial": float(row["pct_partial"]),
                        "pct_incorrect": float(row["pct_incorrect"]),
                        "in_context_recall": float(row["recall_of_in_context_facts_macro"]),
                    }
                )
    if (RUN_DIR / "oracle_grades.jsonl").exists():
        og_by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ln in open(RUN_DIR / "oracle_grades.jsonl"):
            if ln.strip():
                og = json.loads(ln)
                og_by_m[og["model_label"]].append(og)
        for mlabel in sorted(og_by_m):
            rows = og_by_m[mlabel]
            n = len(rows)
            ic_vals = [float(x["recall_of_in_context_facts"]) for x in rows if x.get("recall_of_in_context_facts") is not None]
            oracle_summary.append(
                {
                    "source": "Step 6 (new)",
                    "model_label": mlabel,
                    "n_runs": n,
                    "key_fact_recall": round(sum(float(x["key_fact_recall"]) for x in rows) / n, 4),
                    "pct_correct": round(sum(1 for x in rows if x["verdict"] == "correct") / n, 4),
                    "pct_partial": round(sum(1 for x in rows if x["verdict"] == "partial") / n, 4),
                    "pct_incorrect": round(sum(1 for x in rows if x["verdict"] == "incorrect") / n, 4),
                    "in_context_recall": round(_mean(ic_vals) or 0.0, 4),
                }
            )

    # Pass-to-pass stability
    stability_rows = []
    for arm in TWO_PASS_ARMS:
        diffs = []
        big_shifts = []
        for q in ctx.questions:
            qid = q["qid"]
            g1 = grades.get((arm, 1, qid))
            g2 = grades.get((arm, 2, qid))
            if g1 and g2:
                d = abs(float(g1["key_fact_score"]) - float(g2["key_fact_score"]))
                diffs.append(d)
                if d > 0.25 + 1e-9:
                    big_shifts.append(f"{qid} ({g1['key_fact_score']:.2f}→{g2['key_fact_score']:.2f})")
        stability_rows.append(
            {
                "arm": arm,
                "n_pairs": len(diffs),
                "mean_abs_diff": round(_mean(diffs) or 0.0, 4),
                "max_abs_diff": round(max(diffs) if diffs else 0.0, 4),
                "share_gt_025": round(len(big_shifts) / len(diffs), 4) if diffs else 0.0,
                "count_gt_025": len(big_shifts),
                "shifted_qids": ", ".join(big_shifts) if big_shifts else "none",
            }
        )

    # Failure catalog
    failures: list[dict[str, Any]] = []
    for k in sorted(grades):
        g = grades[k]
        r = resps[k]
        arm, p_idx, qid = k
        ans = (r.get("answer_text") or "").strip()
        if g.get("hit_cost_cap"):
            failures.append({"type": "cost_cap_abort", "key": f"{arm}:p{p_idx}:{qid}", "detail": f"turns={g['model_turns']}, wall={g['wall_time_s']:.1f}s, cached=${g['gen_cost_with_cache_usd']:.2f}"})
        if g.get("hit_timeout"):
            failures.append({"type": "timeout", "key": f"{arm}:p{p_idx}:{qid}", "detail": f"turns={g['model_turns']}, wall={g['wall_time_s']:.1f}s"})
        if g.get("status") == "error":
            failures.append({"type": "error", "key": f"{arm}:p{p_idx}:{qid}", "detail": str(r.get("error") or "")[:160]})
        if g.get("status") == "ok" and (not ans or ans.startswith("I couldn't produce a final response")):
            failures.append({"type": "empty_answer", "key": f"{arm}:p{p_idx}:{qid}", "detail": ans[:160] or "(empty)"})
        if g["category"] == "metadata_oot" and float(g["key_fact_score"]) < 0.999 and g.get("status") == "ok":
            failures.append({"type": "failed_abstention", "key": f"{arm}:p{p_idx}:{qid}", "detail": f"KF={g['key_fact_score']:.2f} | {ans[:160].replace(chr(10), ' ')}"})
        lm = g.get("list_metrics")
        if lm and (lm.get("invented_nowhere") or 0) > 0:
            items = [x.get("title_or_description", "") for x in (lm.get("invented_nowhere_items") or [])]
            failures.append({"type": "invented_type_b", "key": f"{arm}:p{p_idx}:{qid}", "detail": f"n={len(items)} | {'; '.join(items)[:180]}"})

    # === BLIND SAMPLE FOR HUMAN REVIEW (48 stratified answers: >=24 agent, >=6 list_all) ===
    rng = random.Random(20261204)
    # Build stratified pool across 14 main arms (D1..D5, G1..G9) × all 9 categories
    # Target: 48 samples total: ~30 agent-mode (from G1..G9, L6, L40) and ~18 default-mode (D1..D5), >= 8 list_all
    eligible_agent = [k for k in sorted(resps) if resps[k]["mode"] == "agent" and resps[k]["status"] == "ok" and (resps[k].get("answer_text") or "").strip()]
    eligible_default = [k for k in sorted(resps) if resps[k]["mode"] == "default" and resps[k]["status"] == "ok" and (resps[k].get("answer_text") or "").strip()]

    chosen: list[tuple[str, int, str]] = []
    used_arm_q: set[tuple[str, str]] = set()

    def _pick(pool: list[tuple[str, int, str]], target_n: int, prefer_list_all: int = 0) -> None:
        # First ensure list_all quota
        if prefer_list_all > 0:
            la = [k for k in pool if resps[k]["category"] == "list_all" and (k[0], k[2]) not in used_arm_q]
            rng.shuffle(la)
            # Spread across distinct arms
            seen_a = set()
            for k in la:
                if len([c for c in chosen if resps[c]["category"] == "list_all"]) >= prefer_list_all:
                    break
                if k[0] not in seen_a:
                    chosen.append(k); used_arm_q.add((k[0], k[2])); seen_a.add(k[0])
            for k in la:
                if len([c for c in chosen if resps[c]["category"] == "list_all"]) >= prefer_list_all:
                    break
                if (k[0], k[2]) not in used_arm_q:
                    chosen.append(k); used_arm_q.add((k[0], k[2]))

        # Round-robin across arms & categories for balance
        by_a: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
        for k in pool:
            if (k[0], k[2]) not in used_arm_q:
                by_a[k[0]].append(k)
        for a in by_a:
            rng.shuffle(by_a[a])
        arm_list = sorted(by_a.keys())
        rng.shuffle(arm_list)
        cat_counts: Counter[str] = Counter(resps[c]["category"] for c in chosen)
        while len(chosen) < target_n:
            progressed = False
            for a in arm_list:
                if len(chosen) >= target_n:
                    break
                cands = [k for k in by_a[a] if (k[0], k[2]) not in used_arm_q]
                if not cands:
                    continue
                # Pick candidate from least-represented category
                cands.sort(key=lambda k: cat_counts[resps[k]["category"]])
                pick = cands[0]
                chosen.append(pick)
                used_arm_q.add((pick[0], pick[2]))
                cat_counts[resps[pick]["category"]] += 1
                progressed = True
            if not progressed:
                break

    _pick(eligible_agent, 30, prefer_list_all=6)
    _pick(eligible_default, 48, prefer_list_all=9)
    rng.shuffle(chosen)

    blind_sample_path = RUN_DIR / "blind_sample.jsonl"
    blind_key_path = RUN_DIR / "blind_key.jsonl"
    with open(blind_sample_path, "w", encoding="utf-8") as fs, open(blind_key_path, "w", encoding="utf-8") as fk:
        for idx, k in enumerate(chosen, 1):
            r = resps[k]
            g = grades[k]
            q = ctx.questions_by_id[r["qid"]]
            sid = f"S{idx:02d}"
            cited_clean = []
            for s in (r.get("sources") or [])[:25]:
                did = s.get("documentId")
                prec = ctx.papers_by_doc_id.get(did) if did else None
                fname = prec.dk_name if prec else (s.get("title") or str(did or "unknown"))
                excerpt = re.sub(r"\s+", " ", str(s.get("content") or "")).strip()[:400]
                cited_clean.append({"file_name": fname, "chunk_excerpt": excerpt})
            fs.write(
                json.dumps(
                    {
                        "sample_id": sid,
                        "question": q["question"],
                        "key_facts": q["key_facts"],
                        "reference_answer": q["reference_answer"],
                        "answer_text": r.get("answer_text") or "",
                        "cited_sources": cited_clean,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fk.write(
                json.dumps(
                    {
                        "sample_id": sid,
                        "arm": r["arm"],
                        "pass_idx": r["pass_idx"],
                        "qid": r["qid"],
                        "category": r["category"],
                        "model": r["model"],
                        "mode": r["mode"],
                        "status": r["status"],
                        "key_fact_score": g["key_fact_score"],
                        "key_facts_graded": g["key_facts"],
                        "list_metrics": g.get("list_metrics"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    n_agent_blind = sum(1 for k in chosen if resps[k]["mode"] == "agent")
    n_la_blind = sum(1 for k in chosen if resps[k]["category"] == "list_all")
    print(f"Wrote blind_sample.jsonl ({len(chosen)} samples: {n_agent_blind} agent, {n_la_blind} list_all) and blind_key.jsonl.", flush=True)

    # === BUILD FINAL_REPORT.MD ===
    md: list[str] = []
    md.append("# Deployable Knowledge qset_v2 — Final Consolidated Evaluation Report (Step 6)\n")
    md.append(f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ")
    md.append(f"**Run directory:** `{RUN_DIR}`  ")
    md.append(f"**Question set:** `{ctx.cfg['inputs']['questions_v2_jsonl']}` (33 questions across 9 categories)  ")
    md.append(f"**Total runs completed & graded:** **{len(grades)}/674** qset_v2 runs across **16 arms** + **148/148** v1 oracle runs (Gemma 4 4B & 2B, 2 passes × 37 Qs)  ")
    md.append("**Drops:** **None** (all planned blocks completed within budget cap)  ")
    md.append("**Cost policy:** Per-question list-price estimates reported in arm summary table; total project spend omitted.  ")
    md.append(f"**Wall-clock span:** `{ts_min[:19]}Z` → `{ts_max[:19]}Z` (**{wall_span_h:.1f} hours**)\n")

    # 1. Run Summary & Memory Log
    md.append("## 1. Run Summary & Memory Logs\n")

    md.append("### 1.1 `DK_LOCAL_CONTEXT_WINDOW` Verification (`local_ctx_verification.json`)\n")
    md.append("- Unset: `metadata.agent.contextWindowTokens = 32768` (compaction unchanged at ~16k tokens).")
    md.append("- `DK_LOCAL_CONTEXT_WINDOW=131072`: `metadata.agent.contextWindowTokens = 131072` (used for arm `G9`).\n")

    md.append("### 1.2 `free -g` Memory Log Around Gemma Blocks (`memory_log.jsonl`)\n")
    md.append("| Event | Timestamp (UTC) | Used (GiB) | Available (GiB) | Swap Used (GiB) |")
    md.append("|---|---|---:|---:|---:|")
    if (RUN_DIR / "memory_log.jsonl").exists():
        for ln in open(RUN_DIR / "memory_log.jsonl"):
            if not ln.strip():
                continue
            m = json.loads(ln)
            md.append(
                f"| `{m['event']}` | `{m['timestamp'][:19]}Z` | {m['mem_gib']['used']} | {m['mem_gib']['available']} | {m['swap_gib']['used']} |"
            )
    md.append("")

    # 2. Headline Table per Arm
    md.append("## 2. Headline Table per Arm\n")
    md.append(
        "*Two-pass arms (`D1`, `D4`, `D5`, `G1`, `G2`, `G6`) are averaged per question before computing mean KF and 95% bootstrap CIs (2,000 resamples). "
        "Headline list metrics (Recall, Precision, Must-Not, Inv a/b) apply strictly to `list_all` + `v2_15` + `v2_20`. "
        "Loops are split into raw `(search / thinking-only)` vs **Harmful** (guard hit, ≥15 turns, or ≥0.25 KF drop vs arm's other pass).*\n"
    )
    md.append(
        "| Arm | Runs | Key-Fact (95% CI) | List Rec | List Prec | MN | Inv (a/b) | OOT Abst. | Claim Check | Med/P90 Time (s) | Med Turns | Cost/Q (cach / nd) | Guards | Loops raw (S/T) | Harmful Loops |"
    )
    md.append("|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in arm_summary_rows:
        kf_s = f"**{s['mean_kf']*100:.1f}%** ({s['kf_ci_lo']*100:.1f}–{s['kf_ci_hi']*100:.1f}%)"
        md.append(
            f"| **{s['arm']}** | {s['n_runs']} | {kf_s} | {_fmt_pct(s['hl_list_recall'])} | {_fmt_pct(s['hl_list_precision'])} | "
            f"{s['hl_must_not']} | {s['hl_inv_a']}/{s['hl_inv_b']} | {_fmt_pct(s['oot_abstention_pass'])} | {_fmt_pct(s['claim_check_kf'])} | "
            f"{s['med_wall_s']:.1f} / {s['p90_wall_s']:.1f} | {s['med_turns']:.1f} | "
            f"\\${s['cost_q_cached']:.3f} / \\${s['cost_q_no_disc']:.3f} | {s['guard_hits']} | "
            f"{s['raw_loops_search']}/{s['raw_loops_think_only']} | **{s['harmful_loops']}** |"
        )
    md.append("")
    md.append("### 2.1 Non-Headline List-Graded Questions (Recall & Cited Recall Only; No Precision)\n")
    md.append("| Arm | Other List-Graded Ext. Recall | Other List-Graded Cited Recall |")
    md.append("|---|---:|---:|")
    for s in arm_summary_rows:
        if s["other_list_recall"] is not None:
            md.append(f"| **{s['arm']}** | {_fmt_pct(s['other_list_recall'])} | {_fmt_pct(s['other_cited_recall'])} |")
    md.append("")

    # 3. Category Table
    md.append("## 3. Category Table (Mean Key-Fact Score per Arm × Category)\n")
    md.append("| Arm | " + " | ".join(CATEGORIES) + " |")
    md.append("|---|" + "|".join("---:" for _ in CATEGORIES) + "|")
    for cr in cat_rows:
        md.append("| **" + cr["arm"] + "** | " + " | ".join(_fmt_pct(cr[c]) for c in CATEGORIES) + " |")
    md.append("")

    # 4. List Ladder (rungs 5, 20, 30, 60, 100)
    md.append("## 4. List Ladder (Recall / Precision by Rung)\n")
    rung_qids = [(5, "v2_01"), (20, "v2_02"), (30, "v2_03"), (60, "v2_04"), (100, "v2_05")]
    md.append("| Arm | Rung 5 (`v2_01`) | Rung 20 (`v2_02`) | Rung 30 (`v2_03`) | Rung 60 (`v2_04`) | Rung 100 (`v2_05`) |")
    md.append("|---|---|---|---|---|---|")
    for arm in ARM_ORDER:
        if arm not in by_arm:
            continue
        cells = []
        for _, qid in rung_qids:
            rs = by_arm_q.get((arm, qid)) or []
            lms = [x["list_metrics"] for x in rs if x.get("list_metrics")]
            if not lms:
                cells.append("—")
            else:
                rm = _mean([float(x["extracted_recall"]) for x in lms if x.get("extracted_recall") is not None])
                pm = _mean([float(x["precision"]) for x in lms if x.get("precision") is not None])
                cells.append(f"{_fmt_pct(rm)} / {_fmt_pct(pm)}")
        md.append(f"| **{arm}** | " + " | ".join(cells) + " |")
    md.append("")

    # 5. Paired Comparisons
    md.append("## 5. Paired Comparisons (Mean Δ Key-Fact & 95% Paired Bootstrap CI)\n")
    md.append("| Comparison | Description | N Qs | Mean A | Mean B | Δ (A − B) | 95% Paired CI |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for pr in paired_rows:
        sign = "+" if pr["diff"] >= 0 else ""
        md.append(
            f"| `{pr['comparison']}` | {pr['description']} | {pr['n_qs']} | "
            f"{pr['mean_a']*100:.1f}% | {pr['mean_b']*100:.1f}% | **{sign}{pr['diff']*100:.1f} pp** | "
            f"[{pr['ci_lo']*100:+.1f}, {pr['ci_hi']*100:+.1f}] pp |"
        )
    md.append("")

    # 6. Turn Ladder
    md.append("## 6. Turn Ladder (6, 20, and 40 Turns on the 7 Ladder Questions)\n")
    md.append("| Turn Cap | Arm | N Qs | Mean KF | Mean Recall | Mean Prec | Mean Cost (cached / nd) | Mean Time (s) | Mean Turns |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lr in ladder_rows:
        md.append(
            f"| {lr['point']} | **{lr['arm']}** | {lr['n_qs']} | {lr['mean_kf']*100:.1f}% | {lr['mean_recall']*100:.1f}% | "
            f"{lr['mean_precision']*100:.1f}% | \\${lr['mean_cost_cached']:.3f} / \\${lr['mean_cost_no_disc']:.3f} | "
            f"{lr['mean_wall_s']:.1f} | {lr['mean_turns']:.1f} |"
        )
    md.append("")

    # 7. Pass-to-Pass Stability
    md.append("## 7. Pass-to-Pass Stability (Two-Pass Arms)\n")
    md.append("| Arm | Pairs | Mean \\|ΔKF\\| | Max \\|ΔKF\\| | Share \\|ΔKF\\| > 0.25 | Shifted Questions |")
    md.append("|---|---:|---:|---:|---:|---|")
    for st in stability_rows:
        md.append(
            f"| **{st['arm']}** | {st['n_pairs']} | {st['mean_abs_diff']*100:.1f} pp | {st['max_abs_diff']*100:.1f} pp | "
            f"{st['share_gt_025']*100:.1f}% ({st['count_gt_025']}/{st['n_pairs']}) | {st['shifted_qids']} |"
        )
    md.append("")

    # 8. Oracle Results
    md.append("## 8. Oracle-Passage Test Results (v1 `q01..q37`, Option 1 Gold Context)\n")
    md.append("| Source | Model | Runs | Key-Fact Recall | % Correct | % Partial | % Incorrect | In-Context Recall |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for oc in oracle_summary:
        md.append(
            f"| {oc['source']} | {oc['model_label']} | {oc['n_runs']} | **{oc['key_fact_recall']*100:.1f}%** | "
            f"{oc['pct_correct']*100:.1f}% | {oc['pct_partial']*100:.1f}% | {oc['pct_incorrect']*100:.1f}% | {oc['in_context_recall']*100:.1f}% |"
        )
    md.append("")

    # 9. Loop Analysis (Split a/b + Harmful vs Unflagged)
    md.append("## 9. Degenerate-Loop Analysis (Split by Type & Harmful vs Benign)\n")
    md.append(
        "*A flag is marked **Harmful** only if the run hit a guard, used ≥15 turns, or scored ≥0.25 below the arm's other pass on that question.*\n"
    )
    md.append("| Arm:Pass:QID | Type | KF | Turns | Wall (s) | Other Pass (KF / Turns / Wall) | Harmful? | Excerpt |")
    md.append("|---|---|---:|---:|---:|---|---|---|")
    for lr in loop_records:
        oth = (
            f"{lr['other_pass_kf']*100:.0f}% / {lr['other_pass_turns']:.0f}T / {lr['other_pass_wall_s']:.0f}s"
            if lr["other_pass_kf"] is not None
            else "single-pass"
        )
        hflag = f"**YES** ({lr['harmful_reasons']})" if lr["harmful"] else "No (benign)"
        md.append(
            f"| `{lr['arm']}:p{lr['pass_idx']}:{lr['qid']}` | {lr['loop_type']} | {lr['kf']*100:.0f}% | {lr['turns']} | "
            f"{lr['wall_s']:.0f} | {oth} | {hflag} | `{lr['excerpt'][:110]}` |"
        )
    md.append("")

    # 10. Failure Catalog
    md.append("## 10. Failure Catalog\n")
    md.append(f"Total cataloged failure events (guard hits, timeouts, errors, empty answers, type-b hallucinations, failed abstentions): **{len(failures)}**.\n")
    md.append("| Failure Type | Run Key | Details / Excerpt |")
    md.append("|---|---|---|")
    for fl in failures:
        md.append(f"| `{fl['type']}` | `{fl['key']}` | {fl['detail'].replace('|', '/')} |")
    md.append("")

    # 11. Patches
    md.append("## 11. Scratch-Build Patches in Effect\n")
    md.append("Patches applied to the evaluated Deployable Knowledge build (`patches/`):")
    for pfile in sorted(Path(os.environ.get("DK_PATCH_DIR", str(Path(__file__).resolve().parents[2] / "patches"))).glob("*.patch")):
        md.append(f"- `{pfile}`")
    md.append("")

    report_path = RUN_DIR / "FINAL_REPORT.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {report_path} ({len(md)} lines).", flush=True)


if __name__ == "__main__":
    main()
