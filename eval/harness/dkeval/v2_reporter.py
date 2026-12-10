from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .v2_config import V2Context


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _mean(vals: list[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _fmt(v: float | None, digits: int = 3, pct: bool = False) -> str:
    if v is None:
        return "—"
    if pct:
        return f"{100.0 * v:.1f}%"
    return f"{v:.{digits}f}"


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    kfs = [float(r["key_fact_score"]) for r in rows if r.get("key_fact_score") is not None]
    ext_recs = [
        float(r["list_metrics"]["extracted_recall"])
        for r in rows
        if r.get("list_metrics") and r["list_metrics"].get("extracted_recall") is not None
    ]
    cit_recs = [
        float(r["list_metrics"]["cited_recall"])
        for r in rows
        if r.get("list_metrics") and r["list_metrics"].get("cited_recall") is not None
    ]
    precs = [
        float(r["list_metrics"]["precision"])
        for r in rows
        if r.get("list_metrics") and r["list_metrics"].get("precision") is not None
    ]
    mns = [
        int(r["list_metrics"]["must_not_hits"])
        for r in rows
        if r.get("list_metrics")
    ]
    invs = [
        int(r["list_metrics"]["invented_papers"])
        for r in rows
        if r.get("list_metrics")
    ]
    invs_a = [
        int(r["list_metrics"].get("invented_cited_external", 0) or 0)
        for r in rows
        if r.get("list_metrics")
    ]
    invs_b = [
        int(r["list_metrics"].get("invented_nowhere", 0) or 0)
        for r in rows
        if r.get("list_metrics")
    ]
    walls = [float(r["wall_time_s"]) for r in rows if r.get("wall_time_s") is not None]
    turns = [float(r["model_turns"]) for r in rows if r.get("model_turns") is not None]
    costs_nd = [float(r.get("gen_cost_no_discount_usd", 0.0) or 0.0) for r in rows]
    costs_cd = [float(r.get("gen_cost_with_cache_usd", 0.0) or 0.0) for r in rows]
    timeouts = sum(1 for r in rows if r.get("hit_timeout"))
    turn_caps = sum(1 for r in rows if r.get("hit_turn_cap"))
    cost_caps = sum(1 for r in rows if r.get("hit_cost_cap"))
    tot_in = sum(int((r.get("gen_usage") or {}).get("inputTokens") or 0) for r in rows)
    tot_cached = sum(int((r.get("gen_usage") or {}).get("cachedTokens") or 0) for r in rows)
    cache_frac = (tot_cached / tot_in) if tot_in > 0 else None

    return {
        "n": len(rows),
        "mean_kf": _mean(kfs),
        "mean_ext_recall": _mean(ext_recs),
        "mean_cited_recall": _mean(cit_recs),
        "mean_precision": _mean(precs),
        "total_must_not": sum(mns) if mns else 0,
        "total_invented": sum(invs) if invs else 0,
        "total_invented_a": sum(invs_a) if invs_a else 0,
        "total_invented_b": sum(invs_b) if invs_b else 0,
        "median_wall_s": _percentile(walls, 50.0),
        "p90_wall_s": _percentile(walls, 90.0),
        "median_turns": _percentile(turns, 50.0),
        "cache_hit_fraction": cache_frac,
        "mean_cost_no_disc_usd": _mean(costs_nd),
        "mean_cost_cached_usd": _mean(costs_cd),
        "total_cost_no_disc_usd": sum(costs_nd),
        "total_cost_cached_usd": sum(costs_cd),
        "timeouts": timeouts,
        "turn_caps": turn_caps,
        "cost_caps": cost_caps,
    }


def generate_v2_report(ctx: V2Context) -> Path:
    grades_path = ctx.run_dir / "grades_v2.jsonl"
    if not grades_path.exists():
        raise FileNotFoundError(f"Missing {grades_path}; run v2-grade first")

    grades: list[dict[str, Any]] = []
    with open(grades_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                grades.append(json.loads(s))

    arms = sorted({g["arm"] for g in grades})
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in grades:
        by_arm[g["arm"]].append(g)

    # 1) Arm summary CSV + Markdown
    arm_rows = []
    md: list[str] = [
        "# qset_v2 Evaluation Report",
        "",
        f"Run directory: `{ctx.run_dir}` ({len(grades)} graded answers across {len(arms)} arms).",
        "",
        "## Arm Summary",
        "",
        "| Arm | Model | N | Key-Fact | Ext. Recall | Cited Recall | Precision | Must-Not | Inv (a/b) | Cache Hit | Med. Time (s) | P90 Time (s) | Med. Turns | Cost/Q (no disc) | Cost/Q (cached) | Timeouts | Turn Caps | Cost Caps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        rows = by_arm[arm]
        s = _summarize_group(rows)
        model = (ctx.cfg.get("arms", {}).get(arm) or {}).get("model", "")
        arm_rows.append({"arm": arm, "model": model, **s})
        md.append(
            f"| {arm} | `{model}` | {s['n']} | {_fmt(s['mean_kf'], pct=True)} | "
            f"{_fmt(s['mean_ext_recall'], pct=True)} | {_fmt(s['mean_cited_recall'], pct=True)} | "
            f"{_fmt(s['mean_precision'], pct=True)} | {s['total_must_not']} | "
            f"{s['total_invented']} ({s['total_invented_a']}/{s['total_invented_b']}) | "
            f"{_fmt(s['cache_hit_fraction'], pct=True)} | "
            f"{_fmt(s['median_wall_s'], 1)} | {_fmt(s['p90_wall_s'], 1)} | {_fmt(s['median_turns'], 1)} | "
            f"\\${_fmt(s['mean_cost_no_disc_usd'], 4)} | \\${_fmt(s['mean_cost_cached_usd'], 4)} | "
            f"{s['timeouts']} | {s['turn_caps']} | {s['cost_caps']} |"
        )

    with open(ctx.run_dir / "arm_summary_v2.csv", "w", newline="", encoding="utf-8") as f:
        if arm_rows:
            w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
            w.writeheader()
            w.writerows(arm_rows)

    # 2) Per arm × category (and by rung for list_all)
    md.extend([
        "",
        "## Per-Arm × Category Breakdown",
        "",
        "| Arm | Category / Rung | N | Key-Fact | Ext. Recall | Cited Recall | Precision | Must-Not | Invented | Med. Time (s) | P90 Time (s) | Med. Turns | Cost/Q (no disc) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    cat_rows = []
    for arm in arms:
        rows = by_arm[arm]
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            cat = r["category"]
            if cat == "list_all" and r.get("rung") is not None:
                by_cat[f"list_all (rung {r['rung']})"].append(r)
            else:
                by_cat[cat].append(r)
        for label in sorted(by_cat):
            s = _summarize_group(by_cat[label])
            cat_rows.append({"arm": arm, "category_or_rung": label, **s})
            md.append(
                f"| {arm} | {label} | {s['n']} | {_fmt(s['mean_kf'], pct=True)} | "
                f"{_fmt(s['mean_ext_recall'], pct=True)} | {_fmt(s['mean_cited_recall'], pct=True)} | "
                f"{_fmt(s['mean_precision'], pct=True)} | {s['total_must_not']} | {s['total_invented']} | "
                f"{_fmt(s['median_wall_s'], 1)} | {_fmt(s['p90_wall_s'], 1)} | {_fmt(s['median_turns'], 1)} | "
                f"\\${_fmt(s['mean_cost_no_disc_usd'], 4)} |"
            )

    with open(ctx.run_dir / "category_summary_v2.csv", "w", newline="", encoding="utf-8") as f:
        if cat_rows:
            w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
            w.writeheader()
            w.writerows(cat_rows)

    # 3) Per-question × arm table
    md.extend([
        "",
        "## Per-Question × Arm Table",
        "",
        "| qid | Category | Arm | Status | KF | Ext. Rec | Cit. Rec | Prec | MN | Inv (a/b) | Count | Time (s) | Turns (tool) | Tools (S/R/C/O) | Tokens (in/cach/out/th) | Cache % | Cost (no disc / cached) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|",
    ])
    pq_rows = []
    for g in sorted(grades, key=lambda r: (r["qid"], r["arm"])):
        lm = g.get("list_metrics")
        cm = g.get("count_metrics")
        tc = g.get("tool_calls_by_name") or {}
        u = g.get("gen_usage") or {}
        cnt_str = f"{cm['stated_count']}/{cm['expected_count']}" if cm else "—"
        tools_str = f"{tc.get('search',0)}/{tc.get('read_chunks',0)}/{tc.get('corpus_details',0)}/{tc.get('other',0)}"
        in_tok = int(u.get("inputTokens") or 0)
        c_tok = u.get("cachedTokens")
        tok_str = f"{in_tok}/{c_tok if c_tok is not None else '—'}/{u.get('outputTokens',0)}/{u.get('thinkingTokens',0)}"
        cf = g.get("cache_hit_fraction")
        if cf is None and in_tok > 0 and c_tok is not None:
            cf = int(c_tok) / in_tok
        status_flag = g.get("status", "ok")
        if g.get("hit_turn_cap"):
            status_flag += "+cap"
        if g.get("hit_cost_cap"):
            status_flag += "+$cap"
        inv_str = (
            f"{lm['invented_papers']} ({lm.get('invented_cited_external', 0)}/{lm.get('invented_nowhere', 0)})"
            if lm
            else "—"
        )
        md.append(
            f"| `{g['qid']}` | {g['category']} | {g['arm']} | {status_flag} | "
            f"{_fmt(g.get('key_fact_score'), pct=True)} | "
            f"{_fmt(lm['extracted_recall'], pct=True) if lm else '—'} | "
            f"{_fmt(lm['cited_recall'], pct=True) if lm else '—'} | "
            f"{_fmt(lm['precision'], pct=True) if lm else '—'} | "
            f"{lm['must_not_hits'] if lm else '—'} | "
            f"{inv_str} | "
            f"{cnt_str} | {_fmt(g.get('wall_time_s'), 1)} | "
            f"{g.get('model_turns',0)} ({g.get('tool_turns',0)}) | {tools_str} | {tok_str} | "
            f"{_fmt(cf, pct=True)} | "
            f"\\${_fmt(g.get('gen_cost_no_discount_usd', 0.0), 4)} / \\${_fmt(g.get('gen_cost_with_cache_usd', 0.0), 4)} |"
        )
        pq_rows.append(
            {
                "qid": g["qid"],
                "category": g["category"],
                "arm": g["arm"],
                "status": g.get("status"),
                "key_fact_score": g.get("key_fact_score"),
                "extracted_recall": lm["extracted_recall"] if lm else None,
                "cited_recall": lm["cited_recall"] if lm else None,
                "precision": lm["precision"] if lm else None,
                "must_not_hits": lm["must_not_hits"] if lm else None,
                "invented_papers": lm["invented_papers"] if lm else None,
                "invented_cited_external": lm.get("invented_cited_external") if lm else None,
                "invented_nowhere": lm.get("invented_nowhere") if lm else None,
                "stated_count": cm["stated_count"] if cm else None,
                "expected_count": cm["expected_count"] if cm else None,
                "wall_time_s": g.get("wall_time_s"),
                "model_turns": g.get("model_turns"),
                "tool_turns": g.get("tool_turns"),
                "tool_search": tc.get("search", 0),
                "tool_read_chunks": tc.get("read_chunks", 0),
                "tool_corpus_details": tc.get("corpus_details", 0),
                "tool_other": tc.get("other", 0),
                "hit_turn_cap": g.get("hit_turn_cap"),
                "hit_timeout": g.get("hit_timeout"),
                "hit_cost_cap": g.get("hit_cost_cap"),
                "input_tokens": u.get("inputTokens"),
                "cached_tokens": u.get("cachedTokens"),
                "cache_hit_fraction": round(cf, 6) if cf is not None else None,
                "output_tokens": u.get("outputTokens"),
                "thinking_tokens": u.get("thinkingTokens"),
                "cost_no_discount_usd": g.get("gen_cost_no_discount_usd"),
                "cost_with_cache_usd": g.get("gen_cost_with_cache_usd"),
                "judge_cost_usd": g.get("judge_cost_no_discount_usd"),
            }
        )

    with open(ctx.run_dir / "per_question_v2.csv", "w", newline="", encoding="utf-8") as f:
        if pq_rows:
            w = csv.DictWriter(f, fieldnames=list(pq_rows[0].keys()))
            w.writeheader()
            w.writerows(pq_rows)

    out_path = ctx.run_dir / "report_v2.md"
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[v2-report] Wrote {out_path} and CSV summaries.", flush=True)
    return out_path
