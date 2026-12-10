from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from .config import HarnessContext
from .retrieval import aggregate_retrieval_records


def _mean(vals: list[float | int]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] * (c - k) + s[c] * (k - f), 3)


def _fmt(val: Any, pct: bool = False, digits: int = 3) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, float):
        if pct:
            return f"{val * 100:.1f}%"
        return f"{val:.{digits}f}"
    return str(val)


def _summarize_slice(
    resp_rows: list[dict[str, Any]],
    grade_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    std = [g["metrics"] for g in grade_rows if g.get("grading_kind") == "standard"]
    ec = [g for g in grade_rows if g.get("grading_kind") == "enum_count"]
    enum_only = [g["metrics"] for g in ec if g.get("question_type") == "enumeration"]
    count_only = [g["metrics"] for g in ec if g.get("question_type") == "count"]
    glob_only = [g["metrics"] for g in grade_rows if g.get("grading_kind") == "global"]

    kf_vals = [m["key_fact_recall"] for m in std if m.get("key_fact_recall") is not None]
    fp_vals = [m["premise_corrected"] for m in std if m.get("premise_corrected") is not None]
    ua_vals = [m["abstained_correctly"] for m in std if m.get("abstained_correctly") is not None]
    uc_vals = [m["unsupported_claims"] for m in std if m.get("unsupported_claims") is not None]
    cite_vals = [m["cited_source"] for m in std if m.get("cited_source") is not None]

    ttfts = [r["ttft_s"] for r in resp_rows if r.get("ttft_s") is not None]
    totals = [r["total_s"] for r in resp_rows if r.get("total_s") is not None]
    in_toks = [(r.get("usage") or {}).get("inputTokens", 0) or 0 for r in resp_rows]
    out_toks = [(r.get("usage") or {}).get("outputTokens", 0) or 0 for r in resp_rows]
    th_toks = [(r.get("usage") or {}).get("thinkingTokens", 0) or 0 for r in resp_rows]
    costs = [float(r.get("estimated_cost_usd", 0.0) or 0.0) for r in resp_rows]

    return {
        "n_runs": len(resp_rows),
        "n_standard": len(std),
        "key_fact_recall": _mean(kf_vals),
        "pct_correct": _mean([m["is_correct"] for m in std]),
        "pct_partial": _mean([m["is_partial"] for m in std]),
        "pct_incorrect": _mean([m["is_incorrect"] for m in std]),
        "false_premise_correction_rate": _mean(fp_vals),
        "unanswerable_abstention_rate": _mean(ua_vals),
        "unsupported_claims_per_answer": _mean(uc_vals),
        "citation_accuracy": _mean(cite_vals),
        "n_enum": len(enum_only),
        "enum_precision": _mean([m["enum_precision"] for m in enum_only]),
        "enum_recall": _mean([m["enum_recall"] for m in enum_only]),
        "enum_must_not_hits": sum(int(m.get("must_not_hits", 0)) for m in (enum_only + count_only))
        if (enum_only + count_only)
        else None,
        "n_count": len(count_only),
        "count_exact_match_rate": _mean(
            [m["count_exact_match"] for m in count_only if m.get("count_exact_match") is not None]
        ),
        "count_mean_abs_error": _mean(
            [m["count_abs_error"] for m in count_only if m.get("count_abs_error") is not None]
        ),
        "q45_theme_coverage": _mean([m["theme_coverage"] for m in glob_only]),
        "ttft_median_s": _percentile(ttfts, 0.50),
        "ttft_p90_s": _percentile(ttfts, 0.90),
        "total_median_s": _percentile(totals, 0.50),
        "total_p90_s": _percentile(totals, 0.90),
        "mean_input_tokens": round(sum(in_toks) / len(in_toks), 1) if in_toks else None,
        "mean_output_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else None,
        "mean_thinking_tokens": round(sum(th_toks) / len(th_toks), 1) if th_toks else None,
        "mean_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
        "total_cost_usd": round(sum(costs), 4) if costs else 0.0,
    }


def _paired_bootstrap_ci(
    pairs: list[tuple[float, float]],
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    """Compute (mean_diff B - A, ci_2.5%, ci_97.5%) over paired (val_a, val_b) items."""
    if not pairs:
        return None, None, None
    n = len(pairs)
    obs = sum(b - a for a, b in pairs) / n
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        diffs.append(sum(b - a for a, b in sample) / n)
    diffs.sort()
    lo = diffs[int(0.025 * (n_resamples - 1))]
    hi = diffs[int(0.975 * (n_resamples - 1))]
    return round(obs, 4), round(lo, 4), round(hi, 4)


CONTRASTS = [
    ("embedder_gemma (A2 - A1)", "A1", "A2"),
    ("embedder_carbon (A4 - A3)", "A3", "A4"),
    ("generator_nomic (A3 - A1)", "A1", "A3"),
    ("generator_gemini_emb (A4 - A2)", "A2", "A4"),
    ("all_local_vs_all_vertex (A4 - A1)", "A1", "A4"),
    ("carbon_vs_neon (A5 - A4)", "A4", "A5"),
]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_report(ctx: HarnessContext) -> dict[str, Any]:
    run_dir = ctx.run_dir
    responses: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    resp_path = run_dir / "responses.jsonl"
    if resp_path.exists():
        with open(resp_path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    r = json.loads(s)
                    if r.get("status") == "ok":
                        responses[(r["mode"], r["arm"], r["tier"], r["qid"])] = r

    grades: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    grades_path = run_dir / "grades.jsonl"
    if grades_path.exists():
        with open(grades_path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    g = json.loads(s)
                    if g.get("status") == "ok":
                        grades[(g["mode"], g["arm"], g["tier"], g["qid"])] = g

    retrieval_records: list[dict[str, Any]] = []
    ret_path = run_dir / "retrieval.jsonl"
    if ret_path.exists():
        with open(ret_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    retrieval_records.append(json.loads(ln))
    ret_summary = aggregate_retrieval_records(retrieval_records) if retrieval_records else []

    # Group by (mode, tier, arm)
    combos = sorted({(k[0], k[2], k[1]) for k in responses.keys()})
    overall_rows: list[dict[str, Any]] = []
    by_group_rows: list[dict[str, Any]] = []
    by_type_rows: list[dict[str, Any]] = []

    for mode, tier, arm in combos:
        r_slice = [
            v for (m, a, t, _), v in responses.items() if m == mode and t == tier and a == arm
        ]
        g_slice = [
            v for (m, a, t, _), v in grades.items() if m == mode and t == tier and a == arm
        ]
        overall_rows.append({"mode": mode, "tier": tier, "arm": arm, **_summarize_slice(r_slice, g_slice)})

        groups_present = sorted({r["question_group"] for r in r_slice})
        for grp in groups_present:
            rg = [r for r in r_slice if r["question_group"] == grp]
            gg = [g for g in g_slice if g["question_group"] == grp]
            by_group_rows.append(
                {"mode": mode, "tier": tier, "arm": arm, "group": grp, **_summarize_slice(rg, gg)}
            )

        types_present = sorted({r["question_type"] for r in r_slice})
        for qt in types_present:
            rt = [r for r in r_slice if r["question_type"] == qt]
            gt = [g for g in g_slice if g["question_type"] == qt]
            by_type_rows.append(
                {"mode": mode, "tier": tier, "arm": arm, "type": qt, **_summarize_slice(rt, gt)}
            )

    # Paired bootstrap effects (2,000 resamples, seed 42)
    grading_cfg = ctx.cfg.get("grading", {})
    n_boot = int(grading_cfg.get("bootstrap_resamples", 2000))
    boot_seed = int(grading_cfg.get("bootstrap_seed", 42))

    effect_rows: list[dict[str, Any]] = []
    mode_tier_pairs = sorted({(k[0], k[2]) for k in grades.keys()})
    for mode, tier in mode_tier_pairs:
        for label, arm_a, arm_b in CONTRASTS:
            std_a = {
                qid: g["metrics"]
                for (m, a, t, qid), g in grades.items()
                if m == mode and t == tier and a == arm_a and g.get("grading_kind") == "standard"
            }
            std_b = {
                qid: g["metrics"]
                for (m, a, t, qid), g in grades.items()
                if m == mode and t == tier and a == arm_b and g.get("grading_kind") == "standard"
            }
            shared_qids = sorted(set(std_a.keys()) & set(std_b.keys()))
            if not shared_qids:
                continue

            kf_pairs = [
                (std_a[q]["key_fact_recall"], std_b[q]["key_fact_recall"])
                for q in shared_qids
                if std_a[q].get("key_fact_recall") is not None
                and std_b[q].get("key_fact_recall") is not None
            ]
            corr_pairs = [
                (std_a[q]["is_correct"], std_b[q]["is_correct"]) for q in shared_qids
            ]

            kf_diff, kf_lo, kf_hi = _paired_bootstrap_ci(kf_pairs, n_boot, boot_seed)
            c_diff, c_lo, c_hi = _paired_bootstrap_ci(corr_pairs, n_boot, boot_seed)
            effect_rows.append(
                {
                    "mode": mode,
                    "tier": tier,
                    "contrast": label,
                    "arm_baseline": arm_a,
                    "arm_comparison": arm_b,
                    "n_paired_standard": len(shared_qids),
                    "key_fact_recall_diff": kf_diff,
                    "key_fact_recall_ci95_low": kf_lo,
                    "key_fact_recall_ci95_high": kf_hi,
                    "pct_correct_diff": c_diff,
                    "pct_correct_ci95_low": c_lo,
                    "pct_correct_ci95_high": c_hi,
                }
            )

    _write_csv(run_dir / "summary_overall.csv", overall_rows)
    _write_csv(run_dir / "breakdown_by_group.csv", by_group_rows)
    _write_csv(run_dir / "breakdown_by_type.csv", by_type_rows)
    _write_csv(run_dir / "paired_effects_bootstrap.csv", effect_rows)
    if ret_summary:
        _write_csv(run_dir / "retrieval_summary.csv", ret_summary)

    # Render Markdown report
    md: list[str] = []
    md.append(f"# Deployable Knowledge Evaluation Report (`{run_dir.name}`)\n")
    md.append(
        f"- **Responses analyzed**: `{len(responses)}`  |  **Graded items**: `{len(grades)}`  "
        f"|  **Retrieval records**: `{len(retrieval_records)}`\n"
    )

    if overall_rows:
        md.append("## 1. Overall Answer Quality (`mode × tier × arm`)\n")
        md.append(
            "| Mode | Tier | Arm | N (Std) | Key-Fact Recall | % Correct | % Partial | % Incorrect | "
            "False-Premise Corr. | Unanswerable Abst. | Unsupported Claims/Ans | Citation Acc. |"
        )
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in overall_rows:
            md.append(
                f"| `{r['mode']}` | `{r['tier']}` | `{r['arm']}` | {r['n_standard']} | "
                f"{_fmt(r['key_fact_recall'], pct=True)} | {_fmt(r['pct_correct'], pct=True)} | "
                f"{_fmt(r['pct_partial'], pct=True)} | {_fmt(r['pct_incorrect'], pct=True)} | "
                f"{_fmt(r['false_premise_correction_rate'], pct=True)} | "
                f"{_fmt(r['unanswerable_abstention_rate'], pct=True)} | "
                f"{_fmt(r['unsupported_claims_per_answer'], digits=2)} | "
                f"{_fmt(r['citation_accuracy'], pct=True)} |"
            )
        md.append("")

        md.append("## 2. Enumeration, Count & Global Summary (`q40–q45`)\n")
        md.append(
            "| Mode | Tier | Arm | N (Enum) | Enum Precision | Enum Recall | `must_not` Hits | "
            "N (Count) | Count Exact | Count Abs Error | `q45` Theme Cov. |"
        )
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in overall_rows:
            md.append(
                f"| `{r['mode']}` | `{r['tier']}` | `{r['arm']}` | {r['n_enum']} | "
                f"{_fmt(r['enum_precision'], pct=True)} | {_fmt(r['enum_recall'], pct=True)} | "
                f"{_fmt(r['enum_must_not_hits'])} | {r['n_count']} | "
                f"{_fmt(r['count_exact_match_rate'], pct=True)} | "
                f"{_fmt(r['count_mean_abs_error'], digits=2)} | "
                f"{_fmt(r['q45_theme_coverage'], pct=True)} |"
            )
        md.append("")

        md.append("## 3. Speed, Token Usage & Estimated Cost\n")
        md.append(
            "| Mode | Tier | Arm | N | TTFT Med / p90 (s) | Total Med / p90 (s) | "
            "Mean In / Out / Think Tokens | Cost / Ans (USD) | Total Cost (USD) |"
        )
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in overall_rows:
            md.append(
                f"| `{r['mode']}` | `{r['tier']}` | `{r['arm']}` | {r['n_runs']} | "
                f"{_fmt(r['ttft_median_s'], digits=2)} / {_fmt(r['ttft_p90_s'], digits=2)} | "
                f"{_fmt(r['total_median_s'], digits=2)} / {_fmt(r['total_p90_s'], digits=2)} | "
                f"{_fmt(r['mean_input_tokens'], digits=0)} / {_fmt(r['mean_output_tokens'], digits=0)} / "
                f"{_fmt(r['mean_thinking_tokens'], digits=0)} | "
                f"\\${_fmt(r['mean_cost_usd'], digits=4)} | \\${_fmt(r['total_cost_usd'], digits=4)} |"
            )
        md.append("")

    if effect_rows:
        md.append(f"## 4. Paired Contrasts (Bootstrap 95% CI, `{n_boot}` resamples, `seed={boot_seed}`)\n")
        md.append(
            "| Mode | Tier | Contrast (`B - A`) | Paired N | Δ Key-Fact Recall `[95% CI]` | Δ % Correct `[95% CI]` |"
        )
        md.append("| --- | --- | --- | ---: | ---: | ---: |")
        for e in effect_rows:
            kf_str = (
                f"{_fmt(e['key_fact_recall_diff'], pct=True)} "
                f"[{_fmt(e['key_fact_recall_ci95_low'], pct=True)}, {_fmt(e['key_fact_recall_ci95_high'], pct=True)}]"
                if e["key_fact_recall_diff"] is not None
                else "—"
            )
            c_str = (
                f"{_fmt(e['pct_correct_diff'], pct=True)} "
                f"[{_fmt(e['pct_correct_ci95_low'], pct=True)}, {_fmt(e['pct_correct_ci95_high'], pct=True)}]"
                if e["pct_correct_diff"] is not None
                else "—"
            )
            md.append(
                f"| `{e['mode']}` | `{e['tier']}` | {e['contrast']} | {e['n_paired_standard']} | {kf_str} | {c_str} |"
            )
        md.append("")

    if ret_summary:
        md.append("## 5. Retrieval Metrics Across Tiers (`core10 → t100 → full`)\n")
        md.append(
            "| Instance | Method | Tier | N (Chunk) | Chunk Hit@1 | Chunk Hit@5 | Chunk Hit@10 | "
            "MRR | Doc Hit@5 | Distractor Intrusion | Enum Recall@20 |"
        )
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        tier_order = {"core10": 0, "t100": 1, "full": 2}
        sorted_ret = sorted(
            ret_summary,
            key=lambda x: (x["instance"], x["method"], tier_order.get(x["tier"], 99)),
        )
        for r in sorted_ret:
            md.append(
                f"| `{r['instance']}` | `{r['method']}` | `{r['tier']}` | {r['n_chunk_questions']} | "
                f"{_fmt(r['chunk_hit_at_1'], pct=True)} | {_fmt(r['chunk_hit_at_5'], pct=True)} | "
                f"{_fmt(r['chunk_hit_at_10'], pct=True)} | {_fmt(r['chunk_mrr'], digits=3)} | "
                f"{_fmt(r['doc_hit_at_5'], pct=True)} | "
                f"{_fmt(r['distractor_intrusion_rate'], pct=True)} | "
                f"{_fmt(r['enum_doc_recall_at_20'], pct=True)} |"
            )
        md.append("")

    if by_group_rows:
        md.append("## 6. Breakdown by Question Group\n")
        md.append("| Mode | Tier | Arm | Group | N | Key-Fact Recall | % Correct | Enum Recall | Total Med (s) |")
        md.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for r in by_group_rows:
            md.append(
                f"| `{r['mode']}` | `{r['tier']}` | `{r['arm']}` | `{r['group']}` | {r['n_runs']} | "
                f"{_fmt(r['key_fact_recall'], pct=True)} | {_fmt(r['pct_correct'], pct=True)} | "
                f"{_fmt(r['enum_recall'], pct=True)} | {_fmt(r['total_median_s'], digits=2)} |"
            )
        md.append("")

    if by_type_rows:
        md.append("## 7. Breakdown by Question Type\n")
        md.append("| Mode | Tier | Arm | Type | N | Key-Fact Recall | % Correct | Premise Corr. | Abstention | Enum Recall | Count Exact |")
        md.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in by_type_rows:
            md.append(
                f"| `{r['mode']}` | `{r['tier']}` | `{r['arm']}` | `{r['type']}` | {r['n_runs']} | "
                f"{_fmt(r['key_fact_recall'], pct=True)} | {_fmt(r['pct_correct'], pct=True)} | "
                f"{_fmt(r['false_premise_correction_rate'], pct=True)} | "
                f"{_fmt(r['unanswerable_abstention_rate'], pct=True)} | "
                f"{_fmt(r['enum_recall'], pct=True)} | {_fmt(r['count_exact_match_rate'], pct=True)} |"
            )
        md.append("")

    mem_path = run_dir / "memory_log.jsonl"
    if mem_path.exists():
        md.append("## 8. System Memory Log (`free -g` around Gemma Blocks)\n")
        md.append("| Timestamp (UTC) | Event | Instance | Used GiB | Free GiB | Buff/Cache GiB | Available GiB |")
        md.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        with open(mem_path, encoding="utf-8") as mf:
            for ln in mf:
                if not ln.strip():
                    continue
                m = json.loads(ln)
                mg = m.get("mem_gib") or {}
                md.append(
                    f"| `{m.get('timestamp', '')}` | `{m.get('event', '')}` | "
                    f"`{m.get('instance', '—')}` | {mg.get('used', '—')} | "
                    f"{mg.get('free', '—')} | {mg.get('buff_cache', '—')} | {mg.get('available', '—')} |"
                )
        md.append("")

    report_md_path = run_dir / "report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"[report] Wrote {report_md_path} and CSV tables in {run_dir}", flush=True)
    return {"report_md": str(report_md_path), "overall_rows": len(overall_rows)}
