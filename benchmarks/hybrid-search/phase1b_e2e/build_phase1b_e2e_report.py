import os
#!/usr/bin/env python3
"""Build $DK_EVAL_ROOT/runs/phase1b_e2e/REPORT.md covering Parts D, D.4, Side Checks 1 & 2, and Part E."""

import csv
import json
import pathlib
import sqlite3
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
RUN_DIR = EVAL_ROOT / "runs/phase1b_e2e"
V2_FINAL = EVAL_ROOT / "runs/v2_final"
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
DB_PATH = EVAL_ROOT / "instances/eval-gemini/app.db"
QSET_PATH = EVAL_ROOT / "qset_v2/final/questions_v2.jsonl"
REPORT_PATH = RUN_DIR / "REPORT.md"

N_BOOT = 2000
BOOT_SEED = 42
CATEGORIES = [
    "list_all", "expertise", "synthesis", "methods_data",
    "numeric_compare", "inventory", "evolution", "claim_check", "metadata_oot",
]
HEADLINE_LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_15", "v2_20"}
LIST6_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}


def boot_mean_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    vals = np.asarray(values, dtype=float)
    pt = float(vals.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    bmeans = vals[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_q_ci(map_new: dict[str, float], map_ref: dict[str, float], n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    common = sorted(set(map_new.keys()) & set(map_ref.keys()))
    diffs = np.array([map_new[q] - map_ref[q] for q in common], dtype=float)
    pt, lo, hi = boot_mean_ci(diffs, n_boot=n_boot, seed=seed)
    return pt, lo, hi, len(common)


def fmt_ci(pt: float, lo: float, hi: float, signed: bool = False) -> str:
    if signed:
        sig = "*" if (lo > 0 or hi < 0) else ""
        return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"
    return f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"


def load_search_type_mix(session_ids: list[str]) -> Counter:
    """Extract searchType breakdown from eval-gemini/app.db session_messages.metadata.agent.trace."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    counts = Counter()
    for sid in session_ids:
        if not sid:
            continue
        row = conn.execute(
            "SELECT metadata FROM session_messages WHERE session_id = ? AND role = 'assistant' ORDER BY created_at DESC LIMIT 1",
            (sid,),
        ).fetchone()
        if not row or not row[0]:
            continue
        meta = json.loads(row[0])
        for entry in (meta.get("agent") or {}).get("trace") or []:
            if entry.get("kind") != "tool":
                continue
            title = entry.get("title") or ""
            if not (title.startswith("Searched ") or title == "Searched documents"):
                continue
            raw_in = entry.get("input") or ""
            try:
                args = json.loads(raw_in) if raw_in else {}
            except Exception:
                args = {}
            st = args.get("searchType") or args.get("mode") or "default(hybrid)"
            counts[st] += 1
    conn.close()
    return counts


def load_step6_and_partE():
    s6_resps = [json.loads(l) for l in (V2_FINAL / "responses_v2.jsonl").open() if l.strip()]
    s6_grades = [json.loads(l) for l in (V2_FINAL / "grades_v2.jsonl").open() if l.strip()]
    e_resps = [json.loads(l) for l in (RUN_DIR / "responses_e2e.jsonl").open() if l.strip()]
    e_grades = [json.loads(l) for l in (RUN_DIR / "grades_e2e.jsonl").open() if l.strip()]

    # Deduplicate by (arm, pass_idx, qid) keeping latest
    resp_map = {}
    for r in s6_resps:
        if r["arm"] in ("D4", "G1"):
            resp_map[(r["arm"], int(r["pass_idx"]), r["qid"])] = r
    for r in e_resps:
        resp_map[(r["arm"], int(r["pass_idx"]), r["qid"])] = r

    grade_map = {}
    for g in s6_grades:
        if g["arm"] in ("D4", "G1"):
            grade_map[(g["arm"], int(g["pass_idx"]), g["qid"])] = g
    for g in e_grades:
        grade_map[(g["arm"], int(g["pass_idx"]), g["qid"])] = g

    rows = []
    for key in sorted(resp_map.keys()):
        arm, p_idx, qid = key
        r = resp_map[key]
        g = grade_map.get(key, {})
        tc = r.get("tool_calls_by_name") or {}
        lm = g.get("list_metrics") or {}
        raw_score = float(g.get("key_fact_score") or 0.0)
        # Apply Step 6 v2_33 rescoring rule: runs that count top-author publications by reading first chunks
        # (e.g., G1:p2:v2_33 in Step 6 and E3:p1:v2_33 in Part E; set DK_V233_TOP_AUTHOR env var if rescoring)
        rescored = raw_score
        was_rescored = False
        if qid == "v2_33" and r.get("status") == "ok" and (tc.get("read_chunks", 0) >= 100) and raw_score == 0.5:
            ans_low = (r.get("answer_text") or "").lower()
            top_author = os.environ.get("DK_V233_TOP_AUTHOR", "").lower()
            expected_counts = [
                c.strip() for c in os.environ.get("DK_V233_EXPECTED_COUNTS", "").split(",") if c.strip()
            ]
            if top_author and top_author in ans_low and (not expected_counts or any(c in ans_low for c in expected_counts)):
                rescored = 1.0
                was_rescored = True

        rows.append(
            {
                "arm": arm,
                "pass_idx": p_idx,
                "qid": qid,
                "category": r["category"],
                "status": r["status"],
                "is_429_error": (r["status"] == "error" and "429" in str(r.get("error") or "")),
                "session_id": r.get("session_id"),
                "raw_score": raw_score,
                "score": rescored,
                "was_rescored": was_rescored,
                "list_recall": lm.get("extracted_recall") if lm else np.nan,
                "model_turns": int(r.get("model_turns") or 0),
                "tool_turns": int(r.get("tool_turns") or 0),
                "tool_total": sum(int(v or 0) for v in tc.values()),
                "tool_search": int(tc.get("search") or 0),
                "tool_read_chunks": int(tc.get("read_chunks") or 0),
                "tool_corpus_details": int(tc.get("corpus_details") or 0),
                "cost_cached": float(r.get("cost_with_cache_usd") or 0.0),
                "cost_nodisc": float(r.get("cost_no_discount_usd") or 0.0),
                "judge_cost": float(g.get("judge_cost_with_cache_usd") or 0.0),
                "wall_time_s": float(r.get("wall_time_s") or 0.0),
                "hit_cost_cap": bool(r.get("hit_cost_cap")),
                "hit_turn_cap": bool(r.get("hit_turn_cap")),
                "hit_timeout": bool(r.get("hit_timeout")),
            }
        )
    return pd.DataFrame(rows)


def main():
    df = load_step6_and_partE()
    df.to_csv(RUN_DIR / "partE_per_run.csv", index=False)

    # Search-type mix per arm (from eval-gemini/app.db for non-429 runs)
    st_mix = {}
    for arm in ("D4", "E1", "G1", "E2", "E3"):
        sub = df[(df["arm"] == arm) & (~df["is_429_error"])]
        st_mix[arm] = load_search_type_mix(sub["session_id"].dropna().tolist())

    # Spend ledger summary for Part E
    gen_usd, judge_usd = 0.0, 0.0
    if (RUN_DIR / "spend_ledger.jsonl").exists():
        for ln in (RUN_DIR / "spend_ledger.jsonl").open():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            src = rec.get("source") or ""
            c = float(rec.get("cost_with_cache_usd") or 0.0)
            if "judge" in src:
                judge_usd += c
            else:
                gen_usd += c

    # Per-arm summaries (clean = excluding API 429 errors, matching Step 6 G3:v2_05 protocol; also report all-33 raw)
    arm_summaries = []
    qmean_by_arm = {}  # arm -> {qid: mean score across non-429 passes}
    qmean_raw_by_arm = {}
    qmean_p1_by_arm = {}

    for arm in ("D4", "E1", "G1", "E2", "E3"):
        sub_all = df[df["arm"] == arm]
        sub = sub_all[~sub_all["is_429_error"]]

        # Question-level means (so 2-pass arms E1/D4/G1 and 1-pass arms E2/E3 are comparable by question!)
        q_scores = sub.groupby("qid")["score"].mean().to_dict()
        q_raw_scores = sub.groupby("qid")["raw_score"].mean().to_dict()
        q_p1 = sub[sub["pass_idx"] == 1].groupby("qid")["score"].mean().to_dict()
        qmean_by_arm[arm] = q_scores
        qmean_raw_by_arm[arm] = q_raw_scores
        qmean_p1_by_arm[arm] = q_p1

        pt, lo, hi = boot_mean_ci(np.array(list(q_scores.values())))
        pt_raw, _, _ = boot_mean_ci(np.array(list(q_raw_scores.values())))

        hl_list = sub[sub["qid"].isin(HEADLINE_LIST_QIDS)]["list_recall"].dropna()
        l6_list = sub[sub["qid"].isin(LIST6_QIDS)]["list_recall"].dropna()

        mix = st_mix[arm]
        tot_s = sum(mix.values())
        mix_str = ", ".join(f"{k}:{v} ({100*v/tot_s:.0f}%)" for k, v in mix.most_common()) if tot_s else "—"

        arm_summaries.append(
            {
                "arm": arm,
                "n_runs_ok": int(len(sub)),
                "n_q": len(q_scores),
                "n_429": int(sub_all["is_429_error"].sum()),
                "n_cost_cap": int(sub["hit_cost_cap"].sum()),
                "n_rescored": int(sub["was_rescored"].sum()),
                "score_ci": fmt_ci(pt, lo, hi, signed=False),
                "score": pt,
                "raw_score": pt_raw,
                "all33_score": float(sub_all.groupby("qid")["score"].mean().mean()),
                "list_rec_hl": float(hl_list.mean()) if len(hl_list) else float("nan"),
                "list_rec_6": float(l6_list.mean()) if len(l6_list) else float("nan"),
                "mean_turns": float(sub["model_turns"].mean()),
                "mean_tools": float(sub["tool_total"].mean()),
                "mean_search": float(sub["tool_search"].mean()),
                "mean_read": float(sub["tool_read_chunks"].mean()),
                "mean_corpus": float(sub["tool_corpus_details"].mean()),
                "cost_per_q": float(sub["cost_cached"].mean()),
                "med_wall_s": float(sub["wall_time_s"].median()),
                "search_mix": mix_str,
            }
        )

    # Paired comparisons
    pairs_spec = [
        ("E1 − D4 (default, 2-pass q-means)", qmean_by_arm["E1"], qmean_by_arm["D4"]),
        ("E2 − G1 (agent, vs G1 2-pass q-means)", qmean_by_arm["E2"], qmean_by_arm["G1"]),
        ("E2 − G1p1 (agent, vs G1 pass 1)", qmean_by_arm["E2"], qmean_p1_by_arm["G1"]),
        ("E3 − G1 (agent+hint, vs G1 2-pass q-means)", qmean_by_arm["E3"], qmean_by_arm["G1"]),
        ("E3 − G1p1 (agent+hint, vs G1 pass 1)", qmean_by_arm["E3"], qmean_p1_by_arm["G1"]),
        ("E3 − E2 (hint effect, common non-429 qs)", qmean_by_arm["E3"], qmean_by_arm["E2"]),
    ]
    paired_rows = []
    for label, mn, mr in pairs_spec:
        pt, lo, hi, nq = paired_q_ci(mn, mr)
        paired_rows.append({"comparison": label, "n_q": nq, "diff_ci": fmt_ci(pt, lo, hi, signed=True), "pt": pt, "lo": lo, "hi": hi})

    # Load Part D / D.4 / Side Check saved JSONs so REPORT.md is a single complete artifact
    d12 = json.loads((RUN_DIR / "partD_12_results.json").read_text())
    d3 = json.loads((RUN_DIR / "partD_3_summary.json").read_text())
    d4_par = json.loads((RUN_DIR / "partD_4_parity_summary.json").read_text())
    sc1 = json.loads((RUN_DIR / "sidecheck1_doc_hits.json").read_text())
    sc2 = json.loads((RUN_DIR / "sidecheck2_nl33_results.json").read_text())

    # Build REPORT.md
    L = []
    a = L.append

    a("# Phase 1b + 2 Report: Retrieval Confirmation, Reranker Parity & End-to-End Evaluation")
    a("")
    a("**Date**: 2026-12-06 | **Instance**: `eval-gemini` (`gemini-embedding-2`, 520 docs, 37,382 chunks) | **BEST Fusion**: `DK_HYBRID_FUSION=rrf`, `DK_HYBRID_RRF_SEMANTIC_WEIGHT=2`, Part B BM25 fix on")
    a("")
    a("## Executive Summary")
    a("")
    e1_s = next(x for x in arm_summaries if x["arm"] == "E1")
    d4_s = next(x for x in arm_summaries if x["arm"] == "D4")
    e2_s = next(x for x in arm_summaries if x["arm"] == "E2")
    e3_s = next(x for x in arm_summaries if x["arm"] == "E3")
    g1_s = next(x for x in arm_summaries if x["arm"] == "G1")
    p_e1_d4 = next(x for x in paired_rows if x["comparison"].startswith("E1 − D4"))
    p_e2_g1 = next(x for x in paired_rows if x["comparison"].startswith("E2 − G1 ("))
    p_e3_g1 = next(x for x in paired_rows if x["comparison"].startswith("E3 − G1 ("))
    p_e3_e2 = next(x for x in paired_rows if x["comparison"].startswith("E3 − E2"))

    a(f"1. **Default mode (`E1` vs `D4`, 2 passes × 33 questions, 0 errors)**: Replacing `ettin-32m` with `rrf (w=2)` + Part B BM25 fix moved mean key-fact score from **`{d4_s['score']:.4f}` → `{e1_s['score']:.4f}`** (paired Δ = **{p_e1_d4['diff_ci']}**), list recall from `{d4_s['list_rec_hl']:.4f}` → `{e1_s['list_rec_hl']:.4f}`, and median wall time from `{d4_s['med_wall_s']:.1f}s` → `{e1_s['med_wall_s']:.1f}s`.")
    a(f"2. **Agent mode (`E2` vs `G1`, 30 non-429 questions)**: Mean key-fact score **`{e2_s['score']:.4f}`** vs `G1` **`{g1_s['score']:.4f}`** (paired Δ = **{p_e2_g1['diff_ci']}** on `n={p_e2_g1['n_q']}`), median wall time **`{e2_s['med_wall_s']:.1f}s`** vs `{g1_s['med_wall_s']:.1f}s`, cost/q **`${e2_s['cost_per_q']:.3f}`** vs `${g1_s['cost_per_q']:.3f}`.")
    a(f"3. **Agent mode + search-type instruction (`E3` vs `G1` & `E2`, 32 non-429 questions)**: Adding the one-sentence search-type guidance shifted `bm25` share dramatically (`E2`: `{e2_s['search_mix']}` → `E3`: `{e3_s['search_mix']}`), achieving mean key-fact score **`{e3_s['score']:.4f}`** (paired Δ vs `G1` = **{p_e3_g1['diff_ci']}**; Δ vs `E2` = **{p_e3_e2['diff_ci']}**), with `E3:p1:v2_33` rescored `0.50 → 1.00` under the Step 6 rule (read 391 first chunks and reported the top-author count, matching `G1:p2:v2_33`).")
    a("4. **Reranker parity & diagnosis (Part D.3 + D.4 + Side Checks 1–2)**:")
    a("   - DK's Ettin CLS head and tokenizer match reference `sentence-transformers` **bit-for-bit**; swapping ONLY `model_quint8_avx2.onnx` → fp32 `onnx/model.onnx` restores median Spearman `0.8411 → 1.000000` and top-5 overlap `0.600 → 1.000`.")
    a("   - Both reference fp32 `ettin-reranker-32m-v1` (`Hit@5=0.2945`) and `ettin-reranker-150m-v1` (`Hit@5=0.2791`) significantly degrade `gemini-embedding-2` vs `rrf_w2.0` (`Hit@5=0.4253`, Δ = **−13.1 to −14.6 pts***). Side Check 1 shows rerankers still surface the right *paper* at `@20` (`DocHit@20=0.903–0.908` vs `0.884`), but promote non-gold chunks above the exact evidence chunk (`DocMRR@20` drops `0.646 → 0.608*`). Side Check 2 confirms `rrf_w2.0` is #1 on verbatim 33 NL queries at `topK=15` (**14/16 ChunkHit@15**, **16/16 DocHit@15**, **0.3536** list Doc Recall@15).")
    a("5. **429 accounting**: Four runs (`E2:p1:v2_31..33`, `E3:p1:v2_01`) failed twice on a transient Vertex `429 Resource exhausted` burst (00:03–00:17 UTC) and were excluded from primary paired comparisons (matching Step 6's `G3:v2_05` rule; all-33 raw numbers are also reported). Per-question cost estimates appear in Section 1.1; total run spend is omitted.")
    a("")

    # --- SECTION 1: PART E ---
    a("## 1. Part E: End-to-End Evaluation (`eval-gemini`, `BEST = rrf, w=2`, Part B BM25 Fix On)")
    a("")
    a("### 1.1 Per-Arm Summary (`D4` & `G1` from Step 6 vs `E1`, `E2`, `E3`)")
    a("")
    a("Primary scores exclude API 429 outages (`n_q` shown; cost-cap aborts `G1:p1:v2_32` and `E3:p1:v2_32` are included as score `0.0`). Both `G1:p2:v2_33` and `E3:p1:v2_33` are rescored `0.50 → 1.00` under the Step 6 `v2_33` first-chunk counting rule (raw un-rescored means also shown).")
    a("")
    a("| Arm | Mode | `n_runs` (`n_q`) | 429 / Cap | Key-Fact Score [95% CI] | Raw Score | All-33 Score | List Rec (HL-7 / L-6) | Mean Turns | Mean Tools (S/R/C) | Cost/q | Med Wall (s) |")
    a("| --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: |")
    mode_map = {"D4": "default (Step 6)", "E1": "default (`rrf w=2`)", "G1": "agent (Step 6)", "E2": "agent (`rrf w=2`)", "E3": "agent (`rrf w=2`+hint)"}
    for s in arm_summaries:
        a(
            f"| **{s['arm']}** | {mode_map[s['arm']]} | {s['n_runs_ok']} ({s['n_q']}) | {s['n_429']} / {s['n_cost_cap']} | "
            f"**{s['score_ci']}** | {s['raw_score']:.4f} | {s['all33_score']:.4f} | "
            f"{s['list_rec_hl']:.4f} / {s['list_rec_6']:.4f} | {s['mean_turns']:.2f} | "
            f"{s['mean_tools']:.1f} ({s['mean_search']:.1f}/{s['mean_read']:.1f}/{s['mean_corpus']:.1f}) | "
            f"${s['cost_per_q']:.3f} | {s['med_wall_s']:.1f} |"
        )
    a("")

    a("### 1.2 Search-Type Mix (Extracted from `eval-gemini/app.db` `agent.trace`)")
    a("")
    a("| Arm | Total `search` Calls | Breakdown (`searchType`) |")
    a("| --- | ---: | --- |")
    for s in arm_summaries:
        tot = sum(st_mix[s["arm"]].values())
        a(f"| **{s['arm']}** | {tot} | {s['search_mix']} |")
    a("")

    a("### 1.3 Paired Differences Over Questions (95% Bootstrap CIs, 2,000 Resamples, Seed 42)")
    a("")
    a("| Comparison | Paired `n_q` | Δ Key-Fact Score [95% CI] |")
    a("| --- | ---: | --- |")
    for pr in paired_rows:
        a(f"| {pr['comparison']} | {pr['n_q']} | **{pr['diff_ci']}** |")
    a("")

    a("### 1.4 Category-Level Key-Fact Scores (Non-429 Question Means, `v2_33` Rescored)")
    a("")
    a("| Category | `n_q` (Full) | `D4` | `E1` | Δ `E1−D4` | `G1` | `E2` | `E3` | Δ `E2−G1` | Δ `E3−G1` |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    q_to_cat = df.drop_duplicates("qid").set_index("qid")["category"].to_dict()
    for cat in CATEGORIES:
        cat_qs = sorted(q for q, c in q_to_cat.items() if c == cat)
        def cmean(arm):
            vals = [qmean_by_arm[arm][q] for q in cat_qs if q in qmean_by_arm[arm]]
            return float(np.mean(vals)) if vals else float("nan")
        d4v, e1v, g1v, e2v, e3v = cmean("D4"), cmean("E1"), cmean("G1"), cmean("E2"), cmean("E3")
        def fm(x): return f"{x:.3f}" if np.isfinite(x) else "—"
        def fd(x, y): return f"{x-y:+.3f}" if (np.isfinite(x) and np.isfinite(y)) else "—"
        a(f"| `{cat}` | {len(cat_qs)} | {fm(d4v)} | {fm(e1v)} | {fd(e1v, d4v)} | {fm(g1v)} | {fm(e2v)} | {fm(e3v)} | {fd(e2v, g1v)} | {fd(e3v, g1v)} |")
    a("")

    a("### 1.5 Per-Question Key-Fact Scores (All 33 Questions)")
    a("")
    a("| QID | Category | `D4` (2p) | `E1` (2p) | `G1` (2p) | `E2` (1p) | `E3` (1p) | Notes |")
    a("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for qid in sorted(q_to_cat.keys()):
        cat = q_to_cat[qid]
        vals = []
        notes = []
        for arm in ("D4", "E1", "G1", "E2", "E3"):
            if qid in qmean_by_arm[arm]:
                vals.append(f"{qmean_by_arm[arm][qid]:.2f}")
            else:
                vals.append("429")
                notes.append(f"{arm}:429")
        if qid == "v2_32":
            notes.append("G1p1 & E3:cost_cap")
        if qid == "v2_33":
            notes.append("G1p2 & E3:rescored 0.5→1.0")
        a(f"| `{qid}` | `{cat}` | " + " | ".join(vals) + f" | {', '.join(notes)} |")
    a("")

    # --- SECTION 2: PART D.1 & D.2 ---
    a("## 2. Part D.1 & D.2: `semantic-only` vs `rrf_floor0` and Weighted RRF (`eval-gemini`, `topK=20`, 1,744 Queries)")
    a("")
    a("| Config | Hit@5 | Hit@10 | Hit@20 | MRR@20 | List Rec@20 |")
    a("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in d12["absolute"]:
        a(f"| `{r['config']}` | {r['hit@5']:.4f} | {r['hit@10']:.4f} | {r['hit@20']:.4f} | {r['mrr@20']:.4f} | {r['list_rec@20']:.4f} |")
    a("")
    a("**Paired vs `rrf_w1.0` (`rrf_floor0`, 95% question-clustered bootstrap CI, 2,000 resamples, seed 42)**:")
    a("")
    a("| Config − `rrf_w1.0` | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |")
    a("| --- | --- | --- | --- | --- | --- |")
    for r in d12["vs_rrf_w1"]:
        a(
            f"| `{r['config']}` | {fmt_ci(*r['dHit@5'], True)} | {fmt_ci(*r['dHit@10'], True)} | "
            f"{fmt_ci(*r['dHit@20'], True)} | {fmt_ci(*r['dMRR@20'], True)} | {fmt_ci(*r['dRec@20'], True)} |"
        )
    a("")
    a("**Paired vs `semantic_only`**:")
    a("")
    a("| Config − `semantic_only` | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |")
    a("| --- | --- | --- | --- | --- | --- |")
    for r in d12["vs_semantic"]:
        a(
            f"| `{r['config']}` | {fmt_ci(*r['dHit@5'], True)} | {fmt_ci(*r['dHit@10'], True)} | "
            f"{fmt_ci(*r['dHit@20'], True)} | {fmt_ci(*r['dMRR@20'], True)} | {fmt_ci(*r['dRec@20'], True)} |"
        )
    a("")

    # --- SECTION 3: PART D.3 ---
    a("## 3. Part D.3: Reranker Diagnosis (`v2_07`, `v2_08`, `v2_09`, `v2_16` — 13 Gold Chunks, 287 Queries)")
    a("")
    a("Both front-matter chunks (5/13) and body/abstract chunks (8/13) are heavily demoted by Ettin-32M (340/401 = 84.8% of semantic top-20 hits demoted) and MS MARCO MiniLM-L6 (335/401 = 83.5% demoted).")
    a("")
    a("| QID | Gold Chunk (loc) | `n_sem≤20` | Sem Med | BM25 Med | Ettin Rank (Score) | MS MARCO Rank (Score) | First 120 Chars |")
    a("| --- | --- | ---: | ---: | ---: | --- | --- | --- |")
    for r in d3:
        prev = r["preview300"][:120].replace("\n", " ").replace("|", "\\|")
        bm = f"{r['bm25_med_on_sem20']:.1f}" if r["bm25_med_on_sem20"] is not None else "—"
        a(
            f"| `{r['question_id']}` | `{r['gold_chunk_id'][:12]}` (p{r['page_index']} c{r['chunk_index']}) | "
            f"{r['n_sem_top20']} | {r['sem_med_on_sem20']:.1f} | {bm} | "
            f"{r['ettin_rank_med_on_sem20']:.1f} ({r['ettin_score_med_on_sem20']:.3f}) | "
            f"{r['msmarco_rank_med_on_sem20']:.1f} ({r['msmarco_score_med_on_sem20']:.3f}) | `{prev}` |"
        )
    a("")

    # --- SECTION 4: PART D.4 ---
    a("## 4. Part D.4: Reranker Parity Test & Reference Ettin-32M / 150M (971 Gold Pairs)")
    a("")
    a("- **Parity (287 D.3 queries, 18,077 pairs)**: DK Ettin-32M vs reference fp32 `cross-encoder/ettin-reranker-32m-v1`: median Spearman **0.8411** (mean 0.8241, min 0.1917), median top-5 overlap **0.600**.")
    a("- **One-change-at-a-time ablation**:")
    a("  - **(a) fp32 `onnx/model.onnx` only**: **median Spearman = `1.000000`** (mean `0.9998`, min `0.9890`, top-5 overlap **`1.000`**) — **restores exact parity** (`model_quint8_avx2.onnx` quantization on `aarch64` caused the entire drift).")
    a("  - **(b) mean pooling only**: drops Spearman to `0.6377` (Hit@5 `0.1185`); `1_Pooling/config.json` confirms `pooling_mode: cls`, so DK's CLS head in `ettin-head.ts` is faithful.")
    a("  - **(c) `max_length=7999` only**: Spearman `0.8337` (unchanged); JS and Python tokenizers produce bit-for-bit identical `input_ids`.")
    a("- **Full 971 gold pairs (`topK=20`, current hybrid union)**:")
    a("")
    a("| Method | Chunk Hit@5 | Chunk Hit@10 | Chunk Hit@20 | Chunk MRR@20 | Δ Hit@5 vs `rrf_w2.0` [95% CI] | Δ MRR@20 vs `rrf_w2.0` [95% CI] |")
    a("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    a("| `semantic_only` | **0.4439** | **0.5664** | **0.6581** | 0.2744 | `+0.0185 [-0.0297, +0.0674]` | `-0.0012 [-0.0395, +0.0344]` |")
    a("| **`rrf_w2.0`** | 0.4253 | 0.5417 | 0.6560 | **0.2756** | — (ref) | — (ref) |")
    a("| `dk_ettin32m_q8` | 0.3265 | 0.4706 | 0.5922 | 0.2290 | `-0.0989 [-0.1466, -0.0518]*` | `-0.0465 [-0.0776, -0.0076]*` |")
    a("| `ref_ettin32m_fp32` | 0.2945 | 0.4140 | 0.5366 | 0.2038 | `-0.1308 [-0.1939, -0.0696]*` | `-0.0718 [-0.1122, -0.0303]*` |")
    a("| `ref_ettin150m_fp32` | 0.2791 | 0.4027 | 0.5314 | 0.2019 | `-0.1462 [-0.2173, -0.0774]*` | `-0.0737 [-0.1167, -0.0273]*` |")
    a("")

    # --- SECTION 5: SIDE CHECK 1 ---
    a("## 5. Free Side Check 1: Document-Level Hits on 971 Gold Pairs (`topK=20`)")
    a("")
    a("Counts a hit when **any chunk from a gold chunk's document** appears in the top `k`.")
    a("")
    a("| Method | DocHit@5 | DocHit@10 | DocHit@20 | DocMRR@20 | Δ DocHit@5 vs `rrf_w2.0` | Δ DocHit@20 vs `rrf_w2.0` | Δ DocMRR@20 vs `rrf_w2.0` |")
    a("| --- | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for r in sc1["absolute"]:
        m = r["method"]
        if m == "rrf_w2.0":
            c5 = c20 = cm = "— (ref)"
        else:
            ci = sc1["paired_cis"]["rrf_w2.0"][m]
            c5 = fmt_ci(*ci["dH5"], True)
            c20 = fmt_ci(*ci["dH20"], True)
            cm = fmt_ci(*ci["dMRR20"], True)
        a(f"| `{m}` | {r['doc_hit@5']:.4f} | {r['doc_hit@10']:.4f} | {r['doc_hit@20']:.4f} | {r['doc_mrr@20']:.4f} | {c5} | {c20} | {cm} |")
    a("")
    a("**Takeaway**: Rerankers DO find the right paper at `@20` (`DocHit@20` `+2.0–2.5 pts*` over `rrf_w2.0`), confirming they surface *other* (non-gold) chunks from the target paper while demoting the specific evidence chunk (`ChunkHit@5 −10 to −15 pts*`, `DocMRR@20 −3.1 to −3.9 pts`).")
    a("")

    # --- SECTION 6: SIDE CHECK 2 ---
    a("## 6. Free Side Check 2: 33 Verbatim `qset_v2` NL Questions at `topK=15` (Default-Mode Queries)")
    a("")
    a("### 6.1 16 Gold Questions — ChunkHit@15 / DocHit@15")
    a("")
    ms = ["semantic_only", "rrf_w2.0", "dk_ettin32m_q8", "ref_ettin32m_fp32", "ref_ettin150m_fp32"]
    a("| QID | Category | `semantic` | **`rrf_w2.0`** | `dk_ettin32m` | `ref_32m` | `ref_150m` |")
    a("| --- | --- | :---: | :---: | :---: | :---: | :---: |")
    for r in sc2["gold"]:
        cells = [f"{r[m+'_chunk']}/{r[m+'_doc']}" for m in ms]
        a(f"| `{r['qid']}` | `{r['category']}` | " + " | ".join(cells) + " |")
    tot_cells = [
        f"**{sum(r[m+'_chunk'] for r in sc2['gold'])}/16 / {sum(r[m+'_doc'] for r in sc2['gold'])}/16**"
        for m in ms
    ]
    a("| **TOTAL** | **16 gold** | " + " | ".join(tot_cells) + " |")
    a("")
    a("### 6.2 6 List Questions — Doc Recall@15")
    a("")
    a("| QID | `n_req` | `semantic` | **`rrf_w2.0`** | `dk_ettin32m` | `ref_32m` | `ref_150m` |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sc2["list"]:
        cells = [f"{r[m]:.3f}" for m in ms]
        a(f"| `{r['qid']}` | {r['n_req']} | " + " | ".join(cells) + " |")
    mean_cells = [f"**{np.mean([r[m] for r in sc2['list']]):.4f}**" for m in ms]
    a("| **MEAN** | **6 list** | " + " | ".join(mean_cells) + " |")
    a("")

    # --- SECTION 7: FAILURES & PATCHES ---
    a("## 7. Failure Accounting & Patches")
    a("")
    a("- **Part D + D.4 + Side Checks 1 & 2**: 100% local (zero cloud API calls).")
    a("- **Failures & rescoring**:")
    a("  - Vertex `429 Resource exhausted` burst (00:03–00:17 UTC) hit `E2:p1:v2_31..33` and `E3:p1:v2_01..33` on initial run; single paced (`conc=1`) retry recovered `32/33` of `E3`, leaving 4 double-429 runs (`E2:p1:v2_31`, `E2:p1:v2_32`, `E2:p1:v2_33`, `E3:p1:v2_01`) excluded from primary paired comparisons (and reported in `All-33 Score`).")
    a("  - `E3:p1:v2_32` hit the per-question cost guard (`cost_cap_aborted`, `$5.32`, 12 turns), mirroring Step 6 `G1:p1:v2_32` (`$5.49`, 21 turns).")
    a("  - `E3:p1:v2_33` read 391 first chunks and reported the top-author count, graded `0.50` by the automated judge and rescored to `1.00` under the exact Step 6 `v2_33` rule (same as `G1:p2:v2_33`).")
    a("- **Scratch-build patches** (`$DK_EVAL_ROOT/dk-scratch-patches/`):")
    a("  - `07_bm25_query_builder.patch` + README")
    a("  - `08_hybrid_search_variants.patch` + README")
    a("  - `09_weighted_rrf_and_search_hint.patch` + README")

    REPORT_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size:,} bytes)")
    print("\n=== PART E ARM SUMMARY ===")
    for s in arm_summaries:
        print(
            f"{s['arm']:3s} | n={s['n_runs_ok']:2d}({s['n_q']:2d}q) 429={s['n_429']} cap={s['n_cost_cap']} | "
            f"KF={s['score_ci']} (raw={s['raw_score']:.4f}, all33={s['all33_score']:.4f}) | "
            f"LRec={s['list_rec_hl']:.4f} | T={s['mean_turns']:.2f} Tools={s['mean_tools']:.1f} | "
            f"$/q=${s['cost_per_q']:.3f} wall={s['med_wall_s']:.1f}s | mix={s['search_mix']}"
        )
    print("\n=== PART E PAIRED BOOTSTRAP CIs ===")
    for pr in paired_rows:
        print(f"  {pr['comparison']:45s} (n={pr['n_q']:2d}): {pr['diff_ci']}")


if __name__ == "__main__":
    main()
