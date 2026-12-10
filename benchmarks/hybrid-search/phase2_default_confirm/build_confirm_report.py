#!/usr/bin/env python3
"""Build $DK_EVAL_ROOT/runs/phase2_default_confirm/REPORT.md for D4, F1, E1, F2, and pooled E1+F2 (4 passes)."""

import json
import os
import pathlib

import numpy as np
import pandas as pd

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
V2_FINAL = EVAL_ROOT / "runs/v2_final"
E2E_DIR = EVAL_ROOT / "runs/phase1b_e2e"
CONF_DIR = EVAL_ROOT / "runs/phase2_default_confirm"
REPORT_PATH = CONF_DIR / "REPORT.md"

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


def paired_q_ci(m_new: dict[str, float], m_ref: dict[str, float]):
    common = sorted(set(m_new) & set(m_ref))
    diffs = np.array([m_new[q] - m_ref[q] for q in common], dtype=float)
    pt, lo, hi = boot_mean_ci(diffs)
    return pt, lo, hi, len(common)


def fmt_ci(pt: float, lo: float, hi: float, signed: bool = False) -> str:
    if signed:
        sig = "*" if (lo > 0 or hi < 0) else ""
        return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"
    return f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"


def load_arm_df(resp_path: pathlib.Path, grade_path: pathlib.Path, arms: set[str]) -> pd.DataFrame:
    rmap = {}
    for ln in resp_path.open():
        if ln.strip():
            r = json.loads(ln)
            if r["arm"] in arms:
                rmap[(r["arm"], int(r["pass_idx"]), r["qid"])] = r
    gmap = {}
    for ln in grade_path.open():
        if ln.strip():
            g = json.loads(ln)
            if g["arm"] in arms:
                gmap[(g["arm"], int(g["pass_idx"]), g["qid"])] = g
    rows = []
    for k, r in sorted(rmap.items()):
        arm, p_idx, qid = k
        g = gmap.get(k, {})
        lm = g.get("list_metrics") or {}
        rows.append(
            {
                "arm": arm,
                "pass_idx": p_idx,
                "qid": qid,
                "category": r["category"],
                "status": r["status"],
                "is_429": (r["status"] == "error" and "429" in str(r.get("error") or "")),
                "score": float(g.get("key_fact_score") or 0.0),
                "list_recall": lm.get("extracted_recall") if lm else np.nan,
                "cost_cached": float(r.get("cost_with_cache_usd") or 0.0),
                "judge_cost": float(g.get("judge_cost_with_cache_usd") or 0.0),
                "wall_time_s": float(r.get("wall_time_s") or 0.0),
            }
        )
    return pd.DataFrame(rows)


def main():
    df_d4 = load_arm_df(V2_FINAL / "responses_v2.jsonl", V2_FINAL / "grades_v2.jsonl", {"D4"})
    df_e1 = load_arm_df(E2E_DIR / "responses_e2e.jsonl", E2E_DIR / "grades_e2e.jsonl", {"E1"})
    df_f = load_arm_df(CONF_DIR / "responses_f.jsonl", CONF_DIR / "grades_f.jsonl", {"F1", "F2"})

    df_all = pd.concat([df_d4, df_e1, df_f], ignore_index=True)
    # Also create pooled E1+F2 (4 passes)
    df_e1f2 = df_all[df_all["arm"].isin(["E1", "F2"])].copy()
    df_e1f2["arm"] = "E1+F2"
    df_full = pd.concat([df_all, df_e1f2], ignore_index=True)

    # Spend ledger for confirmation run
    gen_usd, judge_usd = 0.0, 0.0
    for ln in (CONF_DIR / "spend_ledger.jsonl").open():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        c = float(rec.get("cost_with_cache_usd") or 0.0)
        if "judge" in (rec.get("source") or ""):
            judge_usd += c
        else:
            gen_usd += c

    arm_order = ["D4", "F1", "E1", "F2", "E1+F2"]
    arm_desc = {
        "D4": "Step 6 baseline (`rerank+ettin`, pre-fix, 2p)",
        "F1": "`rerank+ettin` + BM25 fix (2p)",
        "E1": "`rrf w=2` + BM25 fix (p1–2)",
        "F2": "`rrf w=2` + BM25 fix (p3–4)",
        "E1+F2": "`rrf w=2` + BM25 fix (pooled 4p)",
    }

    qmeans = {}
    qmeans_raw = {}
    qlist_hl = {}
    qlist_6 = {}
    summaries = []

    for arm in arm_order:
        sub_all = df_full[df_full["arm"] == arm]
        sub = sub_all[~sub_all["is_429"]]

        qm = sub.groupby("qid")["score"].mean().to_dict()
        qm_raw = sub_all.groupby("qid")["score"].mean().to_dict()
        qmeans[arm] = qm
        qmeans_raw[arm] = qm_raw

        pt, lo, hi = boot_mean_ci(np.array([qm[q] for q in sorted(qm)]))
        pt_raw = float(np.mean(list(qm_raw.values())))

        hl_map = sub[sub["qid"].isin(HEADLINE_LIST_QIDS)].groupby("qid")["list_recall"].mean().to_dict()
        l6_map = sub[sub["qid"].isin(LIST6_QIDS)].groupby("qid")["list_recall"].mean().to_dict()
        qlist_hl[arm] = hl_map
        qlist_6[arm] = l6_map

        hl_pt, hl_lo, hl_hi = boot_mean_ci(np.array([hl_map[q] for q in sorted(hl_map)]))
        l6_pt = float(np.mean(list(l6_map.values())))

        summaries.append(
            {
                "arm": arm,
                "desc": arm_desc[arm],
                "n_ok": int(len(sub)),
                "n_tot": int(len(sub_all)),
                "n_429": int(sub_all["is_429"].sum()),
                "kf_ci": fmt_ci(pt, lo, hi, False),
                "kf_raw": pt_raw,
                "hl_rec": hl_pt,
                "hl_rec_ci": fmt_ci(hl_pt, hl_lo, hl_hi, False),
                "l6_rec": l6_pt,
                "cost_q": float(sub["cost_cached"].mean()),
                "med_wall": float(sub["wall_time_s"].median()),
            }
        )

    comp_specs = [
        ("(E1+F2, 4p) − D4 (total gain: BM25 fix + RRF w=2)", "E1+F2", "D4"),
        ("(E1+F2, 4p) − F1 (pure RRF w=2 vs ettin-32m)", "E1+F2", "F1"),
        ("F1 − D4 (pure BM25 fix under ettin-32m)", "F1", "D4"),
        ("F2 (p3–4) − D4", "F2", "D4"),
        ("F2 (p3–4) − F1", "F2", "F1"),
        ("F2 (p3–4) − E1 (p1–2) (pass-pair stability)", "F2", "E1"),
    ]
    comp_rows = []
    for label, a_new, a_ref in comp_specs:
        d_kf = paired_q_ci(qmeans[a_new], qmeans[a_ref])
        d_hl = paired_q_ci(qlist_hl[a_new], qlist_hl[a_ref])
        d_l6 = paired_q_ci(qlist_6[a_new], qlist_6[a_ref])
        comp_rows.append(
            {
                "label": label,
                "n_q": d_kf[3],
                "kf_ci": fmt_ci(*d_kf[:3], True),
                "hl_ci": fmt_ci(*d_hl[:3], True),
                "l6_ci": fmt_ci(*d_l6[:3], True),
            }
        )

    L = []
    a = L.append
    a("# Phase 2 Default-Mode Confirmation Report (`F1`, `F2`, `E1+F2` vs `D4`)")
    a("")
    a("**Date**: 2026-12-06 | **Instance**: `eval-gemini` (`gemini-embedding-2`, 520 docs) | **Model**: `gemini-4-hydrogen` default mode (`tools off`, `rag_top_k=15`, `reasoning=8192`) | **Grader**: `gemini-3.5-flash` (v2)")
    a("")
    a("## 1. Per-Arm Summary (All 33 Questions)")
    a("")
    a("*(One run, `F1:p1:v2_01`, hit a transient Vertex `429` error; `F1:p2:v2_01` succeeded, so non-429 question means cover all 33/33 questions. Both non-429 and raw all-run means are shown.)*")
    a("")
    a("| Arm | Setup | `n_ok/n_tot` (429) | Key-Fact Score [95% CI] | Raw Mean | List Rec HL-7 [95% CI] | List Rec L-6 | Cost/q | Med Wall (s) |")
    a("| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |")
    for s in summaries:
        a(
            f"| **{s['arm']}** | {s['desc']} | {s['n_ok']}/{s['n_tot']} ({s['n_429']}) | "
            f"**{s['kf_ci']}** | {s['kf_raw']:.4f} | {s['hl_rec_ci']} | {s['l6_rec']:.4f} | "
            f"${s['cost_q']:.3f} | {s['med_wall']:.1f} |"
        )
    a("")

    a("## 2. Paired Differences Over Questions (95% Bootstrap CIs, 2,000 Resamples, Seed 42)")
    a("")
    a("| Comparison | `n_q` | Δ Key-Fact Score [95% CI] | Δ List Rec HL-7 (`n=7`) [95% CI] | Δ List Rec L-6 (`n=6`) [95% CI] |")
    a("| --- | ---: | --- | --- | --- |")
    for c in comp_rows:
        a(f"| {c['label']} | {c['n_q']} | **{c['kf_ci']}** | {c['hl_ci']} | {c['l6_ci']} |")
    a("")

    a("## 3. Category-Level Key-Fact Scores")
    a("")
    q_to_cat = df_d4.drop_duplicates("qid").set_index("qid")["category"].to_dict()
    a("| Category | `n_q` | `D4` | `F1` | `E1` | `F2` | **`E1+F2` (4p)** | Δ `F1−D4` | Δ `(E1+F2)−F1` | Δ `(E1+F2)−D4` |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cat in CATEGORIES:
        cqs = sorted(q for q, c in q_to_cat.items() if c == cat)
        vals = {arm: float(np.mean([qmeans[arm][q] for q in cqs])) for arm in arm_order}
        a(
            f"| `{cat}` | {len(cqs)} | {vals['D4']:.3f} | {vals['F1']:.3f} | {vals['E1']:.3f} | {vals['F2']:.3f} | "
            f"**{vals['E1+F2']:.3f}** | {vals['F1']-vals['D4']:+.3f} | {vals['E1+F2']-vals['F1']:+.3f} | {vals['E1+F2']-vals['D4']:+.3f} |"
        )
    a("")

    a("## 4. Per-Question Key-Fact Scores (All 33 Questions)")
    a("")
    a("| QID | Category | `D4` (2p) | `F1` (2p) | `E1` (2p) | `F2` (2p) | **`E1+F2` (4p)** | Δ `(E1+F2)−D4` | Δ `(E1+F2)−F1` |")
    a("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for qid in sorted(q_to_cat.keys()):
        cat = q_to_cat[qid]
        a(
            f"| `{qid}` | `{cat}` | {qmeans['D4'][qid]:.2f} | {qmeans['F1'][qid]:.2f} | "
            f"{qmeans['E1'][qid]:.2f} | {qmeans['F2'][qid]:.2f} | **{qmeans['E1+F2'][qid]:.2f}** | "
            f"{qmeans['E1+F2'][qid]-qmeans['D4'][qid]:+.2f} | {qmeans['E1+F2'][qid]-qmeans['F1'][qid]:+.2f} |"
        )
    a("")

    a("## 5. Operational Notes")
    a("")
    a("- **Errors**: 1/132 (`F1:p1:v2_01`, Vertex 429). `F1:p2:v2_01` and all 66/66 `F2` runs succeeded with 0 errors.")

    REPORT_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size:,} bytes)\n")
    print("=== PER-ARM SUMMARY ===")
    for s in summaries:
        print(
            f"{s['arm']:6s} | ok={s['n_ok']:3d}/{s['n_tot']:3d} | KF={s['kf_ci']} (raw={s['kf_raw']:.4f}) | "
            f"HL7={s['hl_rec']:.4f} L6={s['l6_rec']:.4f} | $/q=${s['cost_q']:.3f} | med_wall={s['med_wall']:.1f}s"
        )
    print("\n=== PAIRED DIFFERENCES (2000 bootstrap resamples by question, seed 42) ===")
    for c in comp_rows:
        print(f"  {c['label']:52s} | dKF={c['kf_ci']} | dHL7={c['hl_ci']} | dL6={c['l6_ci']}")


if __name__ == "__main__":
    main()
