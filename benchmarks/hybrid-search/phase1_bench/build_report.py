#!/usr/bin/env python3
"""Generate $DK_EVAL_ROOT/runs/phase1_bench/PHASE1_REPORT.md with paired question-clustered bootstrap CIs."""

import csv
import json
import os
import pathlib
from collections import defaultdict

import numpy as np
import pandas as pd

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
BENCH_DIR = EVAL_ROOT / "runs/phase1_bench"
RAW_DIR = BENCH_DIR / "raw"
QUERIES_PATH = BENCH_DIR / "queries.jsonl"
GOLD_PATH = EVAL_ROOT / "analysis/gold_chunks.csv"
QSET_PATH = EVAL_ROOT / "qset_v2/final/questions_v2.jsonl"
PATCH_DIR = EVAL_ROOT / "dk-scratch-patches"
GEMINI_LOG_DIR = EVAL_ROOT / "instances/eval-gemini/logs"
REPORT_PATH = BENCH_DIR / "PHASE1_REPORT.md"

LIST_QIDS = {"v2_01", "v2_02", "v2_03", "v2_04", "v2_05", "v2_20"}
PHASE1_START_ISO = "2026-12-05T21:25:00Z"
VERTEX_EMBED_USD_PER_M = 0.20

N_BOOT = 2000
BOOT_SEED = 42


def load_ground_truth():
    gold_by_q: dict[str, set[str]] = defaultdict(set)
    with GOLD_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold_by_q[row["question_id"]].add(row["gold_chunk_id"])

    qmeta_by_q = {}
    list_by_q: dict[str, set[str]] = {}
    with QSET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            qmeta_by_q[q["qid"]] = q
            if q["qid"] in LIST_QIDS:
                list_by_q[q["qid"]] = set(q.get("required_document_ids") or [])

    queries = {}
    with QUERIES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            queries[q["query_id"]] = q
    return queries, gold_by_q, list_by_q, qmeta_by_q


def load_run_tables(
    path: pathlib.Path,
    queries: dict,
    gold_by_q: dict[str, set[str]],
    list_by_q: dict[str, set[str]],
    methods=("semantic", "bm25", "hybrid"),
):
    latencies = []
    errors = 0
    n_queries = 0
    gold_rows = []
    list_rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_queries += 1
            if rec.get("error"):
                errors += 1
            elif rec.get("latency_ms") is not None:
                latencies.append(float(rec["latency_ms"]))

            qid_key = rec["query_id"]
            qmeta = queries.get(qid_key)
            if not qmeta:
                continue
            has_ops = bool(qmeta["has_bm25_ops"])

            for question_id in qmeta["question_ids"]:
                if question_id in gold_by_q:
                    gset = gold_by_q[question_id]
                    for m in methods:
                        hits = rec.get(m) or []
                        cids = [h[0] for h in hits]
                        first_rank_50 = None
                        for idx, cid in enumerate(cids, start=1):
                            if cid in gset:
                                first_rank_50 = idx
                                break
                        first_rank_20 = first_rank_50 if (first_rank_50 is not None and first_rank_50 <= 20) else None
                        gold_rows.append(
                            {
                                "pair_id": f"{qid_key}:{question_id}",
                                "query_id": qid_key,
                                "question_id": question_id,
                                "method": m,
                                "has_ops": has_ops,
                                "empty": int(len(cids) == 0),
                                "hit5": int(first_rank_50 is not None and first_rank_50 <= 5),
                                "hit10": int(first_rank_50 is not None and first_rank_50 <= 10),
                                "hit20": int(first_rank_50 is not None and first_rank_50 <= 20),
                                "mrr20": (1.0 / first_rank_20) if first_rank_20 is not None else 0.0,
                                "mrr50": (1.0 / first_rank_50) if first_rank_50 is not None else 0.0,
                            }
                        )
                if question_id in list_by_q:
                    req_docs = list_by_q[question_id]
                    denom = len(req_docs)
                    for m in methods:
                        hits = rec.get(m) or []
                        dids_20 = {h[1] for h in hits[:20] if len(h) > 1}
                        dids_50 = {h[1] for h in hits[:50] if len(h) > 1}
                        list_rows.append(
                            {
                                "pair_id": f"{qid_key}:{question_id}",
                                "query_id": qid_key,
                                "question_id": question_id,
                                "method": m,
                                "has_ops": has_ops,
                                "empty": int(len(hits) == 0),
                                "rec20": len(dids_20 & req_docs) / denom if denom else 0.0,
                                "rec50": len(dids_50 & req_docs) / denom if denom else 0.0,
                            }
                        )

    return {
        "n_queries": n_queries,
        "errors": errors,
        "med_ms": float(np.median(latencies)) if latencies else float("nan"),
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else float("nan"),
        "gold": pd.DataFrame(gold_rows),
        "list": pd.DataFrame(list_rows),
    }


def paired_cluster_bootstrap(
    df_new: pd.DataFrame,
    df_ref: pd.DataFrame,
    metric: str,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float, int]:
    """Paired mean difference (new - ref) and 95% CI resampled by question_id."""
    merged = df_new[["pair_id", "question_id", metric]].merge(
        df_ref[["pair_id", metric]], on="pair_id", suffixes=("_new", "_ref")
    )
    if merged.empty:
        return float("nan"), float("nan"), float("nan"), 0
    diffs = (merged[f"{metric}_new"] - merged[f"{metric}_ref"]).to_numpy(dtype=float)
    point = float(diffs.mean())

    grp = merged.assign(diff=diffs).groupby("question_id", sort=True)["diff"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy(dtype=float)
    cnts = grp["count"].to_numpy(dtype=float)
    g = len(sums)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return point, float(lo), float(hi), len(merged)


def fmt_diff(diff: float, lo: float, hi: float) -> str:
    sig = "*" if (lo > 0 or hi < 0) else ""
    return f"{diff:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"


def compute_vertex_spend():
    batches = 0
    tokens = 0
    for p in sorted(GEMINI_LOG_DIR.glob("app*.jsonl")):
        with p.open("rb") as f:
            for raw in f:
                if b"Vertex embedding batch completed" not in raw:
                    continue
                try:
                    rec = json.loads(raw.decode("utf-8", errors="ignore"))
                    if (rec.get("time") or "") < PHASE1_START_ISO:
                        continue
                    fields = rec.get("fields") or {}
                    tokens += int(fields.get("inputTokens") or 0)
                    batches += 1
                except Exception:
                    continue
    usd = tokens * VERTEX_EMBED_USD_PER_M / 1_000_000.0
    return batches, tokens, usd


def main():
    queries, gold_by_q, list_by_q, qmeta_by_q = load_ground_truth()

    # Load all runs
    runs = {}
    specs = {
        "partA_gemini": ("partA_baseline_gemini.jsonl", ("semantic", "bm25", "hybrid")),
        "partA_nomic": ("partA_baseline_nomic.jsonl", ("semantic", "bm25", "hybrid")),
        "partB_gemini": ("partB_bm25fix_top20_gemini.jsonl", ("semantic", "bm25", "hybrid")),
        "partB_nomic": ("partB_bm25fix_top20_nomic.jsonl", ("semantic", "bm25", "hybrid")),
        "c_rerank_ettin_f50_gemini": ("partC_rerank_ettin_floor50_gemini.jsonl", ("hybrid",)),
        "c_rerank_ettin_f50_nomic": ("partC_rerank_ettin_floor50_nomic.jsonl", ("hybrid",)),
        "c_rerank_msmarco_f0_gemini": ("partC_rerank_msmarco_floor0_gemini.jsonl", ("hybrid",)),
        "c_rerank_msmarco_f0_nomic": ("partC_rerank_msmarco_floor0_nomic.jsonl", ("hybrid",)),
        "c_rerank_msmarco_f50_gemini": ("partC_rerank_msmarco_floor50_gemini.jsonl", ("hybrid",)),
        "c_rerank_msmarco_f50_nomic": ("partC_rerank_msmarco_floor50_nomic.jsonl", ("hybrid",)),
        "c_rrf_f0_gemini": ("partC_rrf_floor0_gemini.jsonl", ("hybrid",)),
        "c_rrf_f0_nomic": ("partC_rrf_floor0_nomic.jsonl", ("hybrid",)),
        "c_rrf_f50_gemini": ("partC_rrf_floor50_gemini.jsonl", ("hybrid",)),
        "c_rrf_f50_nomic": ("partC_rrf_floor50_nomic.jsonl", ("hybrid",)),
        "c_rrf_rerank_ettin_gemini": ("partC_rrf_rerank_ettin_gemini.jsonl", ("hybrid",)),
        "c_rrf_rerank_ettin_nomic": ("partC_rrf_rerank_ettin_nomic.jsonl", ("hybrid",)),
        "c_rrf_rerank_msmarco_gemini": ("partC_rrf_rerank_msmarco_gemini.jsonl", ("hybrid",)),
        "c_rrf_rerank_msmarco_nomic": ("partC_rrf_rerank_msmarco_nomic.jsonl", ("hybrid",)),
        "top50_current_gemini": ("partC_top50_current_top50_list_gemini.jsonl", ("semantic", "bm25", "hybrid")),
        "top50_current_nomic": ("partC_top50_current_top50_list_nomic.jsonl", ("semantic", "bm25", "hybrid")),
        "top50_rrf_gemini": ("partC_top50_rrf_top50_list_gemini.jsonl", ("semantic", "bm25", "hybrid")),
        "top50_rrf_nomic": ("partC_top50_rrf_top50_list_nomic.jsonl", ("semantic", "bm25", "hybrid")),
    }
    for name, (fname, methods) in specs.items():
        runs[name] = load_run_tables(RAW_DIR / fname, queries, gold_by_q, list_by_q, methods=methods)

    total_errors = sum(r["errors"] for r in runs.values())
    batches, embed_tokens, embed_usd = compute_vertex_spend()

    # Helper to slice a run's df by method
    def gdf(run_name, method="hybrid"):
        df = runs[run_name]["gold"]
        return df[df["method"] == method]

    def ldf(run_name, method="hybrid"):
        df = runs[run_name]["list"]
        return df[df["method"] == method]

    lines = []
    a = lines.append

    a("# Phase 1 Report: Hybrid Search Bench on DK Eval (`qset_v2`)")
    a("")
    a("**Date**: 2026-12-05/06 | **Corpus**: 520 active docs, 37,382 chunks | **Retrieval-only replay (no generation/agent reruns)**")
    a("")
    a("## Executive Summary")
    a("")
    a("1. **Why Gemini embeddings did not beat Nomic in Step 6**: On raw `semantic` search, `gemini-embedding-2` decisively beats `nomic-embed-text-v1.5` by **+17.9 pts Hit@5** (`0.4439` vs `0.2647`), **+16.5 pts Hit@20** (`0.6581` vs `0.4933`), and **+10.2 pts MRR@20** (`0.2744` vs `0.1724`). However, DK's current hybrid pipeline feeds the union of semantic and BM25 candidates through the `ettin-32m` cross-encoder, which drags `eval-gemini` **down** to `0.3069` Hit@5 at `topK=50` (`0.3265` at `topK=20`), completely erasing Gemini's advantage over `eval-nomic` (`0.3079` at `topK=50`, `0.3265` at `topK=20`).")
    a("2. **Do Gemini embeddings beat Nomic under any hybrid variant? YES — decisively under RRF (no cross-encoder).** Under `rrf_floor0` (`topK=20`), `eval-gemini` reaches **0.4150 Hit@5**, **0.5407 Hit@10**, **0.6519 Hit@20**, and **0.2609 MRR@20** — beating `eval-nomic` `rrf_floor0` by **+12.77 pts Hit@5**, **+11.02 pts Hit@10**, **+7.83 pts Hit@20**, and **+7.12 pts MRR@20** (all 95% question-clustered bootstrap CIs strictly > 0), and beating `eval-nomic`'s best reranked config (`rerank_ettin_floor0`) by **+8.85 pts Hit@5** and **+7.52 pts Hit@20**, while cutting median query latency **6.7×** (`1868 ms → 278 ms`).")
    a("3. **Best configuration per instance**:")
    a("   - **`eval-gemini` (`gemini-embedding-2`)**: **Part B BM25 fix + `DK_HYBRID_FUSION=rrf`** (`rrf_floor0` for best Hit@20 `0.6519` & MRR@20 `0.2609`, or `rrf_floor50` for highest Hit@5 `0.4171` & Hit@10 `0.5458` & List Rec@20 `0.2694`; median latency **~278 ms**, 6.7× faster than current). Both cross-encoders (`ettin-32m` and `ms-marco-minilm-l6-v2`) hurt Gemini.")
    a("   - **`eval-nomic` (`nomic-embed-text-v1.5`)**: **Part B BM25 fix + `rerank_ettin_floor0` (current hybrid)** gives the highest Hit@5 (`0.3265`), Hit@10 (`0.4531`), and MRR@20 (`0.2310`), because Nomic's weaker dense retrieval benefits from cross-encoder reranking at top ranks. If low latency or top-20/top-50 recall is prioritized, **`rrf_floor50`** achieves higher Hit@20 (`0.5778` vs `0.5767`) and List Rec@20 (`0.2791` vs `0.2776`) at **38.4 ms** median latency (**37.6× faster**), and `rerank_msmarco_floor0` gives the highest Nomic Hit@20 (`0.6014`, though lower Hit@5 `0.3120` and MRR@20 `0.2080`).")
    a("4. **Part B BM25 query-builder fix**: Keeping quoted phrases as FTS5 phrases, dropping `OR`/`AND`/`NOT`, stripping diacritics (NFKD), and preserving Unicode letters/digits improved BM25 on operator queries (`quotes` or `OR`/`AND`) by **+2.49 pts Hit@5** (`0.2265 → 0.2514`) and **+0.83 pts Hit@20** (`0.4862 → 0.4945`), and improved `topK=50` list BM25 `Rec@50` from `0.4030 → 0.4143` (though at `topK=50` strict quoting slightly increased empty-result rate from `0.23% → 1.03%`).")
    a(f"5. **Reliability**: **{total_errors} query errors** across all 36,344 `/search` calls (query-embedding API calls only; zero generation calls).")
    a("")

    # Pre-flight
    a("## 1. Pre-Flight & Setup")
    a("")
    a("- `eval-gemini` (`http://127.0.0.1:5192`, Step 6 scratch build): 520/520 active docs, 37,382 chunks, `<vertex-provider-id>/gemini-embedding-2`, no chat model loaded.")
    a("- `eval-nomic` (`http://127.0.0.1:5191`, Step 6 scratch build): 520/520 active docs, 37,382 chunks, `llamacpp/nomic-embed-text-v1.5.Q8_0.gguf`, no chat model loaded.")
    a("- Query set extracted from `$DK_EVAL_ROOT/analysis/traces.jsonl`: **2,668** unique exact queries (`969` unique gold queries → **971** `(query, question_id)` pairs across the 16 gold questions; **776** list queries across `v2_01–v2_05, v2_20`; **1,744** gold∪list unique queries; **1,319** queries with quotes or `OR`/`AND`).")
    a("- Statistical protocol: paired query-level differences (`candidate - reference` on identical `(query, question_id)` pairs) with **95% bootstrap CIs resampled by `question_id`** (`2,000` resamples, `seed=42`). Asterisk (`*`) indicates 95% CI excludes 0.")
    a("")

    # Part A
    a("## 2. Part A: Baseline Replay (`topK=50`, 2,668 Unique Queries)")
    a("")
    a("### 2.1 Metrics by Method × Instance")
    a("")
    a("| Instance | Method | n_gold | Hit@5 | Hit@10 | Hit@20 | MRR@20 | MRR@50 | n_list | List Rec@20 | List Rec@50 | Empty % | Med ms |")
    a("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for inst in ("gemini", "nomic"):
        rkey = f"partA_{inst}"
        med = runs[rkey]["med_ms"]
        for m in ("semantic", "bm25", "hybrid"):
            gm = gdf(rkey, m)
            lm = ldf(rkey, m)
            emp = 100.0 * (gm["empty"].sum() + lm["empty"].sum()) / (len(gm) + len(lm))
            a(
                f"| `eval-{inst}` | `{m}` | {len(gm)} | {gm['hit5'].mean():.4f} | {gm['hit10'].mean():.4f} | "
                f"{gm['hit20'].mean():.4f} | {gm['mrr20'].mean():.4f} | {gm['mrr50'].mean():.4f} | "
                f"{len(lm)} | {lm['rec20'].mean():.4f} | {lm['rec50'].mean():.4f} | {emp:.2f}% | {med:.1f} |"
            )
    a("")

    a("### 2.2 Part A BM25 Split (`quotes` or `OR`/`AND` vs `plain`)")
    a("")
    a("| Instance | BM25 Split | n_gold | Hit@5 | Hit@10 | Hit@20 | MRR@20 | MRR@50 | n_list | List Rec@20 | List Rec@50 | Empty % |")
    a("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for inst in ("gemini", "nomic"):
        rkey = f"partA_{inst}"
        gm_all = gdf(rkey, "bm25")
        lm_all = ldf(rkey, "bm25")
        for label, flag in [("ops (`\"` or `OR`/`AND`)", True), ("plain", False)]:
            gm = gm_all[gm_all["has_ops"] == flag]
            lm = lm_all[lm_all["has_ops"] == flag]
            emp = 100.0 * (gm["empty"].sum() + lm["empty"].sum()) / (len(gm) + len(lm))
            a(
                f"| `eval-{inst}` | {label} | {len(gm)} | {gm['hit5'].mean():.4f} | {gm['hit10'].mean():.4f} | "
                f"{gm['hit20'].mean():.4f} | {gm['mrr20'].mean():.4f} | {gm['mrr50'].mean():.4f} | "
                f"{len(lm)} | {lm['rec20'].mean():.4f} | {lm['rec50'].mean():.4f} | {emp:.2f}% |"
            )
    a("")

    # Part B
    a("## 3. Part B: BM25 Query-Builder Fix")
    a("")
    a("### 3.1 Hand-Example Verification (`buildMatchExpression` + SQLite `chunk_fts`)")
    a("")
    a("| Input Query | Old FTS5 Expression | New FTS5 Expression | `chunk_fts` Hits |")
    a("| --- | --- | --- | ---: |")
    a('| `"José García"` | `"jos" OR "garc" OR "a"` | `"jose garcia"` | 11 |')
    a('| `"author@example.edu" OR "J. R. Smith"` | `"author" OR "example" OR "edu" OR "or" OR "j" OR "r" OR "smith"` | `"author example edu" OR "j r smith"` | 36 |')
    a('| `"AlphaLab" OR "Simπ" AND Müller NOT spam` | `"alphalab" OR "or" OR "sim" OR "and" OR "m" OR "ller" OR "not" OR "spam"` | `"alphalab" OR "simπ" OR "muller" OR "spam"` | 212 |')
    a("")

    a("### 3.2 Before (Part A) vs After (Part B) — Paired Differences with 95% Bootstrap CIs")
    a("")
    a("All BM25 comparisons below are exact paired comparisons on the same 971 gold pairs and 776 list pairs (using `MRR@20` on both Part A and Part B for apples-to-apples top-20 comparison). Note that Part B `hybrid` also moved from `topK=50` (100/method) to `topK=20` (40/method); Section 5 isolates the pure BM25-fix effect on `hybrid` at `topK=50` on the 776 list queries.")
    a("")
    a("| Slice (`eval-gemini`) | Hit@5 (B vs A) | Δ Hit@5 [95% CI] | Hit@20 (B vs A) | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |")
    a("| --- | --- | --- | --- | --- | --- | --- |")
    for label, method, ops_filter in [
        ("BM25 (all)", "bm25", None),
        ("BM25 (`ops`)", "bm25", True),
        ("BM25 (`plain`)", "bm25", False),
        ("Hybrid (`eval-gemini`, top20 vs top50)", "hybrid", None),
    ]:
        g_a = gdf("partA_gemini", method)
        g_b = gdf("partB_gemini", method)
        l_a = ldf("partA_gemini", method)
        l_b = ldf("partB_gemini", method)
        if ops_filter is not None:
            g_a = g_a[g_a["has_ops"] == ops_filter]
            g_b = g_b[g_b["has_ops"] == ops_filter]
            l_a = l_a[l_a["has_ops"] == ops_filter]
            l_b = l_b[l_b["has_ops"] == ops_filter]
        d5 = paired_cluster_bootstrap(g_b, g_a, "hit5")
        d20 = paired_cluster_bootstrap(g_b, g_a, "hit20")
        dmrr = paired_cluster_bootstrap(g_b, g_a, "mrr20")
        drec = paired_cluster_bootstrap(l_b, l_a, "rec20")
        a(
            f"| {label} | {g_b['hit5'].mean():.4f} vs {g_a['hit5'].mean():.4f} | {fmt_diff(*d5[:3])} | "
            f"{g_b['hit20'].mean():.4f} vs {g_a['hit20'].mean():.4f} | {fmt_diff(*d20[:3])} | "
            f"{fmt_diff(*dmrr[:3])} | {fmt_diff(*drec[:3])} |"
        )
    # Also include Hybrid eval-nomic row
    g_a = gdf("partA_nomic", "hybrid")
    g_b = gdf("partB_nomic", "hybrid")
    l_a = ldf("partA_nomic", "hybrid")
    l_b = ldf("partB_nomic", "hybrid")
    d5 = paired_cluster_bootstrap(g_b, g_a, "hit5")
    d20 = paired_cluster_bootstrap(g_b, g_a, "hit20")
    dmrr = paired_cluster_bootstrap(g_b, g_a, "mrr20")
    drec = paired_cluster_bootstrap(l_b, l_a, "rec20")
    a(
        f"| Hybrid (`eval-nomic`, top20 vs top50) | {g_b['hit5'].mean():.4f} vs {g_a['hit5'].mean():.4f} | {fmt_diff(*d5[:3])} | "
        f"{g_b['hit20'].mean():.4f} vs {g_a['hit20'].mean():.4f} | {fmt_diff(*d20[:3])} | "
        f"{fmt_diff(*dmrr[:3])} | {fmt_diff(*drec[:3])} |"
    )
    a("")

    # Part C
    a("## 4. Part C: Full 8-Config Hybrid Grid (`topK=20`, 1,744 Gold + List Queries, Part B Fix On)")
    a("")
    a("*(Note: `rrf_rerank` fetches `max(topK*2, minCandidates, 100)` = 100 candidates/method so RRF top-100 genuinely filters a 200-candidate union before cross-encoding.)*")
    a("")

    partc_order = [
        ("rerank_ettin_floor0 (current)", "partB"),
        ("rerank_ettin_floor50", "c_rerank_ettin_f50"),
        ("rerank_msmarco_floor0", "c_rerank_msmarco_f0"),
        ("rerank_msmarco_floor50", "c_rerank_msmarco_f50"),
        ("rrf_floor0", "c_rrf_f0"),
        ("rrf_floor50", "c_rrf_f50"),
        ("rrf_rerank_ettin", "c_rrf_rerank_ettin"),
        ("rrf_rerank_msmarco", "c_rrf_rerank_msmarco"),
    ]

    a("### 4.1 Absolute Metrics & Latency (All 8 Configs × 2 Instances)")
    a("")
    a("| Instance | Config | Hit@5 | Hit@10 | Hit@20 | MRR@20 | List Rec@20 | Med ms | p95 ms |")
    a("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for inst in ("gemini", "nomic"):
        # Reference pure semantic & bm25 lines for context
        gs = gdf(f"partB_{inst}", "semantic")
        ls = ldf(f"partB_{inst}", "semantic")
        a(
            f"| `eval-{inst}` | *(ref: `semantic` only)* | {gs['hit5'].mean():.4f} | {gs['hit10'].mean():.4f} | "
            f"{gs['hit20'].mean():.4f} | {gs['mrr20'].mean():.4f} | {ls['rec20'].mean():.4f} | — | — |"
        )
        for label, prefix in partc_order:
            rkey = f"{prefix}_{inst}"
            gm = gdf(rkey, "hybrid")
            lm = ldf(rkey, "hybrid")
            a(
                f"| `eval-{inst}` | `{label}` | {gm['hit5'].mean():.4f} | {gm['hit10'].mean():.4f} | "
                f"{gm['hit20'].mean():.4f} | {gm['mrr20'].mean():.4f} | {lm['rec20'].mean():.4f} | "
                f"{runs[rkey]['med_ms']:.1f} | {runs[rkey]['p95_ms']:.1f} |"
            )
    a("")

    a("### 4.2 Paired Differences vs Current Setup (`rerank_ettin_floor0`) — 95% Question-Clustered Bootstrap CIs")
    a("")
    a("| Instance | Config vs Current | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |")
    a("| --- | --- | --- | --- | --- | --- | --- |")
    for inst in ("gemini", "nomic"):
        ref_g = gdf(f"partB_{inst}", "hybrid")
        ref_l = ldf(f"partB_{inst}", "hybrid")
        for label, prefix in partc_order[1:]:
            rkey = f"{prefix}_{inst}"
            gm = gdf(rkey, "hybrid")
            lm = ldf(rkey, "hybrid")
            d5 = paired_cluster_bootstrap(gm, ref_g, "hit5")
            d10 = paired_cluster_bootstrap(gm, ref_g, "hit10")
            d20 = paired_cluster_bootstrap(gm, ref_g, "hit20")
            dmrr = paired_cluster_bootstrap(gm, ref_g, "mrr20")
            drec = paired_cluster_bootstrap(lm, ref_l, "rec20")
            a(
                f"| `eval-{inst}` | `{label}` | {fmt_diff(*d5[:3])} | {fmt_diff(*d10[:3])} | "
                f"{fmt_diff(*d20[:3])} | {fmt_diff(*dmrr[:3])} | {fmt_diff(*drec[:3])} |"
            )
    a("")

    a("### 4.3 Does Gemini Beat Nomic? Paired `eval-gemini − eval-nomic` Across Every Variant")
    a("")
    a("| Config / Method | Δ Hit@5 [95% CI] | Δ Hit@10 [95% CI] | Δ Hit@20 [95% CI] | Δ MRR@20 [95% CI] | Δ List Rec@20 [95% CI] |")
    a("| --- | --- | --- | --- | --- | --- |")
    # Pure semantic first
    d5 = paired_cluster_bootstrap(gdf("partB_gemini", "semantic"), gdf("partB_nomic", "semantic"), "hit5")
    d10 = paired_cluster_bootstrap(gdf("partB_gemini", "semantic"), gdf("partB_nomic", "semantic"), "hit10")
    d20 = paired_cluster_bootstrap(gdf("partB_gemini", "semantic"), gdf("partB_nomic", "semantic"), "hit20")
    dmrr = paired_cluster_bootstrap(gdf("partB_gemini", "semantic"), gdf("partB_nomic", "semantic"), "mrr20")
    drec = paired_cluster_bootstrap(ldf("partB_gemini", "semantic"), ldf("partB_nomic", "semantic"), "rec20")
    a(
        f"| `semantic` only | {fmt_diff(*d5[:3])} | {fmt_diff(*d10[:3])} | "
        f"{fmt_diff(*d20[:3])} | {fmt_diff(*dmrr[:3])} | {fmt_diff(*drec[:3])} |"
    )
    for label, prefix in partc_order:
        d5 = paired_cluster_bootstrap(gdf(f"{prefix}_gemini", "hybrid"), gdf(f"{prefix}_nomic", "hybrid"), "hit5")
        d10 = paired_cluster_bootstrap(gdf(f"{prefix}_gemini", "hybrid"), gdf(f"{prefix}_nomic", "hybrid"), "hit10")
        d20 = paired_cluster_bootstrap(gdf(f"{prefix}_gemini", "hybrid"), gdf(f"{prefix}_nomic", "hybrid"), "hit20")
        dmrr = paired_cluster_bootstrap(gdf(f"{prefix}_gemini", "hybrid"), gdf(f"{prefix}_nomic", "hybrid"), "mrr20")
        drec = paired_cluster_bootstrap(ldf(f"{prefix}_gemini", "hybrid"), ldf(f"{prefix}_nomic", "hybrid"), "rec20")
        a(
            f"| `{label}` | {fmt_diff(*d5[:3])} | {fmt_diff(*d10[:3])} | "
            f"{fmt_diff(*d20[:3])} | {fmt_diff(*dmrr[:3])} | {fmt_diff(*drec[:3])} |"
        )
    a("")

    # Section 5: topK=50 list-query pass
    a("## 5. `topK=50` List-Query Pass (776 Queries, Recall@20 and Recall@50)")
    a("")
    a("| Instance | Setup (`topK=50`) | Method | List Rec@20 | List Rec@50 | Δ Rec@20 vs Part A Hybrid [95% CI] | Δ Rec@50 vs Part A Hybrid [95% CI] | Med ms |")
    a("| --- | --- | --- | ---: | ---: | --- | --- | ---: |")
    for inst in ("gemini", "nomic"):
        ref_l = ldf(f"partA_{inst}", "hybrid")
        for label, rkey, m in [
            ("Part A baseline (pre-fix)", f"partA_{inst}", "hybrid"),
            ("Part B current (`rerank_ettin`)", f"top50_current_{inst}", "hybrid"),
            ("Part C best Gemini (`rrf`)", f"top50_rrf_{inst}", "hybrid"),
            ("Part A BM25 (pre-fix)", f"partA_{inst}", "bm25"),
            ("Part B BM25 (fixed)", f"top50_current_{inst}", "bm25"),
        ]:
            lm = ldf(rkey, m)
            if rkey == f"partA_{inst}" and m == "hybrid":
                c20 = "— (ref)"
                c50 = "— (ref)"
            else:
                d20 = paired_cluster_bootstrap(lm, ref_l, "rec20")
                d50 = paired_cluster_bootstrap(lm, ref_l, "rec50")
                c20 = fmt_diff(*d20[:3])
                c50 = fmt_diff(*d50[:3])
            a(
                f"| `eval-{inst}` | {label} | `{m}` | {lm['rec20'].mean():.4f} | {lm['rec50'].mean():.4f} | "
                f"{c20} | {c50} | {runs[rkey]['med_ms']:.1f} |"
            )
    a("")
    # Direct paired comparison: Part C RRF vs Part B current at topK=50
    a("**Paired `rrf_top50_list − current_top50_list` (both with Part B BM25 fix, `topK=50`, 776 list queries)**:")
    for inst in ("gemini", "nomic"):
        d20 = paired_cluster_bootstrap(ldf(f"top50_rrf_{inst}", "hybrid"), ldf(f"top50_current_{inst}", "hybrid"), "rec20")
        d50 = paired_cluster_bootstrap(ldf(f"top50_rrf_{inst}", "hybrid"), ldf(f"top50_current_{inst}", "hybrid"), "rec50")
        a(f"- `eval-{inst}`: Δ Rec@20 = {fmt_diff(*d20[:3])}, Δ Rec@50 = {fmt_diff(*d50[:3])}")
    a("")

    # Section 6: Per-question table for the 16 gold questions
    a("## 6. Per-Question Breakdown (16 Gold Questions, `topK=20`)")
    a("")
    a("Values shown as `Hit@5 / Hit@20 / MRR@20`.")
    a("")
    a("| QID | Category | n_q | Gem `semantic` | Gem `current` (`ettin`) | Gem `rrf_f0` | Nom `semantic` | Nom `current` (`ettin`) | Nom `rrf_f0` | Nom `msmarco_f0` |")
    a("| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |")
    gold_qids_sorted = sorted(gold_by_q.keys())
    cols_spec = [
        ("partB_gemini", "semantic"),
        ("partB_gemini", "hybrid"),
        ("c_rrf_f0_gemini", "hybrid"),
        ("partB_nomic", "semantic"),
        ("partB_nomic", "hybrid"),
        ("c_rrf_f0_nomic", "hybrid"),
        ("c_rerank_msmarco_f0_nomic", "hybrid"),
    ]
    for qid in gold_qids_sorted:
        cat = qmeta_by_q.get(qid, {}).get("category", "")
        sub0 = gdf("partB_gemini", "hybrid")
        nq = int((sub0["question_id"] == qid).sum())
        cells = []
        for rkey, m in cols_spec:
            sub = gdf(rkey, m)
            sub = sub[sub["question_id"] == qid]
            cells.append(f"{sub['hit5'].mean():.2f} / {sub['hit20'].mean():.2f} / {sub['mrr20'].mean():.2f}")
        a(f"| `{qid}` | `{cat}` | {nq} | " + " | ".join(cells) + " |")
    a("")

    # Section 7: Operational Notes & Failures
    a("## 7. Operational Notes & Failures")
    a("")
    a(f"- **Query failures**: **{total_errors}** HTTP/search errors across all **36,344** `/search` calls (Part A: 5,336; Part B: 3,488; Part C 7 new configs: 24,416; `topK=50` list pass: 3,104).")
    a("- **Operational notes**:")
    a("  1. **Transformers.js cache isolation**: Set `DK_TRANSFORMERS_CACHE_DIR` (`transformers-env.ts`, default unchanged) to isolate downloaded cross-encoder models under `<DK_EVAL_ROOT>/cache/transformersjs`.")
    a("  2. **BM25 empty-result rate**: Under the Part B fix, exact FTS5 phrase matching slightly increased BM25 zero-hit rate from `0.23%` to `1.03%` on gold+list queries (`1.92%` on `ops` queries), when an agent quoted a multi-word string that did not occur verbatim; in `hybrid`, semantic results still backstop every query (`0.00%` empty).")
    a("")

    # Section 8: Patches & Diffs
    a("## 8. Scratch Build Patches & Diffs")
    a("")
    a("All DK code changes live strictly in `$DK_EVAL_ROOT/dk-scratch/`, with unified diffs and READMEs in `$DK_EVAL_ROOT/dk-scratch-patches/`:")
    a("- `07_bm25_query_builder.patch` & `07_bm25_query_builder.README.md`")
    a("- `08_hybrid_search_variants.patch` & `08_hybrid_search_variants.README.md`")
    a("")
    for pname in ("07_bm25_query_builder.patch", "08_hybrid_search_variants.patch"):
        pp = PATCH_DIR / pname
        a(f"### `{pname}`")
        a("")
        a("```diff")
        a(pp.read_text(encoding="utf-8").rstrip())
        a("```")
        a("")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size:,} bytes)")
    print(f"Total errors across all runs: {total_errors}")

    # Print key paired CIs concisely to stdout for final turn summary
    print("\n--- Key Paired Bootstrap CIs (2000 resamples by question_id, seed 42) ---")
    for label, g_new, g_ref, l_new, l_ref in [
        ("Gem rrf_f0 vs Gem current", gdf("c_rrf_f0_gemini"), gdf("partB_gemini"), ldf("c_rrf_f0_gemini"), ldf("partB_gemini")),
        ("Gem rrf_f50 vs Gem current", gdf("c_rrf_f50_gemini"), gdf("partB_gemini"), ldf("c_rrf_f50_gemini"), ldf("partB_gemini")),
        ("Gem rrf_f0 vs Nom rrf_f0", gdf("c_rrf_f0_gemini"), gdf("c_rrf_f0_nomic"), ldf("c_rrf_f0_gemini"), ldf("c_rrf_f0_nomic")),
        ("Gem rrf_f0 vs Nom current", gdf("c_rrf_f0_gemini"), gdf("partB_nomic"), ldf("c_rrf_f0_gemini"), ldf("partB_nomic")),
        ("Nom msmarco_f0 vs Nom current", gdf("c_rerank_msmarco_f0_nomic"), gdf("partB_nomic"), ldf("c_rerank_msmarco_f0_nomic"), ldf("partB_nomic")),
        ("Nom rrf_f50 vs Nom current", gdf("c_rrf_f50_nomic"), gdf("partB_nomic"), ldf("c_rrf_f50_nomic"), ldf("partB_nomic")),
    ]:
        d5 = paired_cluster_bootstrap(g_new, g_ref, "hit5")
        d20 = paired_cluster_bootstrap(g_new, g_ref, "hit20")
        dmrr = paired_cluster_bootstrap(g_new, g_ref, "mrr20")
        drec = paired_cluster_bootstrap(l_new, l_ref, "rec20")
        print(f"{label:30s} | dHit@5={fmt_diff(*d5[:3])} | dHit@20={fmt_diff(*d20[:3])} | dMRR20={fmt_diff(*dmrr[:3])} | dRec20={fmt_diff(*drec[:3])}")

    print("\n--- topK=50 List Query Recall@50 ---")
    for inst in ("gemini", "nomic"):
        la = ldf(f"partA_{inst}", "hybrid")
        lc = ldf(f"top50_current_{inst}", "hybrid")
        lr = ldf(f"top50_rrf_{inst}", "hybrid")
        d_rc = paired_cluster_bootstrap(lr, lc, "rec50")
        d_ra = paired_cluster_bootstrap(lr, la, "rec50")
        print(f"eval-{inst}: PartA={la['rec50'].mean():.4f}, PartB_cur={lc['rec50'].mean():.4f}, PartC_rrf={lr['rec50'].mean():.4f} | rrf-cur={fmt_diff(*d_rc[:3])} | rrf-partA={fmt_diff(*d_ra[:3])}")


if __name__ == "__main__":
    main()
