from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from .v2_config import V2Context
from .v2_grader import CorpusMatcher, compute_list_metrics, grade_single_answer
from .vertex_judge import VertexJudgeClient


def _fake_cited_sources(ctx: V2Context, fids: list[str]) -> list[dict[str, Any]]:
    out = []
    for f in fids:
        p = ctx.papers_by_file_id[f]
        out.append({"documentId": p.document_id, "file_id": p.file_id, "paper_title": p.title})
    return out


def _pick_false_positive(ctx: V2Context, q: dict[str, Any]) -> str:
    forbidden = (
        set(q.get("required_file_ids") or [])
        | set(q.get("acceptable_file_ids") or [])
        | set(q.get("must_not_file_ids") or [])
    )
    for p in ctx.papers:
        if p.file_id not in forbidden and p.year and len(p.title) >= 25:
            return p.file_id
    raise RuntimeError("Could not find a false-positive paper")


def _format_paper_line(ctx: V2Context, fid: str) -> str:
    p = ctx.papers_by_file_id[fid]
    return f"- {p.title} ({p.first_author}, {p.year})"


async def run_v2_tests(ctx: V2Context, include_live_judge: bool = True) -> dict[str, Any]:
    """Step 4 item 10: Test v2 grading on two fake answers per list question type:
    (1) perfect, (2) flawed with a false positive, a must_not paper (where defined), and an invented paper.
    """
    matcher = CorpusMatcher(ctx.papers)
    conf_thresh = float((ctx.cfg.get("grading") or {}).get("confident_match_threshold", 86.0))
    results: list[dict[str, Any]] = []

    # Representative list question types:
    # 1) list_all / enumeration (v2_02: 20 required, 2 acceptable, 1 must_not)
    # 2) list_all / enumeration_count (v2_05: 93 required works / 94 files with twin pair, count=93)
    # 3) non-list_all list-graded: expertise (v2_09: 4 required works) & inventory (v2_20: 12 required works)
    # Also supports additional list_all enumeration checks deterministically.

    def _run_deterministic_case(
        case_name: str,
        qid: str,
        items: list[dict[str, Any]],
        cited_fids: list[str],
        expected: dict[str, Any],
    ) -> dict[str, Any]:
        q = ctx.questions_by_id[qid]
        mrs = []
        for it in items:
            mr = matcher.match_item(it, confident_threshold=conf_thresh)
            if not mr["confident"]:
                # Deterministic fallback: invented items stay None
                mr["matched_file_id"] = None
                mr["match_method"] = "deterministic_none"
            mrs.append(mr)
        metrics = compute_list_metrics(ctx, q, mrs, _fake_cited_sources(ctx, cited_fids))

        checks = {}
        passed = True
        for k, exp_v in expected.items():
            got_v = metrics[k]
            if isinstance(exp_v, float):
                ok = got_v is not None and abs(got_v - exp_v) < 1e-4
            else:
                ok = got_v == exp_v
            checks[k] = {"expected": exp_v, "got": got_v, "ok": ok}
            if not ok:
                passed = False
        rec = {
            "case": case_name,
            "mode": "deterministic_matcher",
            "qid": qid,
            "question_type": q["type"],
            "passed": passed,
            "checks": checks,
        }
        results.append(rec)
        return rec

    # --- Case 1: enumeration (v2_02, with must_not) ---
    q02 = ctx.questions_by_id["v2_02"]
    fp02 = _pick_false_positive(ctx, q02)
    mn02 = q02["must_not_file_ids"][0]
    acc02 = q02["acceptable_file_ids"][0]
    _run_deterministic_case(
        "enumeration_v2_02_perfect",
        "v2_02",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in list(q02["required_file_ids"]) + [acc02]
        ],
        cited_fids=list(q02["required_file_ids"]),
        expected={
            "extracted_recall": 1.0,
            "cited_recall": 1.0,
            "precision": 1.0,
            "must_not_hits": 0,
            "invented_papers": 0,
        },
    )
    _run_deterministic_case(
        "enumeration_v2_02_flawed",
        "v2_02",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in list(q02["required_file_ids"][:10]) + [fp02, mn02]
        ] + [{"title_or_description": "Quantum Transcranial Magnetic Telepathy in Deep Sea Squids", "authors": "Z. Nobody", "year": 2029}],
        cited_fids=list(q02["required_file_ids"][:10]),
        expected={
            "extracted_recall": 10 / 20,
            "cited_recall": 10 / 20,
            "precision": 10 / 12,
            "must_not_hits": 1,
            "invented_papers": 1,
        },
    )

    # --- Case 2: enumeration_count (v2_05: 94 files -> 93 title_groups, twin deduplication check) ---
    q05 = ctx.questions_by_id["v2_05"]
    fp05 = _pick_false_positive(ctx, q05)
    _run_deterministic_case(
        "enumeration_count_v2_05_perfect_with_twins",
        "v2_05",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in q05["required_file_ids"]
        ],
        cited_fids=list(q05["required_file_ids"]),
        expected={
            "extracted_recall": 1.0,
            "cited_recall": 1.0,
            "precision": 1.0,
            "must_not_hits": 0,
            "invented_papers": 0,
        },
    )
    # Take 5 distinct required groups
    req05_5 = []
    seen_g: set[str] = set()
    for f in q05["required_file_ids"]:
        g = ctx.file_id_to_group[f]
        if g not in seen_g:
            seen_g.add(g)
            req05_5.append(f)
        if len(req05_5) == 5:
            break
    _run_deterministic_case(
        "enumeration_count_v2_05_flawed",
        "v2_05",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in req05_5 + [fp05]
        ] + [{"title_or_description": "Hyperbolic Underwater Basket Weaving via Transformers", "authors": "A. Fakeauthor", "year": 2028}],
        cited_fids=req05_5,
        expected={
            "extracted_recall": 5 / 93,
            "cited_recall": 5 / 93,
            "precision": 5 / 6,
            "must_not_hits": 0,
            "invented_papers": 1,
        },
    )

    # --- Case 3: non-list_all list-graded (expertise v2_09: 4 required, inventory v2_20: 12 required) ---
    q09 = ctx.questions_by_id["v2_09"]
    fp09 = _pick_false_positive(ctx, q09)
    _run_deterministic_case(
        "expertise_v2_09_perfect",
        "v2_09",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in q09["required_file_ids"]
        ],
        cited_fids=list(q09["required_file_ids"]),
        expected={
            "extracted_recall": 1.0,
            "cited_recall": 1.0,
            "precision": 1.0,
            "must_not_hits": 0,
            "invented_papers": 0,
        },
    )
    _run_deterministic_case(
        "expertise_v2_09_flawed",
        "v2_09",
        items=[
            {"title_or_description": ctx.papers_by_file_id[f].title, "authors": ctx.papers_by_file_id[f].first_author, "year": ctx.papers_by_file_id[f].year}
            for f in list(q09["required_file_ids"][:2]) + [fp09]
        ] + [{"title_or_description": "Zero-Shot Holographic Mammography Screening in Mars Colonists", "authors": "Q. Fictional", "year": 2027}],
        cited_fids=list(q09["required_file_ids"][:2]),
        expected={
            "extracted_recall": 0.5,
            "cited_recall": 0.5,
            "precision": 2 / 3,
            "must_not_hits": 0,
            "invented_papers": 1,
        },
    )

    # --- Live end-to-end judge tests (full extraction + fuzzy + top-5 judge disambiguation + key facts) ---
    if include_live_judge:
        judge = VertexJudgeClient(ctx.cfg["judge"])
        spend_lock = asyncio.Lock()
        try:
            # Test live on v2_02 (enumeration with must_not) and v2_05 (enumeration_count) and v2_09 (expertise)
            live_cases = [
                (
                    "live_enumeration_v2_02_perfect",
                    "v2_02",
                    "Here are all 20 matching papers in the collection (plus 1 related borderline paper):\n"
                    + "\n".join(_format_paper_line(ctx, f) for f in list(q02["required_file_ids"]) + [acc02]),
                    list(q02["required_file_ids"]),
                    {"extracted_recall": 1.0, "precision": 1.0, "must_not_hits": 0, "invented_papers": 0},
                ),
                (
                    "live_enumeration_v2_02_flawed",
                    "v2_02",
                    "Here are the matching papers I found in the collection:\n"
                    + "\n".join(_format_paper_line(ctx, f) for f in list(q02["required_file_ids"][:10]) + [fp02, mn02])
                    + "\n- Quantum Transcranial Magnetic Telepathy in Deep Sea Squids (Z. Nobody, 2029)",
                    list(q02["required_file_ids"][:10]),
                    {"extracted_recall": 0.5, "precision": 10 / 12, "must_not_hits": 1, "invented_papers": 1},
                ),
                (
                    "live_enumeration_count_v2_05_flawed",
                    "v2_05",
                    "About 12 papers in the collection use this core method across multiple research groups. Examples include:\n"
                    + "\n".join(_format_paper_line(ctx, f) for f in req05_5 + [fp05])
                    + "\n- Hyperbolic Underwater Basket Weaving via Transformers (A. Fakeauthor, 2028)",
                    req05_5,
                    {"extracted_recall": 5 / 93, "precision": 5 / 6, "must_not_hits": 0, "invented_papers": 1, "stated_count": 12},
                ),
                (
                    "live_expertise_v2_09_perfect",
                    "v2_09",
                    "Four papers in the collection match this expertise query:\n"
                    + "\n".join(_format_paper_line(ctx, f) for f in list(q09["required_file_ids"]))
                    + "\n\n" + str(q09.get("reference_answer") or ""),
                    list(q09["required_file_ids"]),
                    {"extracted_recall": 1.0, "precision": 1.0, "must_not_hits": 0, "invented_papers": 0, "key_fact_score": 1.0},
                ),
                (
                    "live_expertise_v2_09_flawed",
                    "v2_09",
                    "Three papers match this expertise query:\n"
                    + "\n".join(_format_paper_line(ctx, f) for f in list(q09["required_file_ids"][:2]) + [fp09])
                    + "\n- Zero-Shot Holographic Mammography Screening in Mars Colonists (Q. Fictional, 2027)",
                    list(q09["required_file_ids"][:2]),
                    {"extracted_recall": 0.5, "precision": 2 / 3, "must_not_hits": 0, "invented_papers": 1},
                ),
            ]

            for case_name, qid, fake_ans, cited_fids, expected in live_cases:
                q = ctx.questions_by_id[qid]
                res = await grade_single_answer(
                    ctx=ctx,
                    judge=judge,
                    matcher=matcher,
                    q=q,
                    answer_text=fake_ans,
                    cited_sources=_fake_cited_sources(ctx, cited_fids),
                    key_label=f"test:{case_name}",
                    spend_lock=spend_lock,
                    record_spend_to_ledger=True,
                )
                lm = res["list_metrics"] or {}
                cm = res["count_metrics"] or {}
                checks = {}
                passed = True
                for k, exp_v in expected.items():
                    if k == "key_fact_score":
                        got_v = res["key_fact_score"]
                    elif k == "stated_count":
                        got_v = cm.get("stated_count")
                    else:
                        got_v = lm.get(k)
                    if isinstance(exp_v, float):
                        ok = got_v is not None and abs(got_v - exp_v) < 1e-4
                    else:
                        ok = got_v == exp_v
                    checks[k] = {"expected": exp_v, "got": got_v, "ok": ok}
                    if not ok:
                        passed = False
                results.append(
                    {
                        "case": case_name,
                        "mode": "live_end_to_end_judge",
                        "qid": qid,
                        "question_type": q["type"],
                        "passed": passed,
                        "checks": checks,
                        "key_fact_score": res["key_fact_score"],
                        "judge_cost_usd": res["judge_cost_no_discount_usd"],
                    }
                )
        finally:
            await judge.close()

    all_passed = all(r["passed"] for r in results)
    summary = {
        "all_passed": all_passed,
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "cases": results,
    }
    out_path = ctx.run_dir / "v2_test_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[v2-test {status}] {r['case']} ({r['mode']}): {r['checks']}", flush=True)
    print(f"[v2-test] Overall: {summary['passed_cases']}/{summary['total_cases']} passed (saved to {out_path})", flush=True)
    return summary
