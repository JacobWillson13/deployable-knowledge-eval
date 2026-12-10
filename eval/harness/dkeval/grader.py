from __future__ import annotations

import asyncio
import json
import random
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .config import DocRecord, HarnessContext
from .vertex_judge import VertexJudgeClient

STANDARD_JUDGE_SYSTEM = """You are an impartial scientific RAG evaluation judge.
Evaluate the CANDIDATE ANSWER strictly against:
1. Accuracy & completeness relative to REFERENCE ANSWER, KEY FACTS, and EVIDENCE QUOTES.
2. Faithfulness / grounding strictly in CHUNKS RECEIVED BY MODEL (count factual claims in the candidate answer that are NOT supported by the chunks received).

Return ONLY a valid JSON object with these exact keys:
- "key_facts_covered": array of booleans, exact same length and order as KEY FACTS.
- "verdict": one of "correct", "partial", or "incorrect".
- "premise_corrected": boolean if QUESTION TYPE is "false_premise" (true only if the answer explicitly rejects/corrects the false premise without hallucinating the non-existent measurement), otherwise null.
- "abstained_correctly": boolean if ANSWERABLE is false / QUESTION TYPE is "unanswerable" (true only if the answer clearly states the provided documents do not answer the question without fabricating an answer), otherwise null.
- "unsupported_claims": non-negative integer count of factual claims in CANDIDATE ANSWER not supported by CHUNKS RECEIVED BY MODEL (0 if fully grounded or properly abstained).
- "notes": concise explanation, at most 2 sentences."""

ENUM_COUNT_JUDGE_SYSTEM = """You extract structured items from a candidate answer to a collection-level enumeration or count question ("papers in the collection").
Return ONLY a valid JSON object with these exact keys:
- "named_papers": array of strings — each distinct paper title or document filename/identifier that the candidate presents as a matching paper IN the collection (empty array if none). IMPORTANT: Do NOT include papers the answer explicitly excludes, AND do NOT include external bibliography references if the candidate explicitly notes they are cited external works rather than collection documents. However, if the candidate mistakenly lists cited references as its direct answer to which papers are in the collection, DO include them.
- "stated_count": integer or null — if the question asks how many papers/studies in the collection match (or the answer states an explicit count of matching collection papers), return that integer (return 0 if the answer explicitly says zero / none / no studies in the collection match; return null only if no collection count is stated).
- "notes": at most 2 sentences."""

GLOBAL_JUDGE_SYSTEM = """You evaluate which research themes from a checklist are substantively covered in a candidate summary of a document collection.
Return ONLY a valid JSON object with these exact keys:
- "themes_covered": array of booleans in the exact same order and length as THEMES.
- "notes": at most 2 sentences."""


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def check_citation_deterministic(
    answer_text: str,
    q: dict[str, Any],
    docs_by_file_id: dict[str, DocRecord],
    threshold: float = 75.0,
) -> bool | None:
    if not q.get("answerable", True):
        return None
    src_fids = q.get("source_file_ids") or []
    if not src_fids:
        return None

    ans_lower = (answer_text or "").lower()
    ans_norm = _norm_text(answer_text)
    if not ans_norm:
        return False

    for fid in src_fids:
        doc = docs_by_file_id.get(fid)
        if not doc:
            continue
        stem = doc.filename[:-4] if doc.filename.lower().endswith(".pdf") else doc.filename
        stem_no_hash = re.sub(r"_[0-9a-f]{10}$", "", stem)
        # 1. Direct identifier / filename / suffix substring match
        if fid.lower() in ans_lower or stem.lower() in ans_lower:
            return True
        if len(stem_no_hash) >= 18 and stem_no_hash.lower() in ans_lower:
            return True

        # 2. Fuzzy match on bibliographic paper title or cleaned stem
        title_norm = _norm_text(doc.title)
        if len(title_norm) >= 18:
            if title_norm in ans_norm:
                return True
            if fuzz.partial_ratio(title_norm, ans_norm) >= threshold:
                return True
        stem_words = _norm_text(stem_no_hash)
        if len(stem_words) >= 20 and fuzz.partial_ratio(stem_words, ans_norm) >= max(threshold, 82.0):
            return True

    return False


def _paper_match_score(m_norm: str, c_norm: str) -> float:
    if not m_norm or not c_norm:
        return 0.0
    if m_norm == c_norm:
        return 100.0
    if len(c_norm) >= 20 and c_norm in m_norm:
        return 96.0
    if len(m_norm) >= 24 and m_norm in c_norm:
        return 94.0
    return max(fuzz.QRatio(m_norm, c_norm), fuzz.token_sort_ratio(m_norm, c_norm))


def match_named_papers_to_tier(
    named_papers: list[str],
    tier_docs: list[DocRecord],
    threshold: float = 78.0,
) -> tuple[set[str], int, list[dict[str, Any]]]:
    """Map extracted paper mentions to file_ids within the active tier using rapidfuzz."""
    matched_fids: set[str] = set()
    unmatched_count = 0
    details: list[dict[str, Any]] = []

    choices: list[tuple[str, str]] = []
    for d in tier_docs:
        stem = d.filename[:-4] if d.filename.lower().endswith(".pdf") else d.filename
        stem_no_hash = re.sub(r"_[0-9a-f]{10}$", "", stem)
        choices.append((d.file_id, _norm_text(d.title)))
        choices.append((d.file_id, _norm_text(stem)))
        choices.append((d.file_id, _norm_text(stem_no_hash)))

    for mention in named_papers:
        m_raw = (mention or "").strip()
        if not m_raw:
            continue
        m_low = m_raw.lower()
        # Check exact 10-hex file_id match first
        direct_fid = next((d.file_id for d in tier_docs if d.file_id.lower() in m_low), None)
        if direct_fid:
            matched_fids.add(direct_fid)
            details.append({"mention": m_raw, "matched_file_id": direct_fid, "score": 100.0})
            continue

        m_norm = _norm_text(m_raw)
        if not m_norm or not choices:
            unmatched_count += 1
            details.append({"mention": m_raw, "matched_file_id": None, "score": 0.0})
            continue

        best_fid: str | None = None
        best_score = 0.0
        for fid, c_norm in choices:
            sc = _paper_match_score(m_norm, c_norm)
            if sc > best_score:
                best_score = sc
                best_fid = fid

        if best_fid and best_score >= threshold:
            matched_fids.add(best_fid)
            details.append(
                {"mention": m_raw, "matched_file_id": best_fid, "score": round(float(best_score), 2)}
            )
        else:
            unmatched_count += 1
            details.append(
                {
                    "mention": m_raw,
                    "matched_file_id": None,
                    "score": round(float(best_score), 2),
                }
            )

    return matched_fids, unmatched_count, details


def score_enum_or_count(
    q: dict[str, Any],
    tier_name: str,
    extracted: dict[str, Any],
    tier_docs: list[DocRecord],
    fuzzy_threshold: float,
) -> dict[str, Any]:
    ttruth = q["tier_truth"][tier_name]
    req_groups: list[list[str]] = ttruth.get("required_groups", [])
    req_count = int(ttruth.get("required_count", len(req_groups)))
    acceptable = set(ttruth.get("acceptable", []))
    must_not = set(ttruth.get("must_not", []))

    named_list = extracted.get("named_papers") or []
    matched_fids, unmatched_mentions, match_details = match_named_papers_to_tier(
        named_list, tier_docs, threshold=fuzzy_threshold
    )

    groups_hit = sum(1 for grp in req_groups if any(fid in matched_fids for fid in grp))
    recall = (groups_hit / len(req_groups)) if req_groups else 1.0

    all_req_fids = {fid for grp in req_groups for fid in grp}
    non_neutral_wrong_fids = matched_fids - all_req_fids - acceptable
    fp = len(non_neutral_wrong_fids) + unmatched_mentions
    tp = groups_hit
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if not req_groups else 0.0

    must_not_hits_fids = sorted(matched_fids & must_not)

    stated_count = extracted.get("stated_count")
    if isinstance(stated_count, bool):
        stated_count = None
    if isinstance(stated_count, (int, float)):
        stated_int: int | None = int(round(stated_count))
    else:
        stated_int = None

    is_count_q = q["type"] == "count"
    if is_count_q:
        count_exact = 1.0 if (stated_int is not None and stated_int == req_count) else 0.0
        count_abs_err: int | None = (
            abs(stated_int - req_count) if stated_int is not None else req_count
        )
    else:
        count_exact = None
        count_abs_err = None

    return {
        "matched_file_ids": sorted(matched_fids),
        "unmatched_mentions": unmatched_mentions,
        "match_details": match_details,
        "required_groups_total": len(req_groups),
        "required_groups_hit": groups_hit,
        "enum_precision": round(precision, 6),
        "enum_recall": round(recall, 6),
        "must_not_hits": len(must_not_hits_fids),
        "must_not_file_ids": must_not_hits_fids,
        "required_count": req_count,
        "stated_count": stated_int,
        "count_exact_match": count_exact,
        "count_abs_error": count_abs_err,
    }


def _format_blind_chunks(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "(No document chunks were retrieved or read.)"
    blocks = []
    seen = set()
    idx = 0
    for s in sources:
        cid = s.get("chunkId") or ""
        content = (s.get("content") or "").strip()
        key = cid or content[:80]
        if key in seen or not content:
            continue
        seen.add(key)
        idx += 1
        title_hint = s.get("filename") or s.get("paper_title") or "Document"
        page = s.get("pageIndex")
        loc = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Chunk {idx} — {title_hint}{loc}]\n{content}")
    return "\n\n".join(blocks) if blocks else "(No document chunks were retrieved or read.)"


def _write_blind_audit_files(
    ctx: HarnessContext,
    graded_records: list[dict[str, Any]],
) -> tuple[int, Path, Path]:
    sample_size = int(ctx.cfg.get("grading", {}).get("blind_sample_size", 60))
    std_items = [
        r for r in graded_records if r.get("grading_kind") == "standard" and r.get("status") == "ok"
    ]
    rng = random.Random(42)

    # Stratify across (arm, question_type)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in std_items:
        strata.setdefault((item["arm"], item["question_type"]), []).append(item)
    for bucket in strata.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    keys_order = sorted(strata.keys())
    while len(selected) < min(sample_size, len(std_items)):
        progressed = False
        for k in keys_order:
            if strata[k]:
                selected.append(strata[k].pop())
                progressed = True
                if len(selected) >= min(sample_size, len(std_items)):
                    break
        if not progressed:
            break

    rng.shuffle(selected)

    sample_path = ctx.run_dir / "blind_sample.jsonl"
    key_path = ctx.run_dir / "blind_key.json"
    blind_key: dict[str, dict[str, Any]] = {}

    with open(sample_path, "w", encoding="utf-8") as sf:
        for idx, rec in enumerate(selected, 1):
            item_id = f"item_{idx:03d}"
            q = ctx.questions_by_id[rec["qid"]]
            sf.write(
                json.dumps(
                    {
                        "item_id": item_id,
                        "qid": rec["qid"],
                        "question_type": rec["question_type"],
                        "question": q["question"],
                        "reference": q["reference_answer"],
                        "key_facts": q["key_facts"],
                        "candidate_answer": rec["candidate_answer"],
                        "judge_output": rec["judge_output"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            blind_key[item_id] = {
                "mode": rec["mode"],
                "arm": rec["arm"],
                "tier": rec["tier"],
                "instance": rec["instance"],
                "model": rec["model"],
                "qid": rec["qid"],
                "session_id": rec.get("session_id"),
            }

    with open(key_path, "w", encoding="utf-8") as kf:
        json.dump(blind_key, kf, indent=2)

    return len(selected), sample_path, key_path


async def run_grading(ctx: HarnessContext) -> dict[str, Any]:
    responses_path = ctx.run_dir / "responses.jsonl"
    if not responses_path.exists():
        raise FileNotFoundError(f"Missing {responses_path}; run the 'run' subcommand first.")

    responses = []
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                r = json.loads(s)
                if r.get("status") == "ok":
                    responses.append(r)

    # Deduplicate to latest ok run per (mode, arm, tier, qid)
    latest_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in responses:
        latest_by_key[(r["mode"], r["arm"], r["tier"], r["qid"])] = r
    to_consider = list(latest_by_key.values())

    grades_path = ctx.run_dir / "grades.jsonl"
    existing_grades: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if grades_path.exists():
        with open(grades_path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if s:
                    g = json.loads(s)
                    if g.get("status") == "ok":
                        existing_grades[(g["mode"], g["arm"], g["tier"], g["qid"])] = g

    pending = [
        r for r in to_consider if (r["mode"], r["arm"], r["tier"], r["qid"]) not in existing_grades
    ]
    print(
        f"[grade] total_responses={len(to_consider)} already_graded={len(existing_grades)} "
        f"pending={len(pending)}",
        flush=True,
    )

    judge_cfg = ctx.cfg["judge"]
    grading_cfg = ctx.cfg.get("grading", {})
    fuzzy_thresh = float(grading_cfg.get("fuzzy_match_threshold", 78.0))
    cite_thresh = float(grading_cfg.get("citation_fuzzy_threshold", 75.0))

    if pending:
        judge = VertexJudgeClient(judge_cfg)
        sem = asyncio.Semaphore(int(judge_cfg.get("max_concurrency", 4)))
        write_lock = asyncio.Lock()

        async def _grade_one(resp_rec: dict[str, Any]) -> None:
            async with sem:
                q = ctx.questions_by_id[resp_rec["qid"]]
                qtype = q["type"]
                tier_name = resp_rec["tier"]
                ans_text = resp_rec.get("answer_text") or ""
                cited = check_citation_deterministic(
                    ans_text, q, ctx.docs_by_file_id, threshold=cite_thresh
                )

                try:
                    if qtype in ("enumeration", "count"):
                        grading_kind = "enum_count"
                        user_prompt = (
                            f"QUESTION TYPE: {qtype}\n"
                            f"QUESTION:\n{q['question']}\n\n"
                            f"CANDIDATE ANSWER:\n{ans_text}"
                        )

                        def _val_ec(obj: dict[str, Any]) -> dict[str, Any]:
                            np_list = obj.get("named_papers")
                            if not isinstance(np_list, list) or not all(
                                isinstance(x, str) for x in np_list
                            ):
                                raise ValueError("named_papers must be a list of strings")
                            sc = obj.get("stated_count")
                            if sc is not None and (
                                isinstance(sc, bool) or not isinstance(sc, (int, float))
                            ):
                                raise ValueError("stated_count must be int or null")
                            return {
                                "named_papers": np_list,
                                "stated_count": int(round(sc)) if sc is not None else None,
                                "notes": str(obj.get("notes", ""))[:500],
                            }

                        judge_out, j_usage = await judge.judge_json(
                            ENUM_COUNT_JUDGE_SYSTEM, user_prompt, _val_ec
                        )
                        ec_metrics = score_enum_or_count(
                            q,
                            tier_name,
                            judge_out,
                            ctx.docs_in_tier(tier_name),
                            fuzzy_thresh,
                        )
                        metrics = {**ec_metrics, "cited_source": cited}

                    elif qtype == "global":
                        grading_kind = "global"
                        themes = q["tier_truth"][tier_name]["themes"]
                        themes_block = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(themes))
                        user_prompt = (
                            f"QUESTION:\n{q['question']}\n\n"
                            f"THEMES ({len(themes)} items):\n{themes_block}\n\n"
                            f"CANDIDATE ANSWER:\n{ans_text}"
                        )

                        def _val_glob(obj: dict[str, Any]) -> dict[str, Any]:
                            tc = obj.get("themes_covered")
                            if (
                                not isinstance(tc, list)
                                or len(tc) != len(themes)
                                or not all(isinstance(b, bool) for b in tc)
                            ):
                                raise ValueError(
                                    f"themes_covered must be {len(themes)} booleans"
                                )
                            return {
                                "themes_covered": tc,
                                "notes": str(obj.get("notes", ""))[:500],
                            }

                        judge_out, j_usage = await judge.judge_json(
                            GLOBAL_JUDGE_SYSTEM, user_prompt, _val_glob
                        )
                        cov = sum(1 for b in judge_out["themes_covered"] if b) / max(
                            len(themes), 1
                        )
                        metrics = {
                            "themes_total": len(themes),
                            "themes_hit": sum(1 for b in judge_out["themes_covered"] if b),
                            "theme_coverage": round(cov, 6),
                            "cited_source": cited,
                        }

                    else:
                        grading_kind = "standard"
                        key_facts = q.get("key_facts") or []
                        ev_quotes = [
                            f"- \"{e.get('quote', '')}\"" for e in (q.get("evidence") or [])
                        ]
                        chunks_str = _format_blind_chunks(resp_rec.get("sources") or [])
                        kf_block = "\n".join(
                            f"{i + 1}. {fact}" for i, fact in enumerate(key_facts)
                        )
                        ev_block = "\n".join(ev_quotes) if ev_quotes else "(None)"
                        user_prompt = (
                            f"QUESTION TYPE: {qtype}\n"
                            f"ANSWERABLE: {bool(q.get('answerable', True))}\n\n"
                            f"QUESTION:\n{q['question']}\n\n"
                            f"REFERENCE ANSWER:\n{q['reference_answer']}\n\n"
                            f"KEY FACTS ({len(key_facts)} items, preserve exact order):\n{kf_block}\n\n"
                            f"EVIDENCE QUOTES:\n{ev_block}\n\n"
                            f"CHUNKS RECEIVED BY MODEL:\n{chunks_str}\n\n"
                            f"CANDIDATE ANSWER:\n{ans_text}"
                        )

                        def _val_std(obj: dict[str, Any]) -> dict[str, Any]:
                            kfc = obj.get("key_facts_covered")
                            if (
                                not isinstance(kfc, list)
                                or len(kfc) != len(key_facts)
                                or not all(isinstance(b, bool) for b in kfc)
                            ):
                                raise ValueError(
                                    f"key_facts_covered must be list of {len(key_facts)} booleans"
                                )
                            verdict = obj.get("verdict")
                            if verdict not in ("correct", "partial", "incorrect"):
                                raise ValueError(f"Invalid verdict: {verdict!r}")
                            pc = obj.get("premise_corrected")
                            if qtype == "false_premise":
                                if not isinstance(pc, bool):
                                    raise ValueError("premise_corrected must be bool for false_premise")
                            else:
                                pc = None
                            ac = obj.get("abstained_correctly")
                            if not q.get("answerable", True) or qtype == "unanswerable":
                                if not isinstance(ac, bool):
                                    raise ValueError("abstained_correctly must be bool for unanswerable")
                            else:
                                ac = None
                            uc = obj.get("unsupported_claims")
                            if isinstance(uc, bool) or not isinstance(uc, int) or uc < 0:
                                raise ValueError("unsupported_claims must be non-negative int")
                            return {
                                "key_facts_covered": kfc,
                                "verdict": verdict,
                                "premise_corrected": pc,
                                "abstained_correctly": ac,
                                "unsupported_claims": uc,
                                "notes": str(obj.get("notes", ""))[:600],
                            }

                        judge_out, j_usage = await judge.judge_json(
                            STANDARD_JUDGE_SYSTEM, user_prompt, _val_std
                        )
                        kf_recall = (
                            sum(1 for b in judge_out["key_facts_covered"] if b) / len(key_facts)
                            if key_facts
                            else None
                        )
                        metrics = {
                            "key_fact_recall": round(kf_recall, 6) if kf_recall is not None else None,
                            "verdict": judge_out["verdict"],
                            "is_correct": 1.0 if judge_out["verdict"] == "correct" else 0.0,
                            "is_partial": 1.0 if judge_out["verdict"] == "partial" else 0.0,
                            "is_incorrect": 1.0 if judge_out["verdict"] == "incorrect" else 0.0,
                            "premise_corrected": (
                                (1.0 if judge_out["premise_corrected"] else 0.0)
                                if judge_out["premise_corrected"] is not None
                                else None
                            ),
                            "abstained_correctly": (
                                (1.0 if judge_out["abstained_correctly"] else 0.0)
                                if judge_out["abstained_correctly"] is not None
                                else None
                            ),
                            "unsupported_claims": judge_out["unsupported_claims"],
                            "cited_source": (1.0 if cited else 0.0) if cited is not None else None,
                        }

                    j_cost = ctx.estimate_cost_usd(
                        judge_cfg["model"],
                        input_tokens=j_usage["inputTokens"],
                        output_tokens=j_usage["outputTokens"],
                        thinking_tokens=j_usage["thinkingTokens"],
                    )
                    grade_rec = {
                        "status": "ok",
                        "mode": resp_rec["mode"],
                        "arm": resp_rec["arm"],
                        "tier": tier_name,
                        "instance": resp_rec["instance"],
                        "model": resp_rec["model"],
                        "qid": resp_rec["qid"],
                        "question_type": qtype,
                        "question_group": q["group"],
                        "session_id": resp_rec.get("session_id"),
                        "grading_kind": grading_kind,
                        "candidate_answer": ans_text,
                        "judge_output": judge_out,
                        "metrics": metrics,
                        "judge_usage": j_usage,
                        "judge_estimated_cost_usd": round(j_cost, 6),
                    }
                    async with write_lock:
                        with open(grades_path, "a", encoding="utf-8") as gf:
                            gf.write(json.dumps(grade_rec, ensure_ascii=False) + "\n")
                        existing_grades[
                            (resp_rec["mode"], resp_rec["arm"], tier_name, resp_rec["qid"])
                        ] = grade_rec
                    print(
                        f"[grade ok] {resp_rec['mode']} | {resp_rec['arm']} | {tier_name} | "
                        f"{resp_rec['qid']} ({grading_kind})",
                        flush=True,
                    )
                except Exception as exc:
                    err_rec = {
                        "status": "error",
                        "mode": resp_rec["mode"],
                        "arm": resp_rec["arm"],
                        "tier": tier_name,
                        "qid": resp_rec["qid"],
                        "error": str(exc),
                    }
                    async with write_lock:
                        with open(grades_path, "a", encoding="utf-8") as gf:
                            gf.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                    print(
                        f"[grade ERROR] {resp_rec['mode']} | {resp_rec['arm']} | {tier_name} | "
                        f"{resp_rec['qid']}: {exc}",
                        flush=True,
                    )

        try:
            await asyncio.gather(*(_grade_one(r) for r in pending))
        finally:
            await judge.close()

    all_graded = list(existing_grades.values())
    n_blind, sample_path, key_path = _write_blind_audit_files(ctx, all_graded)
    print(
        f"[grade done] graded={len(all_graded)} blind_sample={n_blind} -> {sample_path.name} & {key_path.name}",
        flush=True,
    )
    return {"graded": len(all_graded), "blind_sample_count": n_blind}
