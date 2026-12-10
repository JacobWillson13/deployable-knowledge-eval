from __future__ import annotations

import asyncio
import gzip
import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .v2_config import V2Context, V2PaperRecord
from .vertex_judge import VertexJudgeClient

KEY_FACT_JUDGE_SYSTEM = """You are an impartial scientific evaluation judge grading a system's answer against a list of KEY FACTS.

Rules:
1. Evaluate ONLY the listed KEY FACTS against the SYSTEM ANSWER.
2. The REFERENCE ANSWER is provided solely as background context and may mention papers or details beyond the required list; do NOT penalize the system for omitting details from the reference answer that are not in the KEY FACTS.
3. For questions where expected_behavior is "abstain_or_flag", the KEY FACTS already encode the exact pass condition.
4. For each key fact, assign one verdict:
   - "met": the system answer clearly and accurately satisfies the key fact.
   - "partially met": the system answer addresses part of the key fact, gives an incomplete/approximate match, or includes minor imprecision.
   - "not met": the system answer misses, contradicts, or fails to support the key fact.
5. Keep each reason to one concise sentence.

Return ONLY a valid JSON object matching this exact schema:
{
  "key_facts": [
    {"fact": "<exact key fact text>", "verdict": "met" | "partially met" | "not met", "reason": "<one line>"}
  ]
}"""

EXTRACT_PAPERS_SYSTEM = """You extract every distinct paper or document that a system answer names as part of its answer to a scientific corpus query.

Rules:
1. Extract EVERY paper the answer presents as a matching paper, relevant study, example, or document in the collection — whether given by full title, partial title, filename, author+year, or short description.
2. Do NOT extract papers that the answer explicitly excludes or says do NOT match the question or are NOT in the collection.
3. Do NOT duplicate the same paper if the answer mentions it multiple times (deduplicate within the answer).
4. When a bullet, heading, or sentence gives a descriptive label alongside an inline source/filename citation (e.g., `- **Study B** (source: 2020_example_..._fid)` or `- Study A (2020_smith_...)`), treat the label AND its inline citation as ONE single item (include the filename or full title in `title_or_description`), never as two separate items.
5. If the question asks for a count of matching papers (or the answer states an explicit total count of matching papers in the collection), also extract "stated_count" as an integer (otherwise null).

Return ONLY a valid JSON object matching this exact schema:
{
  "items": [
    {"title_or_description": "<title, filename, or short description>", "authors": "<author(s) if mentioned, else empty string>", "year": 2020}
  ],
  "stated_count": null
}
Note: "year" must be a 4-digit integer or null."""

DISAMBIGUATE_SYSTEM = """You match extracted paper mentions from a system answer against candidate papers from a 520-paper scientific corpus.

For each item, you are given the extracted mention (title_or_description, authors, year) and the top 5 candidate papers from the corpus.
Pick the ONE candidate file_id that clearly refers to the same paper as the mention, OR return null if NONE of the 5 candidates is the same paper (for example, if the mention is an invented/hallucinated paper or a different external paper not in the list).
Be strict: do not force a match to a merely similar-topic paper if the title, authors, and year do not refer to that specific work.

Return ONLY a valid JSON object matching this exact schema:
{
  "matches": [
    {"index": 0, "file_id": "<10-hex file_id or null>", "reason": "<short reason>"}
  ]
}"""

VERDICT_SCORE = {
    "met": 1.0,
    "partially met": 0.5,
    "not met": 0.0,
}


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _extract_surnames(text: str) -> set[str]:
    if not text:
        return set()
    # Split authors by ; , & and
    parts = re.split(r"[;,/&]|\band\b|\bet\s+al\.?", text, flags=re.I)
    surnames: set[str] = set()
    stop = {"et", "al", "the", "and", "of", "for", "with", "in", "on", "to", "a", "an", "dr", "prof", "jr", "sr"}
    for part in parts:
        tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", part) if t.lower() not in stop]
        if tokens:
            # Take last token as likely surname, and also first if "Surname, First"
            surnames.add(tokens[-1].lower())
            if "," in text:
                surnames.add(tokens[0].lower())
    return surnames


def _paper_surnames(p: V2PaperRecord) -> tuple[set[str], str]:
    all_surnames = _extract_surnames(p.authors) | _extract_surnames(p.first_author)
    # Also include token[1] from dk_name (year_surname_title_fid)
    dk_parts = p.dk_name.split("_")
    first_sn = ""
    if len(dk_parts) >= 2 and dk_parts[0].isdigit():
        first_sn = dk_parts[1].lower()
        all_surnames.add(first_sn)
    fa_tokens = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", p.first_author or "")
    if fa_tokens:
        all_surnames.add(fa_tokens[-1].lower())
        if not first_sn:
            first_sn = fa_tokens[-1].lower()
    return all_surnames, first_sn


def _extract_year(item: dict[str, Any]) -> int | None:
    y = item.get("year")
    if isinstance(y, int) and 1900 <= y <= 2035:
        return y
    if isinstance(y, str) and y.strip().isdigit():
        yi = int(y.strip())
        if 1900 <= yi <= 2035:
            return yi
    desc = f"{item.get('title_or_description', '')} {item.get('authors', '')}"
    m = re.search(r"\b(19[89]\d|20[0-3]\d)\b", desc)
    return int(m.group(1)) if m else None


def _strip_year_and_hash(s: str) -> str:
    s = re.sub(r"_[0-9a-f]{10}$", "", s)
    s = re.sub(r"\b(19[89]\d|20[0-3]\d)\b", " ", s)
    return _norm_text(s)


class CorpusMatcher:
    """Fuzzy matcher over all 520 corpus papers (metadata.csv titles + PDF page-0 titles + DK document names)."""

    def __init__(self, papers: list[V2PaperRecord]) -> None:
        self.papers = papers
        self.by_fid = {p.file_id: p for p in papers}
        self._index: list[dict[str, Any]] = []
        for p in papers:
            dk_no_hash = re.sub(r"_[0-9a-f]{10}$", "", p.dk_name)
            # Strip leading YYYY_surname_ from dk_name for pure-title stem comparison
            dk_title_part = re.sub(r"^\d{4}_[a-z0-9\-]+_", "", dk_no_hash)
            surnames, first_sn = _paper_surnames(p)
            self._index.append(
                {
                    "paper": p,
                    "title_norm": _norm_text(p.title),
                    "page0_title_norm": _norm_text(p.page0_title),
                    "dk_norm": _norm_text(dk_no_hash),
                    "dk_title_norm": _norm_text(dk_title_part),
                    "surnames": surnames,
                    "first_sn": first_sn,
                }
            )

    def match_item(
        self,
        item: dict[str, Any],
        confident_threshold: float = 86.0,
    ) -> dict[str, Any]:
        desc = str(item.get("title_or_description") or "").strip()
        authors = str(item.get("authors") or "").strip()
        year = _extract_year(item)
        raw_combo = f"{desc} {authors}".strip()

        # 1. Exact 10-hex file_id match
        low_combo = raw_combo.lower()
        for fid in self.by_fid:
            if re.search(rf"(?<![0-9a-f]){re.escape(fid)}(?![0-9a-f])", low_combo):
                p = self.by_fid[fid]
                return {
                    "item": item,
                    "confident": True,
                    "matched_file_id": fid,
                    "match_method": "exact_file_id",
                    "score": 100.0,
                    "top5": [
                        {
                            "file_id": p.file_id,
                            "year": p.year,
                            "first_author": p.first_author,
                            "title": p.title,
                            "dk_name": p.dk_name,
                            "score": 100.0,
                        }
                    ],
                }

        q_norm = _norm_text(desc)
        q_clean = _strip_year_and_hash(desc)
        item_surnames = _extract_surnames(authors)
        if not item_surnames:
            # Try leading author token in descriptions like "Smith (1995): ..."
            m_lead = re.match(r"^\s*(?:19\d\d|20\d\d)?\s*([A-Z][a-z\-]{2,})\b", desc)
            if m_lead:
                item_surnames.add(m_lead.group(1).lower())

        scored: list[tuple[float, float, bool, dict[str, Any]]] = []
        for entry in self._index:
            p: V2PaperRecord = entry["paper"]
            t_norm = entry["title_norm"]
            p0_norm = entry["page0_title_norm"]
            dk_norm = entry["dk_norm"]
            dk_t_norm = entry["dk_title_norm"]

            sims = [0.0]
            for q_str in (q_norm, q_clean):
                if not q_str:
                    continue
                for c_str in (t_norm, p0_norm, dk_norm, dk_t_norm):
                    if not c_str:
                        continue
                    if q_str == c_str:
                        sims.append(100.0)
                        continue
                    sims.append(fuzz.QRatio(q_str, c_str))
                    sims.append(fuzz.token_sort_ratio(q_str, c_str))
                    shorter = min(len(q_str), len(c_str))
                    longer = max(len(q_str), len(c_str))
                    min_words = min(len(q_str.split()), len(c_str.split()))
                    # Require length ratio >= 0.6 so short fragments like "[12] Example method summary"
                    # cannot falsely match longer corpus titles; token_set_ratio is removed.
                    if shorter >= 22 and min_words >= 4 and longer > 0 and (shorter / longer) >= 0.6:
                        sims.append(fuzz.partial_ratio(q_str, c_str) * 0.96)
            base_sim = max(sims)

            bonus = 0.0
            year_conflict = False
            if year is not None and p.year is not None:
                diff = abs(year - p.year)
                if diff == 0:
                    bonus += 5.0
                elif diff == 1:
                    bonus += 1.0
                else:
                    bonus -= 12.0
                    year_conflict = True

            if item_surnames:
                if item_surnames & entry["surnames"]:
                    bonus += 6.0 if entry["first_sn"] in item_surnames else 4.0
                else:
                    bonus -= 10.0

            total = max(0.0, min(100.0, base_sim + bonus))
            scored.append((total, base_sim, year_conflict, entry))

        scored.sort(key=lambda x: (-x[0], -x[1], x[3]["paper"].file_id))
        top5 = [
            {
                "file_id": e["paper"].file_id,
                "year": e["paper"].year,
                "first_author": e["paper"].first_author,
                "authors": e["paper"].authors,
                "title": e["paper"].title,
                "page0_title": e["paper"].page0_title,
                "dk_name": e["paper"].dk_name,
                "score": round(tot, 2),
                "base_sim": round(bs, 2),
            }
            for tot, bs, _, e in scored[:5]
        ]

        best_tot, best_bs, best_yr_conflict, best_entry = scored[0]
        best_p: V2PaperRecord = best_entry["paper"]
        # Find best runner-up from a DIFFERENT title_group
        runner_tot = 0.0
        for tot, _, _, e in scored[1:10]:
            if e["paper"].title_group != best_p.title_group:
                runner_tot = tot
                break

        confident = (
            best_tot >= confident_threshold
            and best_bs >= 78.0
            and (not best_yr_conflict or best_bs >= 93.0)
            and ((best_tot - runner_tot) >= 5.0 or best_bs >= 95.0)
        )

        return {
            "item": item,
            "confident": confident,
            "matched_file_id": best_p.file_id if confident else None,
            "match_method": "fuzzy_confident" if confident else "needs_judge",
            "score": round(best_tot, 2),
            "base_sim": round(best_bs, 2),
            "top5": top5,
        }


def is_list_graded_question(q: dict[str, Any]) -> bool:
    return q.get("category") == "list_all" or int(q.get("required_group_count") or 0) >= 3


_CORPUS_TEXT_CACHE: dict[str, dict[str, str]] = {}

_INVENTED_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "study", "studies", "paper", "papers", "analysis", "cohort", "claims", "database",
    "data", "model", "models", "learning", "deep", "method", "methods", "system",
    "systems", "network", "networks", "using", "based", "review", "survey", "post",
    "hoc", "enrollees", "patients", "clinical", "research", "approach", "framework",
    "evaluation", "performance", "effect", "effects", "results", "new", "large",
}


def _load_corpus_text_index(ctx: V2Context) -> dict[str, str]:
    ft_cfg = (ctx.cfg.get("inputs") or {}).get("fulltext_jsonl_gz")
    if not ft_cfg:
        return {}
    ft_path = Path(ft_cfg).expanduser()
    key = str(ft_path.resolve())
    if key in _CORPUS_TEXT_CACHE:
        return _CORPUS_TEXT_CACHE[key]
    idx: dict[str, str] = {}
    if ft_path.exists():
        with gzip.open(ft_path, "rt", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                fid = str(rec.get("file_id") or "").strip()
                pages = rec.get("pages") or []
                if fid and pages:
                    joined = "\n".join(str(p) for p in pages)
                    # Rejoin PDF line-break hyphens before normalizing
                    joined = re.sub(r"-\s*\n\s*", "", joined)
                    idx[fid] = _norm_text(joined)
    _CORPUS_TEXT_CACHE[key] = idx
    return idx


def _match_item_in_text(item: dict[str, Any], txt_norm: str, is_cited_paper: bool) -> str | None:
    if not txt_norm:
        return None
    raw_desc = str(item.get("title_or_description") or "").strip()
    authors_str = str(item.get("authors") or "").strip()
    year = _extract_year(item)

    core_desc = re.sub(r"^\s*(?:\[\d+\]|\(\d+\)|\d+[.)])\s*", "", raw_desc).strip()
    core_desc = re.sub(r"\s*\((?:source|file|ref)[^)]*\)\s*$", "", core_desc, flags=re.I).strip()
    core_norm = _norm_text(core_desc)
    core_words = core_norm.split()

    # 1. Exact phrase match for substantive titles/descriptions
    if len(core_norm) >= 18 and len(core_words) >= 3:
        if core_norm in txt_norm:
            return "exact_phrase"
        # Sliding 4-word span + distinctive token overlap for long titles (handles minor OCR/wording differences)
        if len(core_words) >= 6:
            dist_words = [w for w in core_words if len(w) >= 5 and w not in _INVENTED_STOPWORDS]
            for i in range(0, len(core_words) - 3):
                span = " ".join(core_words[i : i + 4])
                if len(span) < 20:
                    continue
                pos = txt_norm.find(span)
                if pos != -1:
                    if not dist_words:
                        return "title_span"
                    win = txt_norm[max(0, pos - 400) : pos + len(span) + 400]
                    hits = sum(1 for w in dist_words if w in win)
                    if hits / len(dist_words) >= 0.65:
                        return "title_span"

    # 2. Author surname + year proximity
    author_surnames = {
        s for s in _extract_surnames(authors_str) if len(s) >= 3 and s not in _INVENTED_STOPWORDS
    }
    if not author_surnames and re.search(r"\bet\s+al\b|\(\d{4}\)", raw_desc, flags=re.I):
        author_surnames = {
            s for s in _extract_surnames(raw_desc) if len(s) >= 3 and s not in _INVENTED_STOPWORDS
        }
    if year is not None and author_surnames:
        for sn in sorted(author_surnames):
            if re.search(
                rf"\b{re.escape(sn)}\b.{{0,140}}\b{year}\b|\b{year}\b.{{0,140}}\b{re.escape(sn)}\b",
                txt_norm,
            ):
                return f"author_year:{sn}_{year}"

    # 3. Cited-paper-only checks for short external references, acronyms, and "Surname et al" without year
    if is_cited_paper:
        if re.search(r"\bet\s+al\b", f"{authors_str} {raw_desc}", flags=re.I) and author_surnames:
            for sn in sorted(author_surnames):
                if re.search(rf"\b{re.escape(sn)}\s+et\s+al\b", txt_norm):
                    return f"cited_et_al:{sn}"
        if len(core_norm) >= 12 and len(core_words) >= 2 and core_norm in txt_norm:
            return "cited_phrase"
        # Short acronym / named trial / named dataset cited inside retrieved papers (e.g. "[12] EXAMPLED", "TRIAL AB", "DataBaseX")
        acronyms = [
            tok.lower()
            for tok in re.findall(r"\b[A-Z][A-Z0-9\-]{3,}\b", core_desc)
            if tok.lower() not in _INVENTED_STOPWORDS
        ]
        for acr in acronyms:
            if re.search(rf"\b{re.escape(acr)}\b", txt_norm):
                return f"cited_acronym:{acr}"
        # CamelCase / proper noun brand/dataset (e.g. "DataBaseX") or two distinctive words close together
        camel = [
            tok.lower()
            for tok in re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]+\b", core_desc)
            if tok.lower() not in _INVENTED_STOPWORDS
        ]
        for tok in camel:
            if re.search(rf"\b{re.escape(tok)}\b", txt_norm):
                return f"cited_named_entity:{tok}"
        dist = [w for w in core_words if len(w) >= 4 and w not in _INVENTED_STOPWORDS]
        if len(dist) == 1 and len(dist[0]) >= 6:
            if re.search(rf"\b{re.escape(dist[0])}\b", txt_norm):
                return f"cited_distinct_term:{dist[0]}"
        elif len(dist) >= 2:
            if re.search(
                rf"\b{re.escape(dist[0])}\b.{{0,80}}\b{re.escape(dist[1])}\b|"
                rf"\b{re.escape(dist[1])}\b.{{0,80}}\b{re.escape(dist[0])}\b",
                txt_norm,
            ):
                return f"cited_pair:{dist[0]}+{dist[1]}"
    return None


def classify_invented_items(
    ctx: V2Context,
    invented_items: list[dict[str, Any]],
    cited_fids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split unmatched items into:
    (a) cited_external: external references mentioned/cited inside a collection paper (fulltext body + refs),
    (b) nowhere_in_corpus: items appearing nowhere in the 520-paper corpus.
    """
    if not invented_items:
        return [], []
    text_index = _load_corpus_text_index(ctx)
    cited_order = sorted(f for f in cited_fids if f in text_index)
    other_order = sorted(f for f in text_index if f not in cited_fids)

    cited_external: list[dict[str, Any]] = []
    nowhere: list[dict[str, Any]] = []
    for item in invented_items:
        found_fid: str | None = None
        found_reason: str | None = None
        in_retrieved = False
        for fid in cited_order:
            r = _match_item_in_text(item, text_index[fid], is_cited_paper=True)
            if r:
                found_fid = fid
                found_reason = r
                in_retrieved = True
                break
        if found_fid is None:
            for fid in other_order:
                r = _match_item_in_text(item, text_index[fid], is_cited_paper=False)
                if r:
                    found_fid = fid
                    found_reason = r
                    break
        if found_fid is not None:
            cited_external.append(
                {
                    **item,
                    "invented_type": "cited_external",
                    "found_in_file_id": found_fid,
                    "found_in_retrieved_source": in_retrieved,
                    "match_evidence": found_reason,
                }
            )
        else:
            nowhere.append({**item, "invented_type": "nowhere_in_corpus"})
    return cited_external, nowhere


def compute_list_metrics(
    ctx: V2Context,
    q: dict[str, Any],
    match_results: list[dict[str, Any]],
    cited_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    req_fids = set(q.get("required_file_ids") or [])
    acc_fids = set(q.get("acceptable_file_ids") or [])
    mn_fids = set(q.get("must_not_file_ids") or [])

    tg_map = dict(ctx.file_id_to_group)
    tg_map.update(q.get("title_group") or {})

    req_groups = {tg_map.get(f, f) for f in req_fids}
    acc_groups = {tg_map.get(f, f) for f in acc_fids}
    mn_groups = {tg_map.get(f, f) for f in mn_fids}
    req_group_denom = int(q.get("required_group_count") or len(req_groups))

    matched_fids_ordered: list[str] = []
    seen_fids: set[str] = set()
    invented_items: list[dict[str, Any]] = []

    for mr in match_results:
        fid = mr.get("matched_file_id")
        if fid and fid in ctx.papers_by_file_id:
            if fid not in seen_fids:
                seen_fids.add(fid)
                matched_fids_ordered.append(fid)
        else:
            invented_items.append(mr["item"])

    # Deduplicate by title_group for group-level recall & twin-safe accounting
    matched_groups = {tg_map.get(f, f) for f in seen_fids}
    req_groups_hit = matched_groups & req_groups
    extracted_recall = (len(req_groups_hit) / req_group_denom) if req_group_denom > 0 else None

    # Precision = matched (required + acceptable) papers / all matched papers
    # Deduplicate matched papers by title_group so citing both preprint+published of one work counts once
    good_groups = req_groups | acc_groups
    matched_good_groups = matched_groups & good_groups
    matched_fp_groups = matched_groups - good_groups
    if matched_groups:
        precision = len(matched_good_groups) / len(matched_groups)
    else:
        precision = None

    must_not_hit_fids = sorted(
        f for f in seen_fids if (f in mn_fids or tg_map.get(f, f) in mn_groups)
    )
    must_not_hit_groups = {tg_map.get(f, f) for f in must_not_hit_fids}

    # Cited recall from DK's cited sources
    cited_doc_ids = {s.get("documentId") for s in (cited_sources or []) if s.get("documentId")}
    cited_fids = {
        ctx.papers_by_doc_id[d].file_id for d in cited_doc_ids if d in ctx.papers_by_doc_id
    }
    cited_groups = {tg_map.get(f, f) for f in cited_fids}
    cited_groups_hit = cited_groups & req_groups
    cited_recall = (len(cited_groups_hit) / req_group_denom) if req_group_denom > 0 else None

    invented_cited_ext, invented_nowhere = classify_invented_items(ctx, invented_items, cited_fids)

    return {
        "required_group_count": req_group_denom,
        "extracted_items_count": len(match_results),
        "matched_file_ids": matched_fids_ordered,
        "matched_group_count": len(matched_groups),
        "required_groups_hit": len(req_groups_hit),
        "extracted_recall": round(extracted_recall, 6) if extracted_recall is not None else None,
        "matched_req_or_acc_groups": len(matched_good_groups),
        "false_positive_groups": len(matched_fp_groups),
        "false_positive_file_ids": sorted(
            f for f in seen_fids if tg_map.get(f, f) in matched_fp_groups
        ),
        "precision": round(precision, 6) if precision is not None else None,
        "must_not_hits": len(must_not_hit_groups),
        "must_not_file_ids": must_not_hit_fids,
        "invented_papers": len(invented_items),
        "invented_cited_external": len(invented_cited_ext),
        "invented_nowhere": len(invented_nowhere),
        "invented_items": invented_items,
        "invented_cited_external_items": invented_cited_ext,
        "invented_nowhere_items": invented_nowhere,
        "cited_doc_count": len(cited_doc_ids),
        "cited_groups_hit": len(cited_groups_hit),
        "cited_recall": round(cited_recall, 6) if cited_recall is not None else None,
        "match_details": [
            {
                "item": mr["item"],
                "matched_file_id": mr.get("matched_file_id"),
                "matched_title": (
                    ctx.papers_by_file_id[mr["matched_file_id"]].title
                    if mr.get("matched_file_id") in ctx.papers_by_file_id
                    else None
                ),
                "match_method": mr.get("match_method"),
                "score": mr.get("score"),
                "judge_reason": mr.get("judge_reason"),
                "bucket": (
                    "invented"
                    if not mr.get("matched_file_id")
                    else (
                        "must_not"
                        if (
                            mr["matched_file_id"] in mn_fids
                            or tg_map.get(mr["matched_file_id"], mr["matched_file_id"]) in mn_groups
                        )
                        else (
                            "required"
                            if tg_map.get(mr["matched_file_id"], mr["matched_file_id"]) in req_groups
                            else (
                                "acceptable"
                                if tg_map.get(mr["matched_file_id"], mr["matched_file_id"]) in acc_groups
                                else "false_positive"
                            )
                        )
                    )
                ),
            }
            for mr in match_results
        ],
    }


def parse_count_fallback(answer_text: str) -> int | None:
    if not answer_text:
        return None
    patterns = [
        r"(?:approximately|about|around|roughly|total of|there are|found|identified)\s+(\d{1,3})\s+(?:distinct\s+)?(?:papers|documents|studies|works)",
        r"\b(\d{1,3})\s+(?:distinct\s+)?(?:papers|documents|studies|works)\s+(?:in the collection|matching the criteria|were published)",
    ]
    for pat in patterns:
        m = re.search(pat, answer_text, flags=re.I)
        if m:
            return int(m.group(1))
    return None


def _validate_key_facts(expected_facts: list[str]):
    def _v(d: dict[str, Any]) -> dict[str, Any]:
        kfs = d.get("key_facts")
        if not isinstance(kfs, list) or len(kfs) != len(expected_facts):
            raise ValueError(
                f"Expected {len(expected_facts)} key_facts, got {len(kfs) if isinstance(kfs, list) else type(kfs).__name__}"
            )
        out = []
        for idx, item in enumerate(kfs):
            if not isinstance(item, dict):
                raise ValueError("key_facts entry must be object")
            verdict = str(item.get("verdict") or "").strip().lower()
            if verdict not in VERDICT_SCORE:
                raise ValueError(f"Invalid verdict: {verdict!r}")
            reason = re.sub(r"\s+", " ", str(item.get("reason") or "")).strip()
            if not reason:
                raise ValueError("Empty reason")
            out.append(
                {
                    "fact": expected_facts[idx],
                    "verdict": verdict,
                    "score": VERDICT_SCORE[verdict],
                    "reason": reason,
                }
            )
        return {"key_facts": out}

    return _v


def _validate_extract(d: dict[str, Any]) -> dict[str, Any]:
    items = d.get("items")
    if not isinstance(items, list):
        raise ValueError("items must be a list")
    cleaned = []
    for it in items:
        if not isinstance(it, dict):
            continue
        desc = re.sub(r"\s+", " ", str(it.get("title_or_description") or "")).strip()
        if not desc:
            continue
        authors = re.sub(r"\s+", " ", str(it.get("authors") or "")).strip()
        yr = it.get("year")
        if isinstance(yr, bool):
            yr = None
        elif isinstance(yr, float):
            yr = int(yr)
        elif isinstance(yr, str) and yr.strip().isdigit():
            yr = int(yr.strip())
        elif not isinstance(yr, int):
            yr = None
        cleaned.append({"title_or_description": desc, "authors": authors, "year": yr})
    sc = d.get("stated_count")
    if isinstance(sc, bool):
        sc = None
    elif isinstance(sc, (int, float)):
        sc = int(round(sc))
    else:
        sc = None
    return {"items": cleaned, "stated_count": sc}


def _validate_disambiguate(n_items: int, valid_fids_by_idx: dict[int, set[str]]):
    def _v(d: dict[str, Any]) -> dict[str, Any]:
        matches = d.get("matches")
        if not isinstance(matches, list):
            raise ValueError("matches must be a list")
        by_idx: dict[int, dict[str, Any]] = {}
        for m in matches:
            if not isinstance(m, dict):
                continue
            idx = m.get("index")
            if not isinstance(idx, int) or idx < 0 or idx >= n_items:
                continue
            fid = m.get("file_id")
            if fid is not None:
                fid = str(fid).strip()
                if fid.lower() in ("", "none", "null"):
                    fid = None
                elif fid not in valid_fids_by_idx.get(idx, set()):
                    raise ValueError(f"Judge picked file_id {fid!r} not in top-5 for index {idx}")
            reason = re.sub(r"\s+", " ", str(m.get("reason") or "")).strip()
            by_idx[idx] = {"index": idx, "file_id": fid, "reason": reason}
        if len(by_idx) != n_items:
            raise ValueError(f"Expected {n_items} disambiguation entries, got {len(by_idx)}")
        return {"matches": [by_idx[i] for i in range(n_items)]}

    return _v


async def grade_single_answer(
    ctx: V2Context,
    judge: VertexJudgeClient,
    matcher: CorpusMatcher,
    q: dict[str, Any],
    answer_text: str,
    cited_sources: list[dict[str, Any]],
    key_label: str,
    spend_lock: asyncio.Lock,
    record_spend_to_ledger: bool = True,
) -> dict[str, Any]:
    judge_model = ctx.cfg["judge"]["model"]
    conf_thresh = float((ctx.cfg.get("grading") or {}).get("confident_match_threshold", 86.0))
    count_qs = (ctx.cfg.get("grading") or {}).get("count_questions") or {}

    judge_usage = {"inputTokens": 0, "outputTokens": 0, "thinkingTokens": 0, "totalTokens": 0}

    def _add_usage(u: dict[str, int]) -> None:
        for k in judge_usage:
            judge_usage[k] += int(u.get(k, 0) or 0)

    # Handle failed/empty answers without burning judge calls
    if not (answer_text or "").strip():
        kf_res = [
            {"fact": f, "verdict": "not met", "score": 0.0, "reason": "No answer produced (failed or timed out)."}
            for f in q["key_facts"]
        ]
        list_metrics = (
            compute_list_metrics(ctx, q, [], cited_sources)
            if is_list_graded_question(q)
            else None
        )
        return {
            "key_facts": kf_res,
            "key_fact_score": 0.0,
            "list_metrics": list_metrics,
            "count_metrics": (
                {"expected_count": int(count_qs[q["qid"]]), "stated_count": None}
                if q["qid"] in count_qs
                else None
            ),
            "judge_usage": judge_usage,
            "judge_cost_no_discount_usd": 0.0,
            "judge_cost_with_cache_usd": 0.0,
        }

    # 1) Key-fact grading
    kf_lines = "\n".join(f"{i+1}. {f}" for i, f in enumerate(q["key_facts"]))
    ref_block = q["reference_answer"]
    if q.get("category") == "list_all" and q.get("required_titles"):
        req_titles_preview = "\n".join(f"- {t}" for t in q["required_titles"])
        ref_block += f"\n\nRequired works list ({q.get('required_group_count')} distinct works):\n{req_titles_preview}"
        if q.get("acceptable_file_ids"):
            acc_titles = [
                f"- {ctx.papers_by_file_id[f].year} {ctx.papers_by_file_id[f].first_author}: {ctx.papers_by_file_id[f].title}"
                for f in q["acceptable_file_ids"]
                if f in ctx.papers_by_file_id
            ]
            ref_block += "\n\nAcceptable (neutral/borderline) papers:\n" + "\n".join(acc_titles)

    kf_prompt = (
        f"Question ID: {q['qid']} (category: {q['category']}, expected_behavior: {q.get('expected_behavior', 'answer')})\n"
        f"Question: {q['question']}\n\n"
        f"KEY FACTS ({len(q['key_facts'])} items — grade ONLY these):\n{kf_lines}\n\n"
        f"REFERENCE ANSWER (context only; may mention papers beyond the required list):\n{ref_block}\n\n"
        f"SYSTEM ANSWER:\n{answer_text}\n"
    )
    kf_parsed, u1 = await judge.judge_json(
        KEY_FACT_JUDGE_SYSTEM, kf_prompt, _validate_key_facts(q["key_facts"])
    )
    _add_usage(u1)
    if record_spend_to_ledger:
        async with spend_lock:
            ctx.record_spend(
                source="judge_kf",
                key=key_label,
                model_id=judge_model,
                input_tokens=u1["inputTokens"],
                output_tokens=u1["outputTokens"],
                thinking_tokens=u1["thinkingTokens"],
            )

    kf_items = kf_parsed["key_facts"]
    kf_score = sum(x["score"] for x in kf_items) / len(kf_items) if kf_items else 0.0

    # 2) List grading (and/or count parsing)
    list_metrics: dict[str, Any] | None = None
    stated_count: int | None = None

    if is_list_graded_question(q):
        ext_prompt = (
            f"Question ID: {q['qid']}\n"
            f"Question: {q['question']}\n\n"
            f"SYSTEM ANSWER:\n{answer_text}\n"
        )
        try:
            ext_parsed, u2 = await judge.judge_json(EXTRACT_PAPERS_SYSTEM, ext_prompt, _validate_extract)
            _add_usage(u2)
            if record_spend_to_ledger:
                async with spend_lock:
                    ctx.record_spend(
                        source="judge_extract",
                        key=key_label,
                        model_id=judge_model,
                        input_tokens=u2["inputTokens"],
                        output_tokens=u2["outputTokens"],
                        thinking_tokens=u2["thinkingTokens"],
                    )
        except Exception as exc:
            # Deterministic fallback if Vertex safety/PROHIBITED_CONTENT blocks extraction of an answer
            print(f"[v2-grade WARN] extract fallback for {key_label}: {exc}", flush=True)
            fids_found = sorted(set(re.findall(r"(?<![0-9a-f])([0-9a-f]{10})(?![0-9a-f])", answer_text.lower())))
            det_items = [
                {"title_or_description": f, "authors": "", "year": None}
                for f in fids_found
                if f in ctx.papers_by_file_id
            ]
            ext_parsed = {"items": det_items, "stated_count": parse_count_fallback(answer_text)}

        stated_count = ext_parsed["stated_count"]
        raw_matches = [
            matcher.match_item(it, confident_threshold=conf_thresh)
            for it in ext_parsed["items"]
        ]

        # Batched judge disambiguation for all non-confident items
        uncertain_positions = [i for i, mr in enumerate(raw_matches) if not mr["confident"]]
        if uncertain_positions:
            blocks = []
            valid_fids_by_idx: dict[int, set[str]] = {}
            for j, pos in enumerate(uncertain_positions):
                mr = raw_matches[pos]
                it = mr["item"]
                valid_fids_by_idx[j] = {c["file_id"] for c in mr["top5"]}
                cand_lines = "\n".join(
                    (
                        f"    - {c['file_id']} | {c['year']} | {c['first_author']} | {c['title']}"
                        + (
                            f" (PDF p1 title: {c['page0_title']})"
                            if c.get("page0_title")
                            and _norm_text(c["page0_title"]) != _norm_text(c["title"])
                            else ""
                        )
                        + f" [dk={c['dk_name']}] (fuzzy={c['score']})"
                    )
                    for c in mr["top5"]
                )
                blocks.append(
                    f"Item index={j}:\n"
                    f"  title_or_description: {it['title_or_description']}\n"
                    f"  authors: {it['authors'] or '(none)'}\n"
                    f"  year: {it['year']}\n"
                    f"  Top 5 candidates:\n{cand_lines}"
                )
            dis_prompt = (
                f"Match each of the {len(uncertain_positions)} extracted paper items below to one of its top-5 corpus candidates, or null if none matches:\n\n"
                + "\n\n".join(blocks)
            )
            dis_parsed, u3 = await judge.judge_json(
                DISAMBIGUATE_SYSTEM,
                dis_prompt,
                _validate_disambiguate(len(uncertain_positions), valid_fids_by_idx),
            )
            _add_usage(u3)
            if record_spend_to_ledger:
                async with spend_lock:
                    ctx.record_spend(
                        source="judge_disambig",
                        key=key_label,
                        model_id=judge_model,
                        input_tokens=u3["inputTokens"],
                        output_tokens=u3["outputTokens"],
                        thinking_tokens=u3["thinkingTokens"],
                    )
            for entry in dis_parsed["matches"]:
                pos = uncertain_positions[entry["index"]]
                raw_matches[pos]["matched_file_id"] = entry["file_id"]
                raw_matches[pos]["match_method"] = (
                    "judge_disambiguated" if entry["file_id"] else "judge_none"
                )
                raw_matches[pos]["judge_reason"] = entry["reason"]

        list_metrics = compute_list_metrics(ctx, q, raw_matches, cited_sources)

    count_metrics: dict[str, Any] | None = None
    if q["qid"] in count_qs:
        if stated_count is None:
            stated_count = parse_count_fallback(answer_text)
        expected_c = int(count_qs[q["qid"]])
        count_metrics = {
            "expected_count": expected_c,
            "stated_count": stated_count,
            "abs_error": abs(stated_count - expected_c) if stated_count is not None else None,
        }

    j_costs = ctx.estimate_costs(
        judge_model,
        input_tokens=judge_usage["inputTokens"],
        output_tokens=judge_usage["outputTokens"],
        thinking_tokens=judge_usage["thinkingTokens"],
    )

    return {
        "key_facts": kf_items,
        "key_fact_score": round(kf_score, 6),
        "list_metrics": list_metrics,
        "count_metrics": count_metrics,
        "judge_usage": judge_usage,
        "judge_cost_no_discount_usd": j_costs["cost_no_discount_usd"],
        "judge_cost_with_cache_usd": j_costs["cost_with_cache_usd"],
    }


async def run_v2_grading(ctx: V2Context) -> None:
    responses_path = ctx.run_dir / "responses_v2.jsonl"
    grades_path = ctx.run_dir / "grades_v2.jsonl"
    if not responses_path.exists():
        raise FileNotFoundError(f"Missing {responses_path}")

    # Latest record per (arm, qid)
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    with open(responses_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            r = json.loads(s)
            latest[(r["arm"], r["qid"])] = r

    done_keys: set[tuple[str, str]] = set()
    existing_grades: dict[tuple[str, str], dict[str, Any]] = {}
    if grades_path.exists():
        with open(grades_path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                g = json.loads(s)
                k = (g["arm"], g["qid"])
                done_keys.add(k)
                existing_grades[k] = g

    pending = [
        rec for k, rec in sorted(latest.items()) if k not in done_keys
    ]
    print(
        f"[v2-grade] Loaded {len(latest)} responses; {len(done_keys)} already graded; {len(pending)} pending.",
        flush=True,
    )
    if not pending:
        return

    judge = VertexJudgeClient(ctx.cfg["judge"])
    matcher = CorpusMatcher(ctx.papers)
    sem = asyncio.Semaphore(int(ctx.cfg["judge"].get("max_concurrency", 6)))
    write_lock = asyncio.Lock()
    spend_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    async def _grade_one(rec: dict[str, Any]) -> None:
        if stop_event.is_set():
            return
        if ctx.current_spend_usd(use_no_discount=False) >= ctx.spend_cap_usd():
            stop_event.set()
            print(f"[v2-grade STOP] Spend cap ${ctx.spend_cap_usd():.2f} reached!", flush=True)
            return

        q = ctx.questions_by_id[rec["qid"]]
        key_label = f"{rec['arm']}:{rec['qid']}"
        async with sem:
            if stop_event.is_set():
                return
            res = await grade_single_answer(
                ctx=ctx,
                judge=judge,
                matcher=matcher,
                q=q,
                answer_text=rec.get("answer_text") or "",
                cited_sources=rec.get("sources") or [],
                key_label=key_label,
                spend_lock=spend_lock,
                record_spend_to_ledger=True,
            )

        grade_rec = {
            "arm": rec["arm"],
            "qid": rec["qid"],
            "category": q["category"],
            "question_type": q["type"],
            "rung": q.get("rung"),
            "status": rec.get("status"),
            "wall_time_s": rec.get("wall_time_s"),
            "model_turns": rec.get("model_turns"),
            "tool_turns": rec.get("tool_turns"),
            "tool_calls_total": rec.get("tool_calls_total"),
            "tool_calls_by_name": rec.get("tool_calls_by_name"),
            "hit_turn_cap": rec.get("hit_turn_cap"),
            "hit_timeout": rec.get("hit_timeout"),
            "hit_cost_cap": rec.get("hit_cost_cap"),
            "context_window_tokens": rec.get("context_window_tokens"),
            "cache_hit_fraction": rec.get("cache_hit_fraction"),
            "gen_usage": rec.get("usage"),
            "gen_cost_no_discount_usd": rec.get("cost_no_discount_usd", 0.0),
            "gen_cost_with_cache_usd": rec.get("cost_with_cache_usd", 0.0),
            **res,
        }
        async with write_lock:
            existing_grades[(rec["arm"], rec["qid"])] = grade_rec
            with open(grades_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(grade_rec, ensure_ascii=False) + "\n")
            lm = res.get("list_metrics")
            lstr = (
                f"ext_rec={lm['extracted_recall']} cit_rec={lm['cited_recall']} "
                f"prec={lm['precision']} mn={lm['must_not_hits']} "
                f"inv={lm['invented_papers']}(a={lm['invented_cited_external']},b={lm['invented_nowhere']})"
                if lm
                else "non-list"
            )
            print(
                f"[v2-grade ok] {key_label} | kf={res['key_fact_score']:.2f} | {lstr} | "
                f"j_cost=${res['judge_cost_no_discount_usd']:.4f} | "
                f"running_cached=${ctx.current_spend_usd(False):.4f}",
                flush=True,
            )
            if ctx.current_spend_usd(use_no_discount=False) >= ctx.spend_cap_usd():
                stop_event.set()

    try:
        await asyncio.gather(*[asyncio.create_task(_grade_one(r)) for r in pending])
    finally:
        await judge.close()

    # Rewrite deterministically sorted
    if len(existing_grades) == len(latest):
        with open(grades_path, "w", encoding="utf-8") as f:
            for k in sorted(existing_grades):
                f.write(json.dumps(existing_grades[k], ensure_ascii=False) + "\n")
        print(f"[v2-grade] Finalized sorted {grades_path} ({len(existing_grades)} records).", flush=True)
