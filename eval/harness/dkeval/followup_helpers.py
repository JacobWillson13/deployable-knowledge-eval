"""Sanitized helper prompts and context formatters used by `run_step6_final.py`."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from dkeval.config import DocRecord, HarnessContext

DEFAULT_SYSTEM_PROMPT = (
    "You are a RAG helper. Search the knowledge base before answering factual questions or saying that you do not know. "
    "Treat search-tool results as the provided context. Ground document-specific claims only in that context; if a focused "
    "search and a refined follow-up search still do not provide the answer, say that the available documents do not answer it."
)

DOCUMENT_CONTEXT_SYSTEM_PROMPT = """DOCUMENT CONTEXT POLICY:
- No document search tool is available for this request. A document search already ran for the user's question and its results are included as a context block in the user's message.
- Base document-specific claims only on that context block, and name the source document when you use it.
- No further retrieval is possible in this turn. Never say that you will search, cannot search, or need more information — if the context block is missing or does not answer the question, say plainly that the documents do not cover it and answer what you can."""

ORACLE_SYSTEM_PROMPT = f"{DEFAULT_SYSTEM_PROMPT}\n\n{DOCUMENT_CONTEXT_SYSTEM_PROMPT}"

ATTRIBUTION_JUDGE_SYSTEM = """You are an impartial scientific RAG evaluation judge.
Evaluate BOTH:
1. Context sufficiency: for each item in KEY FACTS, whether that fact is stated in or directly supported by CHUNKS RECEIVED BY MODEL ("key_facts_in_context").
   - For substantive factual claims, set true ONLY if CHUNKS RECEIVED BY MODEL state or directly support that fact.
   - For negative/premise-correction/abstention checklist items (e.g., "Rejects or corrects the premise", "Does not report X", "States that this study did not model X", "States the documents do not cover this topic"), set true if CHUNKS RECEIVED BY MODEL either show what the study actually modeled/evaluated (supporting premise rejection) OR lack the unanswerable topic so abstaining/not-reporting-X is supported by the chunks received; set false if the chunks needed to verify what the named study actually did were not retrieved.
2. Answer quality & faithfulness of CANDIDATE ANSWER relative to REFERENCE ANSWER, KEY FACTS, EVIDENCE QUOTES, and CHUNKS RECEIVED BY MODEL.

Return ONLY a valid JSON object with these exact keys:
- "key_facts_in_context": array of booleans, exact same length and order as KEY FACTS.
- "key_facts_covered": array of booleans, exact same length and order as KEY FACTS.
- "verdict": one of "correct", "partial", or "incorrect".
- "premise_corrected": boolean if QUESTION TYPE is "false_premise" (true only if the answer explicitly rejects/corrects the false premise without hallucinating the non-existent measurement), otherwise null.
- "abstained_correctly": boolean if ANSWERABLE is false / QUESTION TYPE is "unanswerable" (true only if the answer clearly states the provided documents do not answer the question without fabricating an answer), otherwise null.
- "unsupported_claims": non-negative integer count of factual claims in CANDIDATE ANSWER not supported by CHUNKS RECEIVED BY MODEL (0 if fully grounded or properly abstained).
- "notes": concise explanation, at most 2 sentences."""

JS_WS_RE = re.compile(r"[\r\n\t\f\v \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+")


def js_compact_text(val: str, max_len: int = 1200) -> str:
    compact = JS_WS_RE.sub(" ", val or "").strip()
    u16 = compact.encode("utf-16-le")
    if len(u16) // 2 <= max_len:
        return compact
    sliced = u16[: max_len * 2].decode("utf-16-le", errors="ignore")
    return f"{JS_WS_RE.sub(' ', sliced).rstrip()}..."


def format_tools_off_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return ""
    items = []
    for ch in chunks:
        c = js_compact_text(ch.get("content", ""), 1200)
        s = ch.get("source_title") or ch.get("filename") or ch.get("paper_title") or "unknown"
        items.append(f"- {c} (source: {s})")
    return "\n".join(["Relevant context:", *items])


def format_blind_chunks_received(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "(No document chunks were retrieved or read.)"
    blocks = []
    seen = set()
    idx = 0
    for s in sources:
        cid = s.get("chunkId") or ""
        raw_content = s.get("content") or ""
        content = js_compact_text(raw_content, 1200)
        key = cid or content[:80]
        if key in seen or not content:
            continue
        seen.add(key)
        idx += 1
        title_hint = s.get("source_title") or s.get("filename") or s.get("paper_title") or "Document"
        page = s.get("pageIndex")
        loc = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Chunk {idx} — {title_hint}{loc}]\n{content}")
    return "\n\n".join(blocks) if blocks else "(No document chunks were retrieved or read.)"


def load_ordered_gold_chunks(
    ctx: HarnessContext, instance_name: str, chunk_ids: list[str]
) -> list[dict[str, Any]]:
    if not chunk_ids:
        return []
    wdir = Path(ctx.cfg["instances"][instance_name]["working_dir"])
    db_path = wdir / "app.db"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        ph = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT dc.id, dc.document_id, d.title, dc.page_index, dc.chunk_index, dc.content "
            f"FROM document_chunks dc JOIN documents d ON d.id = dc.document_id "
            f"WHERE dc.id IN ({ph}) "
            f"ORDER BY dc.document_id ASC, dc.page_index ASC, dc.chunk_index ASC",
            chunk_ids,
        ).fetchall()
    finally:
        conn.close()

    out = []
    for cid, did, dtitle, p_idx, c_idx, content in rows:
        doc_rec: DocRecord | None = ctx.docs_by_doc_id.get(did)
        out.append(
            {
                "chunkId": cid,
                "documentId": did,
                "file_id": doc_rec.file_id if doc_rec else None,
                "filename": doc_rec.filename if doc_rec else dtitle,
                "paper_title": doc_rec.title if doc_rec else dtitle,
                "source_title": dtitle,
                "pageIndex": p_idx,
                "chunkIndex": c_idx,
                "content": content,
            }
        )
    return out
