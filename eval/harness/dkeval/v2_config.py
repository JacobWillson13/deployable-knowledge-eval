from __future__ import annotations

import os

import ast
import csv
import fcntl
import gzip
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

def _expand_env_vars(obj):
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    if isinstance(obj, list):
        return [_expand_env_vars(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    return obj



@dataclass(frozen=True)
class V2PaperRecord:
    file_id: str
    document_id: str
    filename: str
    dk_name: str
    title: str
    page0_title: str
    year: int | None
    authors: str
    first_author: str
    title_group: str


@dataclass
class V2Context:
    cfg: dict[str, Any]
    run_dir: Path
    questions: list[dict[str, Any]]
    questions_by_id: dict[str, dict[str, Any]]
    papers: list[V2PaperRecord]
    papers_by_file_id: dict[str, V2PaperRecord]
    papers_by_doc_id: dict[str, V2PaperRecord]
    file_id_to_group: dict[str, str]
    doc_id_to_group: dict[str, str]

    def get_pricing(self, model_id: str) -> tuple[float, float, float, bool]:
        """Return (input_rate, output_rate, cached_input_rate, cached_is_estimated) per 1M tokens."""
        rates = (self.cfg.get("pricing_per_1m_tokens") or {}).get(model_id, {})
        in_rate = float(rates.get("input", 0.0) or 0.0)
        out_rate = float(rates.get("output", 0.0) or 0.0)
        raw_cached = rates.get("cached_input")
        if raw_cached is None:
            cached_rate = in_rate * 0.10
            cached_est = True
        else:
            cached_rate = float(raw_cached)
            cached_est = bool(rates.get("cached_estimated", False))
        return in_rate, out_rate, cached_rate, cached_est

    def estimate_costs(
        self,
        model_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> dict[str, Any]:
        in_rate, out_rate, cached_rate, cached_est = self.get_pricing(model_id)
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        th_tok = max(0, int(thinking_tokens or 0))
        c_tok = max(0, min(in_tok, int(cached_tokens or 0)))

        billed_out = out_tok + th_tok
        cost_no_discount = (in_tok * in_rate + billed_out * out_rate) / 1_000_000.0
        uncached_in = max(0, in_tok - c_tok)
        cost_with_cache = (
            uncached_in * in_rate + c_tok * cached_rate + billed_out * out_rate
        ) / 1_000_000.0
        return {
            "cost_no_discount_usd": round(cost_no_discount, 6),
            "cost_with_cache_usd": round(cost_with_cache, 6),
            "cached_price_estimated": cached_est,
            "rates_per_1m": {
                "input": in_rate,
                "output": out_rate,
                "cached_input": round(cached_rate, 6),
            },
        }

    def spend_ledger_path(self) -> Path:
        return self.run_dir / "spend_ledger.jsonl"

    def current_spend_usd(self, use_no_discount: bool = True) -> float:
        p = self.spend_ledger_path()
        if not p.exists():
            return 0.0
        total = 0.0
        field = "cost_no_discount_usd" if use_no_discount else "cost_with_cache_usd"
        with open(p, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                r = json.loads(s)
                total += float(r.get(field, 0.0) or 0.0)
        return total

    def record_spend(
        self,
        source: str,
        key: str,
        model_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> dict[str, Any]:
        costs = self.estimate_costs(
            model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            cached_tokens=cached_tokens,
        )
        running_no_disc = self.current_spend_usd(use_no_discount=True) + costs["cost_no_discount_usd"]
        running_cached = self.current_spend_usd(use_no_discount=False) + costs["cost_with_cache_usd"]
        rec = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "key": key,
            "model": model_id,
            "inputTokens": int(input_tokens or 0),
            "outputTokens": int(output_tokens or 0),
            "thinkingTokens": int(thinking_tokens or 0),
            "cachedTokens": int(cached_tokens or 0),
            "cost_no_discount_usd": costs["cost_no_discount_usd"],
            "cost_with_cache_usd": costs["cost_with_cache_usd"],
            "cached_price_estimated": costs["cached_price_estimated"],
            "running_no_discount_usd": round(running_no_disc, 6),
            "running_with_cache_usd": round(running_cached, 6),
        }
        with open(self.spend_ledger_path(), "a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return rec

    def spend_cap_usd(self) -> float:
        # User-set safety cap (USD); override via limits.spend_cap_usd in config_v2.yaml.
        return float((self.cfg.get("limits") or {}).get("spend_cap_usd", 10.0))

    def per_question_cost_cap_usd(self) -> float:
        # User-set per-question safety cap (USD); override via limits.per_question_cost_cap_usd.
        return float((self.cfg.get("limits") or {}).get("per_question_cost_cap_usd", 10.0))

    def lookup_chunk_texts_from_db(self, instance_name: str, chunk_ids: list[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        db_path = Path(self.cfg["instances"][instance_name]["working_dir"]) / "app.db"
        if not db_path.exists():
            return {}
        out: dict[str, str] = {}
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            for i in range(0, len(chunk_ids), 200):
                batch = chunk_ids[i : i + 200]
                ph = ",".join("?" for _ in batch)
                for cid, content in cur.execute(
                    f"SELECT id, content FROM document_chunks WHERE id IN ({ph})",
                    batch,
                ):
                    out[cid] = content
        finally:
            conn.close()
        return out


def _resolve_v2_run_dir(cfg: dict[str, Any], run_dir_arg: str | None, create_if_missing: bool) -> Path:
    runs_root = Path(cfg["inputs"]["runs_dir"]).expanduser()
    runs_root.mkdir(parents=True, exist_ok=True)
    if run_dir_arg:
        p = Path(run_dir_arg).expanduser()
        if not p.is_absolute() and not str(run_dir_arg).startswith("."):
            p = runs_root / run_dir_arg
        if create_if_missing:
            p.mkdir(parents=True, exist_ok=True)
        return p

    if not create_if_missing:
        subdirs = sorted([d for d in runs_root.iterdir() if d.is_dir() and "v2" in d.name])
        if subdirs:
            return subdirs[-1]
        raise FileNotFoundError(f"No v2 run directory found in {runs_root}; pass --run-dir")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_v2")
    p = runs_root / ts
    p.mkdir(parents=True, exist_ok=True)
    return p


def _extract_page0_title(page0: str, first_author: str = "") -> str:
    if not page0:
        return ""
    cleaned = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", page0[:2000])
    raw_lines = [ln.rstrip() for ln in cleaned.splitlines()]
    # Rejoin split drop-cap lines like " xample study..." + "E"
    lines: list[str] = []
    i = 0
    while i < len(raw_lines):
        cur = raw_lines[i]
        if (
            i + 1 < len(raw_lines)
            and re.match(r"^\s+[a-z]", cur)
            and re.match(r"^[A-Z]$", raw_lines[i + 1].strip())
        ):
            lines.append(raw_lines[i + 1].strip() + cur.lstrip())
            i += 2
            continue
        lines.append(cur.strip())
        i += 1

    boilerplate = re.compile(
        r"^(bioRxiv|medRxiv|arXiv|doi:|https?://|copyright|all rights reserved|"
        r"\(which was not|available under|preprint|published|received|accepted|"
        r"open access|research article|original article|review article|article\b|"
        r"journal of|proceedings of|vol\.|pp\.|issn|isbn|\d{4}\s+the author)",
        re.I,
    )
    stop_line = re.compile(
        r"^(abstract\b|summary\b|introduction\b|keywords?\b|corresponding author|1\s+introduction|"
        r"department of|university of|college of|institute of)",
        re.I,
    )
    fa_tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", first_author or "")]
    fa_last = fa_tokens[-1] if fa_tokens else ""

    title_parts: list[str] = []
    for ln in lines[:30]:
        if not ln:
            if title_parts:
                break
            continue
        if boilerplate.search(ln):
            continue
        if stop_line.search(ln):
            break
        # Stop if line looks like the author list containing first author surname
        if title_parts and fa_last and fa_last in ln.lower() and ("," in ln or len(ln.split()) <= 14):
            break
        if len(ln) <= 3 and not title_parts:
            continue
        title_parts.append(ln)
        if sum(len(x) for x in title_parts) > 260:
            break
    return re.sub(r"\s+", " ", " ".join(title_parts)).strip()[:300]


def _load_page0_titles(fulltext_path: Path | None, meta_fa: dict[str, str]) -> dict[str, str]:
    if not fulltext_path or not fulltext_path.exists():
        return {}
    out: dict[str, str] = {}
    with gzip.open(fulltext_path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            j = json.loads(s)
            fid = j.get("file_id", "")
            pages = j.get("pages")
            if isinstance(pages, str):
                try:
                    pages = ast.literal_eval(pages)
                except Exception:
                    pages = [pages]
            p0 = pages[0] if isinstance(pages, list) and pages else ""
            out[fid] = _extract_page0_title(p0, meta_fa.get(fid, ""))
    return out


def load_v2_context(
    config_path: str | Path,
    run_dir_arg: str | None = None,
    create_run_dir: bool = True,
) -> V2Context:
    cfg = _expand_env_vars(yaml.safe_load(Path(config_path).read_text(encoding="utf-8")))
    run_dir = _resolve_v2_run_dir(cfg, run_dir_arg, create_if_missing=create_run_dir)

    questions: list[dict[str, Any]] = []
    q_path = Path(cfg["inputs"]["questions_v2_jsonl"]).expanduser()
    with open(q_path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                questions.append(json.loads(s))
    questions_by_id = {q["qid"]: q for q in questions}

    doc_map: dict[str, dict[str, str]] = {}
    with open(Path(cfg["inputs"]["doc_map_csv"]).expanduser(), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            doc_map[row["file_id"].strip()] = row

    meta_rows = list(csv.DictReader(open(Path(cfg["inputs"]["metadata_csv"]).expanduser(), encoding="utf-8")))
    meta_fa = {r["file_id"].strip(): (r.get("first_author") or "").strip() for r in meta_rows}
    ft_cfg = cfg["inputs"].get("fulltext_jsonl_gz")
    ft_path = Path(ft_cfg).expanduser() if ft_cfg else None
    page0_titles = _load_page0_titles(ft_path, meta_fa)

    papers: list[V2PaperRecord] = []
    for row in meta_rows:
        fid = row["file_id"].strip()
        dm = doc_map.get(fid, {})
        fname = dm.get("filename", "").strip()
        dk_name = fname[:-4] if fname.lower().endswith(".pdf") else fname
        raw_yr = (row.get("year") or "").strip()
        yr = int(raw_yr) if raw_yr.isdigit() else None
        papers.append(
            V2PaperRecord(
                file_id=fid,
                document_id=dm.get("document_id", "").strip(),
                filename=fname,
                dk_name=dk_name,
                title=(row.get("title") or dm.get("title") or "").strip(),
                page0_title=page0_titles.get(fid, ""),
                year=yr,
                authors=(row.get("authors") or "").strip(),
                first_author=(row.get("first_author") or "").strip(),
                title_group=(row.get("title_group") or fid).strip(),
            )
        )

    papers_by_file_id = {p.file_id: p for p in papers}
    papers_by_doc_id = {p.document_id: p for p in papers if p.document_id}
    file_id_to_group = {p.file_id: p.title_group for p in papers}
    doc_id_to_group = {p.document_id: p.title_group for p in papers if p.document_id}

    return V2Context(
        cfg=cfg,
        run_dir=run_dir,
        questions=questions,
        questions_by_id=questions_by_id,
        papers=papers,
        papers_by_file_id=papers_by_file_id,
        papers_by_doc_id=papers_by_doc_id,
        file_id_to_group=file_id_to_group,
        doc_id_to_group=doc_id_to_group,
    )
