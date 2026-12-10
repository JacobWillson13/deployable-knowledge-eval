from __future__ import annotations

import os

import csv
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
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
class DocRecord:
    file_id: str
    document_id: str
    filename: str
    title: str
    chunk_count: int
    tiers: tuple[str, ...]


@dataclass
class HarnessContext:
    cfg: dict[str, Any]
    config_path: Path
    run_dir: Path
    questions: list[dict[str, Any]]
    questions_by_id: dict[str, dict[str, Any]]
    docs_by_file_id: dict[str, DocRecord]
    docs_by_doc_id: dict[str, DocRecord]

    def docs_in_tier(self, tier_name: str) -> list[DocRecord]:
        tag = self.cfg["tiers"][tier_name]["tag"]
        return [d for d in self.docs_by_file_id.values() if tag in d.tiers]

    def lookup_chunk_texts_from_db(self, instance_name: str, chunk_ids: list[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        wdir = Path(self.cfg["instances"][instance_name]["working_dir"])
        db_path = wdir / "app.db"
        if not db_path.exists():
            return {}
        unique_ids = list(dict.fromkeys(chunk_ids))
        out: dict[str, str] = {}
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            for start in range(0, len(unique_ids), 200):
                batch = unique_ids[start : start + 200]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT id, content FROM document_chunks WHERE id IN ({placeholders})",
                    batch,
                ).fetchall()
                for cid, content in rows:
                    out[cid] = content
        finally:
            conn.close()
        return out

    def estimate_cost_usd(
        self,
        model_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
    ) -> float:
        rates = self.cfg.get("pricing_per_1m_tokens", {}).get(model_id, {})
        in_rate = float(rates.get("input", 0.0) or 0.0)
        out_rate = float(rates.get("output", 0.0) or 0.0)
        # Thinking tokens are billed at the output token rate
        billed_out = (output_tokens or 0) + (thinking_tokens or 0)
        return ((input_tokens or 0) * in_rate + billed_out * out_rate) / 1_000_000.0


def resolve_run_dir(cfg: dict[str, Any], run_dir_arg: str | None, create_if_missing: bool) -> Path:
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
        subdirs = sorted([d for d in runs_root.iterdir() if d.is_dir()])
        if not subdirs:
            raise FileNotFoundError(f"No existing run directories under {runs_root}")
        return subdirs[-1]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = runs_root / ts
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_context(
    config_path: str | Path,
    run_dir_arg: str | None = None,
    create_run_dir: bool = True,
) -> HarnessContext:
    cpath = Path(config_path).expanduser().resolve()
    with open(cpath, encoding="utf-8") as f:
        cfg = _expand_env_vars(yaml.safe_load(f))

    run_dir = resolve_run_dir(cfg, run_dir_arg, create_if_missing=create_run_dir)

    questions: list[dict[str, Any]] = []
    with open(Path(cfg["inputs"]["questions_jsonl"]).expanduser(), encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                questions.append(json.loads(ln))
    questions_by_id = {q["qid"]: q for q in questions}

    docs_by_file_id: dict[str, DocRecord] = {}
    docs_by_doc_id: dict[str, DocRecord] = {}
    with open(Path(cfg["inputs"]["doc_map_csv"]).expanduser(), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tiers_tuple = tuple(t for t in row["tiers"].split(";") if t)
            rec = DocRecord(
                file_id=row["file_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                title=row["title"],
                chunk_count=int(row["chunk_count"]),
                tiers=tiers_tuple,
            )
            docs_by_file_id[rec.file_id] = rec
            docs_by_doc_id[rec.document_id] = rec

    return HarnessContext(
        cfg=cfg,
        config_path=cpath,
        run_dir=run_dir,
        questions=questions,
        questions_by_id=questions_by_id,
        docs_by_file_id=docs_by_file_id,
        docs_by_doc_id=docs_by_doc_id,
    )
