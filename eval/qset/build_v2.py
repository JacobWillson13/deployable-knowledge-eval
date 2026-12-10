#!/usr/bin/env python3
"""Resolve qset_v2 evidence quotes to DK chunk IDs and write questions_v2.jsonl."""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

LIG = str.maketrans(
    {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "‐": "-",
    }
)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(LIG)).strip().lower()


def dehy(text: str) -> str:
    return re.sub(r"(\w)- (\w)", r"\1\2", text)


def load_qdefs_module(qdefs_path: Path) -> list[dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("qdefs_module", qdefs_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load question definitions module: {qdefs_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    questions = getattr(module, "Q", None)
    if not isinstance(questions, list):
        raise ValueError(f"Module {qdefs_path} must define a list named Q")
    return questions


def load_meta_rows(meta_path: Path) -> dict[str, dict[str, str]]:
    with open(meta_path, encoding="utf-8", newline="") as handle:
        return {row["file_id"].strip(): row for row in csv.DictReader(handle)}


def build_question_set(
    qdefs: list[dict[str, Any]],
    meta_path: Path,
    chunks_path: Path,
    output_path: Path,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    meta = load_meta_rows(meta_path)
    by_file: dict[str, list[dict[str, Any]]] = {}
    doc_ids: dict[str, str] = {}

    opener = gzip.open if chunks_path.suffix == ".gz" else open
    with opener(chunks_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            chunk["_n"] = norm(chunk["content"])
            chunk["_d"] = dehy(chunk["_n"])
            by_file.setdefault(chunk["file_id"], []).append(chunk)
            doc_ids[chunk["file_id"]] = chunk["document_id"]

    fails: list[tuple[str, str, str]] = []
    out: list[dict[str, Any]] = []

    for q in qdefs:
        ev = []
        for fid, quote in q["evidence"]:
            nq = norm(quote)
            hits = [c for c in by_file.get(fid, []) if nq in c["_n"]] or [
                c for c in by_file.get(fid, []) if dehy(nq) in c["_d"]
            ]
            if not hits:
                fails.append((q["qid"], fid, quote))
            ev.append(
                {
                    "file_id": fid,
                    "quote": quote,
                    "chunk_ids": [c["chunk_id"] for c in hits],
                    "pages": sorted({c["page_index"] for c in hits}),
                }
            )

        ids = set(q["required"]) | set(q["acceptable"]) | set(q["must_not"]) | {e["file_id"] for e in ev}
        missing = [i for i in ids if i not in meta or i not in doc_ids]
        if missing:
            raise KeyError(f"Missing file_ids for {q['qid']}: {missing}")

        def fmt_title(fid: str) -> str:
            row = meta[fid]
            return f"{row['year']} {row['first_author']}: {row['title']}"

        rec: dict[str, Any] = {
            k: q[k]
            for k in [
                "qid",
                "category",
                "type",
                "question",
                "reference_answer",
                "key_facts",
                "answerable",
                "expected_behavior",
                "valid_tiers",
            ]
        }
        rec.update(
            rung=q.get("rung"),
            definition=q.get("definition"),
            notes=q.get("notes"),
            required_file_ids=q["required"],
            acceptable_file_ids=q["acceptable"],
            must_not_file_ids=q["must_not"],
            required_document_ids=[doc_ids[f] for f in q["required"]],
            acceptable_document_ids=[doc_ids[f] for f in q["acceptable"]],
            must_not_document_ids=[doc_ids[f] for f in q["must_not"]],
            required_titles=[fmt_title(f) for f in q["required"]],
            evidence=ev,
            source_chunk_ids=sorted({c for e in ev for c in e["chunk_ids"]}),
            title_group={f: str(meta[f]["title_group"]) for f in sorted(ids)},
            required_group_count=len({meta[f]["title_group"] for f in q["required"]})
            if q["required"]
            else 0,
        )
        out.append(rec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in out:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return out, fails


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve question-definition evidence quotes against exported chunks."
    )
    parser.add_argument(
        "--qdefs",
        type=Path,
        required=True,
        help="Path to a Python module defining Q (e.g. examples/qdefs_example.py).",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path("meta.csv"),
        help="Corpus metadata CSV indexed by file_id (default: meta.csv).",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("chunks.jsonl.gz"),
        help="Exported DK chunks JSONL or JSONL.GZ (default: chunks.jsonl.gz).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("questions_v2.jsonl"),
        help="Output JSONL path (default: questions_v2.jsonl).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    qdefs = load_qdefs_module(args.qdefs)
    out, fails = build_question_set(qdefs, args.meta, args.chunks, args.out)
    total_quotes = sum(len(q["evidence"]) for q in qdefs)
    print(f"{len(out)} questions; {total_quotes} quotes; {len(fails)} unresolved")
    for item in fails:
        print("  FAIL", item)


if __name__ == "__main__":
    main()
