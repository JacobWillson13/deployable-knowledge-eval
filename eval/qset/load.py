#!/usr/bin/env python3
"""Helpers to load exported full-text pages, metadata CSV, and abstracts JSONL."""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import json
from pathlib import Path
from typing import Any


def _parse_literal(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except Exception:
            return value
    return value


def load_full(fulltext_path: str | Path = "fulltext.jsonl.gz") -> dict[str, dict[str, Any]]:
    path = Path(fulltext_path)
    opener = gzip.open if path.suffix == ".gz" else open
    docs: dict[str, dict[str, Any]] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            pages = _parse_literal(record["pages"])
            refs_start = _parse_literal(record.get("refs_start"))
            if isinstance(refs_start, dict) and refs_start:
                pi, co = int(refs_start["page_index"]), int(refs_start["char_offset"])
                body = "\n".join(pages[:pi]) + "\n" + pages[pi][:co]
                refs = pages[pi][co:] + "\n".join(pages[pi + 1 :])
            else:
                body = "\n".join(pages)
                refs = ""
            docs[record["file_id"]] = {
                "title": record["title"],
                "year": record["year"],
                "body": body,
                "refs": refs,
                "pages": pages,
            }
    return docs


def load_meta(meta_path: str | Path = "meta.csv") -> dict[str, dict[str, str]]:
    with open(meta_path, encoding="utf-8", newline="") as handle:
        return {row["file_id"].strip(): row for row in csv.DictReader(handle)}


def load_abstracts(abstracts_path: str | Path = "abstracts.jsonl") -> dict[str, dict[str, Any]]:
    with open(abstracts_path, encoding="utf-8") as handle:
        return {json.loads(line)["file_id"]: json.loads(line) for line in handle if line.strip()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect exported corpus artifacts.")
    parser.add_argument("--fulltext", type=Path, default=None, help="Path to fulltext.jsonl.gz")
    parser.add_argument("--meta", type=Path, default=None, help="Path to meta.csv")
    parser.add_argument("--abstracts", type=Path, default=None, help="Path to abstracts.jsonl")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.fulltext:
        docs = load_full(args.fulltext)
        print(f"Loaded {len(docs)} fulltext documents from {args.fulltext}")
    if args.meta:
        meta = load_meta(args.meta)
        print(f"Loaded {len(meta)} metadata rows from {args.meta}")
    if args.abstracts:
        abstracts = load_abstracts(args.abstracts)
        print(f"Loaded {len(abstracts)} abstracts from {args.abstracts}")


if __name__ == "__main__":
    main()
