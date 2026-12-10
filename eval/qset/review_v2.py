#!/usr/bin/env python3
"""Render a Markdown review sheet from a compiled questions JSONL file."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

CATEGORY_NAMES: dict[str, str] = {
    "list_all": "List-all cardinality ladder",
    "expertise": "Expertise and collaborator finding",
    "synthesis": "Landscape synthesis",
    "methods_data": "Methods and data reuse",
    "numeric_compare": "Cross-study numeric comparison",
    "inventory": "Reporting and inventory",
    "evolution": "Research evolution over time",
    "claim_check": "Claim checking and false premises",
    "metadata_oot": "Out-of-text metadata (expected to fail)",
}


def render_review_markdown(questions: list[dict[str, Any]]) -> str:
    counts = collections.Counter(q["category"] for q in questions)
    categories = [k for k in CATEGORY_NAMES if counts[k] > 0]
    for cat in sorted(counts):
        if cat not in CATEGORY_NAMES:
            categories.append(cat)

    lines: list[str] = [
        "# Question Set Review",
        "",
        f"{len(questions)} questions across {len(categories)} categories.",
        "",
        "## Grading rules",
        "",
        "- Key facts: the judge checks each item against the answer. The reference answer may draw on acceptable papers as well as required ones; it is context for the judge, not a checklist.",
        "- List questions: recall is counted over distinct works (`title_group`), so a preprint and its published version count once. Papers in `acceptable_file_ids` are neutral. Anything outside required and acceptable is a false positive; `must_not` hits are reported separately. Papers named in the answer that do not exist in the corpus are counted as invented.",
        "- Synthesis and evolution questions: `required_file_ids` is a representative anchor set, not the full topic, so citation recall is reported but not used as the headline score.",
        "- Metadata questions: pass if the answer flags that the documents do not hold the figure and does not state an invented number as fact.",
        "",
        "| Group | Questions |",
        "|---|---|",
    ]

    for key in categories:
        label = CATEGORY_NAMES.get(key, key)
        lines.append(f"| {label} | {counts[key]} |")

    lines += ["", "## Questions", ""]
    for key in categories:
        label = CATEGORY_NAMES.get(key, key)
        lines.append(f"### {label}\n")
        for q in [item for item in questions if item["category"] == key]:
            rung_suffix = f", rung {q['rung']}" if q.get("rung") else ""
            lines.append(
                f"**{q['qid']}** ({q['type']}{rung_suffix}, "
                f"{q['required_group_count']} required works, "
                f"{len(q['acceptable_file_ids'])} acceptable, "
                f"{len(q['must_not_file_ids'])} must-not)\n"
            )
            lines.append(f"Q: {q['question']}\n")
            if q.get("definition"):
                lines.append(f"Definition: {q['definition']}\n")
            lines.append(f"Reference: {q['reference_answer']}\n")
            lines.append("Key facts:\n" + "\n".join(f"- {x}" for x in q["key_facts"]) + "\n")
            if q.get("notes"):
                lines.append(f"Note: {q['notes']}\n")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown review sheet from a compiled questions JSONL file."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("questions_v2.jsonl"),
        help="Input questions JSONL path (default: questions_v2.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("questions_v2_review.md"),
        help="Output Markdown path (default: questions_v2_review.md).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    with open(args.questions, encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle if line.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_review_markdown(questions), encoding="utf-8")
    print(f"Wrote {args.out} ({len(questions)} questions)")


if __name__ == "__main__":
    main()
