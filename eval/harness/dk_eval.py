#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from dkeval.config import load_context
from dkeval.grader import run_grading
from dkeval.reporter import generate_report
from dkeval.retrieval import run_retrieval
from dkeval.runner import run_evaluation
from dkeval.v2_config import load_v2_context
from dkeval.v2_grader import run_v2_grading
from dkeval.v2_reporter import generate_v2_report
from dkeval.v2_runner import run_v2_evaluation
from dkeval.v2_tests import run_v2_tests

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_V2_CONFIG = Path(__file__).resolve().parent / "config_v2.yaml"


def _split_csv_arg(val: str | None) -> list[str] | None:
    if not val:
        return None
    items = [x.strip() for x in val.split(",") if x.strip()]
    return items or None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dk_eval.py",
        description="Deployable Knowledge (DK) Evaluation Harness",
    )
    p.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to config.yaml (default: ./config.yaml)",
    )
    p.add_argument(
        "--run-dir",
        default=None,
        help="Output run folder name or path under $DK_EVAL_ROOT/runs/<timestamp>/ "
        "(defaults to new timestamp for retrieval/run, or latest run folder for grade/report)",
    )

    sub = p.add_subparsers(dest="subcommand", required=True)

    p_ret = sub.add_parser("retrieval", help="Evaluate semantic, BM25, and hybrid retrieval")
    p_ret.add_argument("--instances", default=None, help="Comma-separated instances (nomic,gemini)")
    p_ret.add_argument("--tiers", default=None, help="Comma-separated tiers (core10,t100,full)")
    p_ret.add_argument("--questions", default=None, help="Comma-separated qids (e.g. q01,q23,q40)")
    p_ret.add_argument("--top-k", type=int, default=20, help="Search topK (default: 20)")

    p_run = sub.add_parser("run", help="Run DK chat arms across tiers and questions")
    p_run.add_argument(
        "--mode",
        choices=["tools_off", "tools_on", "default"],
        default="default",
        help="Run mode: tools_off, tools_on, or default (both according to default_plan)",
    )
    p_run.add_argument("--arms", default=None, help="Comma-separated arms (e.g. A1,A2,A3,A4,A5)")
    p_run.add_argument("--tiers", default=None, help="Comma-separated tiers (e.g. core10,t100,full)")
    p_run.add_argument("--questions", default=None, help="Comma-separated qids (e.g. q01,q23,q40)")

    sub.add_parser("grade", help="Blind-grade responses with Vertex gemini-3.5-flash + rapidfuzz")
    sub.add_parser("report", help="Generate Markdown report and CSV tables with bootstrap 95%% CIs")

    # qset_v2 subcommands
    p_v2_run = sub.add_parser("v2-run", help="Run qset_v2 named arms (Gemma memory-safe + Vertex 200k env)")
    p_v2_run.add_argument("--v2-config", default=str(DEFAULT_V2_CONFIG), help="Path to config_v2.yaml")
    p_v2_run.add_argument("--arms", default=None, help="Comma-separated v2 arms (e.g. P1,P2,P3,P4)")
    p_v2_run.add_argument("--questions", default=None, help="Comma-separated qids (e.g. v2_01,v2_03)")
    p_v2_run.add_argument("--pilot", action="store_true", help="Run only pilot_questions from config_v2.yaml")
    p_v2_run.add_argument("--vertex-concurrency", type=int, default=None, help="Max concurrent Vertex requests")

    p_v2_grade = sub.add_parser("v2-grade", help="Grade qset_v2 responses (key facts + list extraction/matching + counts)")
    p_v2_grade.add_argument("--v2-config", default=str(DEFAULT_V2_CONFIG), help="Path to config_v2.yaml")

    p_v2_rep = sub.add_parser("v2-report", help="Generate qset_v2 Markdown report and CSV tables")
    p_v2_rep.add_argument("--v2-config", default=str(DEFAULT_V2_CONFIG), help="Path to config_v2.yaml")

    p_v2_test = sub.add_parser("v2-test", help="Run qset_v2 grader unit tests on fake perfect & flawed answers")
    p_v2_test.add_argument("--v2-config", default=str(DEFAULT_V2_CONFIG), help="Path to config_v2.yaml")
    p_v2_test.add_argument("--no-live-judge", action="store_true", help="Skip live Vertex judge test cases")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.subcommand.startswith("v2-"):
        create_dir = args.subcommand in ("v2-run", "v2-test")
        v2_ctx = load_v2_context(args.v2_config, run_dir_arg=args.run_dir, create_run_dir=create_dir)
        if args.subcommand == "v2-run":
            asyncio.run(
                run_v2_evaluation(
                    v2_ctx,
                    arms_filter=_split_csv_arg(args.arms),
                    qids_filter=_split_csv_arg(args.questions),
                    pilot_only=args.pilot,
                    vertex_concurrency=args.vertex_concurrency,
                )
            )
        elif args.subcommand == "v2-grade":
            asyncio.run(run_v2_grading(v2_ctx))
        elif args.subcommand == "v2-report":
            generate_v2_report(v2_ctx)
        elif args.subcommand == "v2-test":
            res = asyncio.run(run_v2_tests(v2_ctx, include_live_judge=not args.no_live_judge))
            if not res["all_passed"]:
                raise SystemExit(1)
        return

    create_dir = args.subcommand in ("retrieval", "run")
    ctx = load_context(args.config, run_dir_arg=args.run_dir, create_run_dir=create_dir)

    if args.subcommand == "retrieval":
        asyncio.run(
            run_retrieval(
                ctx,
                instances_filter=_split_csv_arg(args.instances),
                tiers_filter=_split_csv_arg(args.tiers),
                qids_filter=_split_csv_arg(args.questions),
                top_k=args.top_k,
            )
        )
    elif args.subcommand == "run":
        asyncio.run(
            run_evaluation(
                ctx,
                mode_arg=args.mode,
                arms_filter=_split_csv_arg(args.arms),
                tiers_filter=_split_csv_arg(args.tiers),
                qids_filter=_split_csv_arg(args.questions),
            )
        )
    elif args.subcommand == "grade":
        asyncio.run(run_grading(ctx))
    elif args.subcommand == "report":
        generate_report(ctx)


if __name__ == "__main__":
    main()
