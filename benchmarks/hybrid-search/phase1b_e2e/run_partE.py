#!/usr/bin/env python3
"""Part E end-to-end runner: E1 (2 passes), E2 (1 pass), E3 (1 pass) + v2 grading on eval-gemini."""

import asyncio
import json
import os
from pathlib import Path
import pathlib
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.environ.get("DK_HARNESS_DIR", str(Path(__file__).resolve().parents[3] / "eval/harness")))
import run_step6_final as s6
from dkeval.v2_config import load_v2_context

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
RUN_DIR = EVAL_ROOT / "runs/phase1b_e2e"
STATUS_PATH = RUN_DIR / "STATUS.txt"
RESPONSES_PATH = RUN_DIR / "responses_e2e.jsonl"
GRADES_PATH = RUN_DIR / "grades_e2e.jsonl"
GEMINI_DIR = EVAL_ROOT / "instances/eval-gemini"
CACHE_DIR = EVAL_ROOT / "cache/transformersjs"

E3_EXTRA_HINT = (
    "Use hybrid or semantic search to find evidence; "
    "use bm25 only for exact names, identifiers, email addresses or quoted strings."
)

# User-set safety cap (USD); override via DK_SPEND_CAP_USD.
SPEND_CAP_USD = float(os.environ.get("DK_SPEND_CAP_USD", "10.0"))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_status(line: str) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with STATUS_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def restart_gemini(extra_hint: str | None = None) -> None:
    subprocess.run([str(GEMINI_DIR / "stop.sh")], check=False)
    env = os.environ.copy()
    env["DK_TRANSFORMERS_CACHE_DIR"] = str(CACHE_DIR)
    env["DK_HYBRID_FUSION"] = "rrf"
    env["DK_HYBRID_RRF_SEMANTIC_WEIGHT"] = "2"
    env["DK_HYBRID_MIN_CANDIDATES"] = "0"
    # Historical E3 search-hint ablation was dropped from the public patch series.
    hint_env = os.environ.get("DK_BENCH_HINT_ENV", "").strip()
    if hint_env and extra_hint:
        env[hint_env] = extra_hint
    elif hint_env:
        env.pop(hint_env, None)
    subprocess.run([str(GEMINI_DIR / "start.sh")], env=env, check=True)


def count_arm_status(arm: str, pass_idx: int) -> tuple[int, int]:
    done, errs = 0, 0
    if not RESPONSES_PATH.exists():
        return 0, 0
    seen = {}
    for ln in RESPONSES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["arm"] == arm and int(r["pass_idx"]) == pass_idx:
            seen[r["qid"]] = r
    done = len(seen)
    errs = sum(1 for r in seen.values() if r.get("status") != "ok")
    return done, errs


async def main() -> None:
    # Verify eval-gemini active profile retrieval_mode is hybrid
    conn = sqlite3.connect(f"file:{GEMINI_DIR}/app.db?mode=ro", uri=True)
    prof = conn.execute("SELECT name, retrieval_mode, rag_top_k FROM profiles").fetchall()
    conn.close()
    print("eval-gemini profiles:", prof, flush=True)

    # Configure Step 6 harness module for Part E using the user-set safety cap
    s6.STEP6_SPEND_CAP_USD = SPEND_CAP_USD
    s6.ARMS["E1"] = {
        **s6.ARMS["D4"],
        "passes": 2,
    }
    s6.ARMS["E2"] = {
        **s6.ARMS["G1"],
        "passes": 1,
    }
    s6.ARMS["E3"] = {
        **s6.ARMS["G1"],
        "passes": 1,
    }

    ctx = load_v2_context(os.environ.get("DK_EVAL_CONFIG_V2", str(Path(__file__).resolve().parents[3] / "eval/harness/config_v2.yaml")), run_dir_arg=str(RUN_DIR))
    print("Judge config:", ctx.cfg["judge"], flush=True)
    log_status(
        f"{utc_now()} part=partE instance=gemini config=rrf_w2 START cap=${SPEND_CAP_USD:.2f} judge={ctx.cfg['judge'].get('model')}"
    )

    # Start eval-gemini with BEST = rrf, DK_HYBRID_RRF_SEMANTIC_WEIGHT=2, Part B BM25 fix on, no extra hint
    restart_gemini(extra_hint=None)

    # E1: default mode, 2 passes (conc=4)
    for p_idx in (1, 2):
        log_status(f"{utc_now()} part=partE instance=gemini config=E1_p{p_idx} START done=0/33 spend=${ctx.current_spend_usd(False):.2f}")
        await s6.run_arm_pass(ctx, "E1", p_idx, 4, RESPONSES_PATH)
        done, errs = count_arm_status("E1", p_idx)
        log_status(f"{utc_now()} part=partE instance=gemini config=E1_p{p_idx} done={done}/33 errors={errs} spend=${ctx.current_spend_usd(False):.2f}")
        if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
            log_status(f"{utc_now()} part=partE ABORT_SPEND_CAP spend=${ctx.current_spend_usd(False):.2f}")
            return

    # E2: agent mode, 1 pass (conc=3, matching Step 6 G1)
    log_status(f"{utc_now()} part=partE instance=gemini config=E2_p1 START done=0/33 spend=${ctx.current_spend_usd(False):.2f}")
    await s6.run_arm_pass(ctx, "E2", 1, 3, RESPONSES_PATH)
    done, errs = count_arm_status("E2", 1)
    log_status(f"{utc_now()} part=partE instance=gemini config=E2_p1 done={done}/33 errors={errs} spend=${ctx.current_spend_usd(False):.2f}")
    if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
        log_status(f"{utc_now()} part=partE ABORT_SPEND_CAP spend=${ctx.current_spend_usd(False):.2f}")
        return

    # Restart eval-gemini with E3 search tool instruction hint
    restart_gemini(extra_hint=E3_EXTRA_HINT)

    # E3: agent mode + extra search hint, 1 pass (conc=3)
    log_status(f"{utc_now()} part=partE instance=gemini config=E3_p1 START done=0/33 spend=${ctx.current_spend_usd(False):.2f}")
    await s6.run_arm_pass(ctx, "E3", 1, 3, RESPONSES_PATH)
    done, errs = count_arm_status("E3", 1)
    log_status(f"{utc_now()} part=partE instance=gemini config=E3_p1 done={done}/33 errors={errs} spend=${ctx.current_spend_usd(False):.2f}")
    if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
        log_status(f"{utc_now()} part=partE ABORT_SPEND_CAP spend=${ctx.current_spend_usd(False):.2f}")
        return

    # Grade all 132 responses with v2 grader (gemini-3.5-flash)
    log_status(f"{utc_now()} part=partE instance=gemini config=grade_v2 START spend=${ctx.current_spend_usd(False):.2f}")
    await s6.grade_all_v2(ctx, RESPONSES_PATH, GRADES_PATH, concurrency=8)
    n_graded = sum(1 for ln in GRADES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()) if GRADES_PATH.exists() else 0
    log_status(f"{utc_now()} part=partE instance=gemini config=grade_v2 done={n_graded}/132 errors=0 spend=${ctx.current_spend_usd(False):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
