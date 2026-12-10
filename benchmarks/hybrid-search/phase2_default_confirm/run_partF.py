#!/usr/bin/env python3
"""Default-mode confirmation run: F1 (rerank+ettin+BM25 fix, 2p) and F2 (rrf w=2+BM25 fix, p3-4) + v2 grading."""

import asyncio
import json
import os
from pathlib import Path
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.environ.get("DK_HARNESS_DIR", str(Path(__file__).resolve().parents[3] / "eval/harness")))
import run_step6_final as s6
from dkeval.v2_config import load_v2_context

EVAL_ROOT = pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()
RUN_DIR = EVAL_ROOT / "runs/phase2_default_confirm"
STATUS_PATH = RUN_DIR / "STATUS.txt"
RESPONSES_PATH = RUN_DIR / "responses_f.jsonl"
GRADES_PATH = RUN_DIR / "grades_f.jsonl"
GEMINI_DIR = EVAL_ROOT / "instances/eval-gemini"
CACHE_DIR = EVAL_ROOT / "cache/transformersjs"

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


def restart_gemini(fusion: str, rrf_weight: str = "1") -> None:
    subprocess.run([str(GEMINI_DIR / "stop.sh")], check=False)
    env = os.environ.copy()
    env["DK_TRANSFORMERS_CACHE_DIR"] = str(CACHE_DIR)
    env["DK_HYBRID_FUSION"] = fusion
    env["DK_HYBRID_RRF_SEMANTIC_WEIGHT"] = rrf_weight
    env["DK_HYBRID_MIN_CANDIDATES"] = "0"
    env["RAG_CROSS_ENCODER"] = "ettin-32m"
    subprocess.run([str(GEMINI_DIR / "start.sh")], env=env, check=True)


def count_arm_pass(arm: str, pass_idx: int) -> tuple[int, int]:
    if not RESPONSES_PATH.exists():
        return 0, 0
    seen = {}
    for ln in RESPONSES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["arm"] == arm and int(r["pass_idx"]) == pass_idx:
            seen[r["qid"]] = r
    return len(seen), sum(1 for r in seen.values() if r.get("status") != "ok")


async def run_pass_paced(ctx, arm: str, pass_idx: int) -> None:
    done = s6.load_done_keys(RESPONSES_PATH)
    qids = [q["qid"] for q in ctx.questions if (arm, pass_idx, q["qid"]) not in done]
    log_status(f"{utc_now()} part=confirm instance=gemini config={arm}_p{pass_idx} START pending={len(qids)}/33 spend=${ctx.current_spend_usd(False):.2f}")
    if not qids:
        return

    consecutive_429 = 0
    for idx, qid in enumerate(qids, start=1):
        if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
            log_status(f"{utc_now()} part=confirm ABORT_SPEND_CAP spend=${ctx.current_spend_usd(False):.2f}")
            return

        await s6.run_arm_pass(ctx, arm, pass_idx, 1, RESPONSES_PATH, qids_override=[qid])

        # Check outcome of this question
        last_rec = None
        for ln in reversed(RESPONSES_PATH.read_text(encoding="utf-8").splitlines()):
            if ln.strip():
                r = json.loads(ln)
                if r["arm"] == arm and int(r["pass_idx"]) == pass_idx and r["qid"] == qid:
                    last_rec = r
                    break

        if last_rec and last_rec.get("status") == "error" and "429" in str(last_rec.get("error") or ""):
            consecutive_429 += 1
            backoff = min(180.0, 30.0 * (2 ** (consecutive_429 - 1)))
            log_status(
                f"{utc_now()} part=confirm instance=gemini config={arm}_p{pass_idx} "
                f"429_BACKOFF_{int(backoff)}s qid={qid} consec={consecutive_429} spend=${ctx.current_spend_usd(False):.2f}"
            )
            if consecutive_429 >= 4:
                log_status(f"{utc_now()} part=confirm STOP_CONSECUTIVE_429 consec={consecutive_429}")
                return
            await asyncio.sleep(backoff)
        else:
            consecutive_429 = 0
            await asyncio.sleep(2.0)

        if idx % 11 == 0 or idx == len(qids):
            d_cnt, e_cnt = count_arm_pass(arm, pass_idx)
            log_status(
                f"{utc_now()} part=confirm instance=gemini config={arm}_p{pass_idx} "
                f"done={d_cnt}/33 errors={e_cnt} spend=${ctx.current_spend_usd(False):.2f}"
            )


async def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    s6.STEP6_SPEND_CAP_USD = SPEND_CAP_USD
    s6.ARMS["F1"] = {**s6.ARMS["D4"], "passes": 2}
    s6.ARMS["F2"] = {**s6.ARMS["D4"], "passes": 2}

    ctx = load_v2_context(os.environ.get("DK_EVAL_CONFIG_V2", str(Path(__file__).resolve().parents[3] / "eval/harness/config_v2.yaml")), run_dir_arg=str(RUN_DIR))
    log_status(f"{utc_now()} part=confirm instance=gemini START cap=${SPEND_CAP_USD:.2f} judge={ctx.cfg['judge'].get('model')}")

    # F1: current hybrid (rerank + ettin quint8) + BM25 fix, passes 1 and 2
    restart_gemini(fusion="rerank", rrf_weight="1")
    for p_idx in (1, 2):
        await run_pass_paced(ctx, "F1", p_idx)
        if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
            return

    # F2: rrf w=2 + BM25 fix, passes 3 and 4 (adding to E1's passes 1 and 2)
    restart_gemini(fusion="rrf", rrf_weight="2")
    for p_idx in (3, 4):
        await run_pass_paced(ctx, "F2", p_idx)
        if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
            return

    # Grade all 132 responses with v2 grader (gemini-3.5-flash)
    log_status(f"{utc_now()} part=confirm instance=gemini config=grade_v2 START spend=${ctx.current_spend_usd(False):.2f}")
    await s6.grade_all_v2(ctx, RESPONSES_PATH, GRADES_PATH, concurrency=6)
    n_graded = sum(1 for ln in GRADES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()) if GRADES_PATH.exists() else 0
    f1_e = count_arm_pass("F1", 1)[1] + count_arm_pass("F1", 2)[1]
    f2_e = count_arm_pass("F2", 3)[1] + count_arm_pass("F2", 4)[1]
    log_status(
        f"{utc_now()} part=confirm instance=gemini config=grade_v2 done={n_graded}/132 "
        f"F1_err={f1_e} F2_err={f2_e} spend=${ctx.current_spend_usd(False):.2f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
