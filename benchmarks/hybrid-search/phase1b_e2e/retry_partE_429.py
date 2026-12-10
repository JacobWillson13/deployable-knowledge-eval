#!/usr/bin/env python3
"""Retry once on the 429-errored runs from Part E (3 E2 + 33 E3) with conc=1 pacing and a configurable safety cap."""

import asyncio
import json
import os
from pathlib import Path
import pathlib
import shutil
import subprocess
import sys
import time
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


def strip_errored_rows() -> list[tuple[str, int, str]]:
    shutil.copy2(RESPONSES_PATH, RUN_DIR / "responses_e2e.jsonl.bak_pre_retry")
    if GRADES_PATH.exists():
        shutil.copy2(GRADES_PATH, RUN_DIR / "grades_e2e.jsonl.bak_pre_retry")

    kept_resp = []
    removed_keys = set()
    for ln in RESPONSES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = (r["arm"], int(r["pass_idx"]), r["qid"])
        if r.get("status") == "error":
            removed_keys.add(key)
        else:
            kept_resp.append(ln)
    RESPONSES_PATH.write_text("\n".join(kept_resp) + ("\n" if kept_resp else ""), encoding="utf-8")

    if GRADES_PATH.exists():
        kept_grades = []
        for ln in GRADES_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            g = json.loads(ln)
            key = (g["arm"], int(g["pass_idx"]), g["qid"])
            if key not in removed_keys:
                kept_grades.append(ln)
        GRADES_PATH.write_text("\n".join(kept_grades) + ("\n" if kept_grades else ""), encoding="utf-8")

    return sorted(removed_keys)


def count_arm_status(arm: str, pass_idx: int) -> tuple[int, int]:
    seen = {}
    for ln in RESPONSES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["arm"] == arm and int(r["pass_idx"]) == pass_idx:
            seen[r["qid"]] = r
    return len(seen), sum(1 for r in seen.values() if r.get("status") != "ok")


async def run_arm_paced(ctx, arm: str, pass_idx: int) -> None:
    """Run pending questions sequentially (conc=1) with 429 cooldown so Vertex quota isn't tripped."""
    done = s6.load_done_keys(RESPONSES_PATH)
    qids = [q["qid"] for q in ctx.questions if (arm, pass_idx, q["qid"]) not in done]
    if not qids:
        return
    consecutive_429 = 0
    for idx, qid in enumerate(qids, start=1):
        if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
            log_status(f"{utc_now()} part=partE_retry ABORT_SPEND_CAP spend=${ctx.current_spend_usd(False):.2f}")
            return
        await s6.run_arm_pass(ctx, arm, pass_idx, 1, RESPONSES_PATH, qids_override=[qid])
        # Check last record status
        last_rec = None
        for ln in reversed(RESPONSES_PATH.read_text(encoding="utf-8").splitlines()):
            if ln.strip():
                r = json.loads(ln)
                if r["arm"] == arm and int(r["pass_idx"]) == pass_idx and r["qid"] == qid:
                    last_rec = r
                    break
        if last_rec and last_rec.get("status") == "error" and "429" in str(last_rec.get("error") or ""):
            consecutive_429 += 1
            if consecutive_429 >= 3:
                log_status(
                    f"{utc_now()} part=partE_retry instance=gemini config={arm}_p{pass_idx} "
                    f"STOP_CONSECUTIVE_429 count={consecutive_429} spend=${ctx.current_spend_usd(False):.2f}"
                )
                return
            log_status(
                f"{utc_now()} part=partE_retry instance=gemini config={arm}_p{pass_idx} "
                f"429_COOLDOWN_90s qid={qid} spend=${ctx.current_spend_usd(False):.2f}"
            )
            await asyncio.sleep(90.0)
        else:
            consecutive_429 = 0
            await asyncio.sleep(2.0)
        if idx % 10 == 0 or idx == len(qids):
            d_cnt, e_cnt = count_arm_status(arm, pass_idx)
            log_status(
                f"{utc_now()} part=partE_retry instance=gemini config={arm}_p{pass_idx} "
                f"done={d_cnt}/33 errors={e_cnt} spend=${ctx.current_spend_usd(False):.2f}"
            )


async def main() -> None:
    s6.STEP6_SPEND_CAP_USD = SPEND_CAP_USD
    s6.ARMS["E1"] = {**s6.ARMS["D4"], "passes": 2}
    s6.ARMS["E2"] = {**s6.ARMS["G1"], "passes": 1}
    s6.ARMS["E3"] = {**s6.ARMS["G1"], "passes": 1}

    ctx = load_v2_context(os.environ.get("DK_EVAL_CONFIG_V2", str(Path(__file__).resolve().parents[3] / "eval/harness/config_v2.yaml")), run_dir_arg=str(RUN_DIR))
    removed = strip_errored_rows()
    log_status(
        f"{utc_now()} part=partE_retry instance=gemini START stripped={len(removed)} spend=${ctx.current_spend_usd(False):.2f}"
    )

    # 1. Finish remaining E2 (no extra hint)
    e2_pending = [k for k in removed if k[0] == "E2"]
    if e2_pending:
        restart_gemini(extra_hint=None)
        await run_arm_paced(ctx, "E2", 1)

    if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
        return

    # 2. Run E3 (with extra hint)
    e3_pending = [k for k in removed if k[0] == "E3"]
    if e3_pending:
        restart_gemini(extra_hint=E3_EXTRA_HINT)
        await run_arm_paced(ctx, "E3", 1)

    if ctx.current_spend_usd(False) >= SPEND_CAP_USD:
        return

    # 3. Grade any newly completed responses
    log_status(f"{utc_now()} part=partE_retry instance=gemini config=grade_v2 START spend=${ctx.current_spend_usd(False):.2f}")
    await s6.grade_all_v2(ctx, RESPONSES_PATH, GRADES_PATH, concurrency=6)
    n_graded = sum(1 for ln in GRADES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()) if GRADES_PATH.exists() else 0
    e2_d, e2_e = count_arm_status("E2", 1)
    e3_d, e3_e = count_arm_status("E3", 1)
    log_status(
        f"{utc_now()} part=partE_retry instance=gemini config=grade_v2 done={n_graded}/132 "
        f"E2_err={e2_e} E3_err={e3_e} spend=${ctx.current_spend_usd(False):.2f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
