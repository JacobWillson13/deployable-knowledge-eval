#!/usr/bin/env python3
"""Concise status dashboard for Step 6 (v2_final). Never dumps raw logs/JSONL."""

from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

RUN_DIR = Path(os.environ.get("DK_EVAL_ROOT", ".")) / "runs/v2_final"
# User-set safety cap (USD); override via DK_SPEND_CAP_USD.
CAP_USD = float(os.environ.get("DK_SPEND_CAP_USD", "10.0"))

EXPECTED_COUNTS: dict[str, int] = {
    "D1": 66, "D2": 33, "D3": 33, "D4": 66, "D5": 66,
    "G1": 66, "G2": 66, "G3": 33, "G4": 33, "G5": 33,
    "G6": 66, "G7": 33, "G8": 33, "G9": 33,
    "L6": 7, "L40": 7,
}


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    # 1. Active detached lane status files
    print("=== STEP 6 (v2_final) STATUS ===")
    status_files = sorted(RUN_DIR.glob("status_*.json"))
    if not status_files:
        print("Lanes: none started yet")
    for sf in status_files:
        try:
            d = json.loads(sf.read_text(encoding="utf-8"))
        except Exception:
            continue
        alive = pid_alive(d.get("pid"))
        st = d.get("state", "?")
        if st == "running" and not alive:
            st = "DEAD(pid gone)"
        print(
            f"Lane {d.get('lane','?'):16s}: {st:14s} pid={d.get('pid')} "
            f"block={d.get('block','')} updated={str(d.get('updated_at',''))[:19]}Z"
        )

    # 2. Per-arm completion, guard hits, failures, consecutive failures
    resp_path = RUN_DIR / "responses_v2.jsonl"
    by_arm_ok: dict[str, set[tuple[int, str]]] = defaultdict(set)
    by_arm_guards: dict[str, int] = defaultdict(int)
    by_arm_errs: dict[str, int] = defaultdict(int)
    by_arm_loops: dict[str, int] = defaultdict(int)
    by_arm_tail_fails: dict[str, int] = defaultdict(int)
    by_arm_cost_c: dict[str, float] = defaultdict(float)

    if resp_path.exists():
        with open(resp_path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                r = json.loads(s)
                arm = r["arm"]
                st = r.get("status", "ok")
                key = (int(r["pass_idx"]), r["qid"])
                by_arm_ok[arm].add(key)
                if r.get("hit_cost_cap") or r.get("hit_timeout") or st in ("timeout", "cost_cap_aborted"):
                    by_arm_guards[arm] += 1
                    by_arm_tail_fails[arm] += 1
                elif st == "error":
                    by_arm_errs[arm] += 1
                    by_arm_tail_fails[arm] += 1
                else:
                    by_arm_tail_fails[arm] = 0
                if r.get("degenerate_loop"):
                    by_arm_loops[arm] += 1
                by_arm_cost_c[arm] += float(r.get("cost_with_cache_usd", 0.0) or 0.0)

    # Check checkpoint drops if present
    cp_path = RUN_DIR / "checkpoint_block1.json"
    cp = json.loads(cp_path.read_text()) if cp_path.exists() else None
    exp = dict(EXPECTED_COUNTS)
    if cp:
        for d in cp.get("dropped") or []:
            if d in exp:
                exp[d] = 0
            elif d == "G3_reduced_to_20":
                exp["G3"] = 20

    tot_done = sum(len(by_arm_ok[a]) for a in exp)
    tot_exp = sum(exp.values())
    tot_guards = sum(by_arm_guards.values())
    tot_errs = sum(by_arm_errs.values())
    tot_loops = sum(by_arm_loops.values())

    print(f"\nRuns: {tot_done}/{tot_exp} | Guard hits: {tot_guards} | Errors: {tot_errs} | Loops: {tot_loops}")
    parts = []
    for arm in exp:
        d = len(by_arm_ok[arm])
        e = exp[arm]
        if d > 0 or e > 0:
            flags = []
            if by_arm_guards[arm]:
                flags.append(f"g={by_arm_guards[arm]}")
            if by_arm_errs[arm]:
                flags.append(f"e={by_arm_errs[arm]}")
            if by_arm_tail_fails[arm] >= 3:
                flags.append("ALERT:3+FAIL")
            fstr = f"({','.join(flags)})" if flags else ""
            parts.append(f"{arm}:{d}/{e}{fstr}")
    print("  " + "  ".join(parts[:8]))
    print("  " + "  ".join(parts[8:]))

    # Oracle & Grades counts
    o_resp = RUN_DIR / "oracle_responses.jsonl"
    o_cnt = sum(1 for ln in open(o_resp) if ln.strip()) if o_resp.exists() else 0
    g_path = RUN_DIR / "grades_v2.jsonl"
    g_cnt = sum(1 for ln in open(g_path) if ln.strip()) if g_path.exists() else 0
    og_path = RUN_DIR / "oracle_grades.jsonl"
    og_cnt = sum(1 for ln in open(og_path) if ln.strip()) if og_path.exists() else 0
    print(f"Oracle runs: {o_cnt}/148 | V2 grades: {g_cnt}/{tot_exp} | Oracle grades: {og_cnt}/148")

    # 3. Spend vs cap + projection
    ledger_path = RUN_DIR / "spend_ledger.jsonl"
    spend_c = 0.0
    spend_nd = 0.0
    if ledger_path.exists():
        with open(ledger_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    spend_c += float(r.get("cost_with_cache_usd", 0.0) or 0.0)
                    spend_nd += float(r.get("cost_no_discount_usd", 0.0) or 0.0)
    proj_str = (
        f"${cp['projected_after_drops_usd']:.2f} (drops={cp['dropped'] or 'none'})"
        if cp
        else "pending Block 1 checkpoint"
    )
    print(f"Spend: ${spend_c:.2f} cached (${spend_nd:.2f} no-disc) / ${CAP_USD:.2f} cap | Projected: {proj_str}")

    # 4. free -g one-liner
    raw = subprocess.run(["free", "-g"], capture_output=True, text=True, check=True).stdout.strip()
    mem_ln = [ln for ln in raw.splitlines() if ln.startswith("Mem:")]
    swp_ln = [ln for ln in raw.splitlines() if ln.startswith("Swap:")]
    if mem_ln:
        p = mem_ln[0].split()
        sp = swp_ln[0].split() if swp_ln else ["Swap:", "0", "0", "0"]
        print(f"Memory (free -g): used={p[2]}GiB avail={p[6]}GiB / {p[1]}GiB | swap_used={sp[2]}GiB")


if __name__ == "__main__":
    main()
