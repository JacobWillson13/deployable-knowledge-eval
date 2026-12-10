"""Shared loader for the DK qset_v2 trace analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# Setup metadata for the final evaluation arms.
SETUPS = {
    "D1": dict(model="Gemma 26B", mode="default", emb="nomic", turns=None),
    "D2": dict(model="Gemma 4B", mode="default", emb="nomic", turns=None),
    "D3": dict(model="Gemma 2B", mode="default", emb="nomic", turns=None),
    "D4": dict(model="Hydrogen", mode="default", emb="gemini", turns=None),
    "D5": dict(model="3.8 Flash", mode="default", emb="gemini", turns=None),
    "G1": dict(model="Hydrogen", mode="agent", emb="gemini", turns=20),
    "G2": dict(model="3.8 Flash", mode="agent", emb="gemini", turns=20),
    "G3": dict(model="Neon", mode="agent", emb="gemini", turns=20),
    "G4": dict(model="3.5 Flash", mode="agent", emb="gemini", turns=20),
    "G5": dict(model="Hydrogen", mode="agent", emb="nomic", turns=20),
    "G6": dict(model="Gemma 26B 32k", mode="agent", emb="nomic", turns=20),
    "G7": dict(model="Gemma 4B", mode="agent", emb="nomic", turns=20),
    "G8": dict(model="Gemma 2B", mode="agent", emb="nomic", turns=20),
    "G9": dict(model="Gemma 26B 131k", mode="agent", emb="nomic", turns=20),
    "L6": dict(model="Hydrogen", mode="agent", emb="gemini", turns=6),
    "L40": dict(model="Hydrogen", mode="agent", emb="gemini", turns=40),
}

# Question group mapping for qset_v2.
def qgroup(qid: str) -> str:
    n = int(qid.split("_")[1])
    if n <= 5: return "list_all"
    if n <= 9: return "expertise"
    if n <= 13: return "synthesis"
    if n <= 16: return "methods"
    if n <= 19: return "numeric"
    if n <= 22: return "inventory"
    if n <= 25: return "evolution"
    if n <= 30: return "claim_check"
    return "metadata_oot"

AGENT_SETUPS = [s for s, m in SETUPS.items() if m["mode"] == "agent"]
MAIN_AGENT = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"]


def load_runs() -> pd.DataFrame:
    r = pd.read_csv(DATA / "runs.csv")
    tools = r["calls_by_tool"].apply(json.loads).apply(pd.Series).add_prefix("n_")
    r = pd.concat([r.drop(columns="calls_by_tool"), tools], axis=1)
    r["group"] = r["question_id"].map(qgroup)
    for k in ("model", "mode", "emb"):
        r[k] = r["setup"].map(lambda s: SETUPS[s][k])
    r["uncached_input"] = r["input_tokens"] - r["cached_tokens"]
    r["cache_frac"] = np.where(r["input_tokens"] > 0, r["cached_tokens"] / r["input_tokens"], np.nan)
    return r


def load_traces() -> pd.DataFrame:
    rows = [json.loads(l) for l in open(DATA / "traces.jsonl")]
    t = pd.DataFrame(rows)
    t["n_chunks"] = t["returned_chunk_ids"].apply(len)
    t["n_docs"] = t["returned_doc_ids"].apply(len)
    t["group"] = t["question_id"].map(qgroup)
    return t


def load_gold() -> pd.DataFrame:
    return pd.read_csv(DATA / "gold_chunks.csv")
