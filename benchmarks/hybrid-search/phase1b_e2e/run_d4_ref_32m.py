#!/usr/bin/env python3
"""Score all 287 D.3 queries with reference CrossEncoder('cross-encoder/ettin-reranker-32m-v1') in fp32."""

from __future__ import annotations

import json
import os
import pathlib
import time


def eval_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("DK_EVAL_ROOT", ".")).expanduser()


def main() -> None:
    root = eval_root()
    os.environ.setdefault("HF_HOME", str(root / "cache/hf_parity"))

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    out_dir = root / "runs/phase1b_e2e"
    inp = json.loads((out_dir / "partD_3_input.json").read_text(encoding="utf-8"))

    torch.set_num_threads(min(12, os.cpu_count() or 8))

    t0 = time.time()
    model = CrossEncoder(
        "cross-encoder/ettin-reranker-32m-v1",
        device="cpu",
        activation_fn=torch.nn.Identity(),
    )
    print(f"Loaded reference CrossEncoder in {time.time() - t0:.1f}s")
    print("Model architecture:", model.model)
    print(
        "Tokenizer max_length:",
        getattr(model, "max_length", None),
        "model_max_length:",
        getattr(model.tokenizer, "model_max_length", None),
    )
    try:
        from huggingface_hub import snapshot_download

        snap = pathlib.Path(
            snapshot_download("cross-encoder/ettin-reranker-32m-v1", local_files_only=True)
        )
        for fname in ["modules.json", "1_Pooling/config.json", "config.json", "tokenizer_config.json"]:
            fp = snap / fname
            if fp.exists():
                print(f"=== {fname} ===")
                print(fp.read_text(encoding="utf-8")[:800])
    except Exception as exc:
        print("Could not inspect snapshot files:", exc)

    queries = inp["diag_queries"]
    chunk_texts = inp["chunk_texts"]

    pairs = []
    slices = []
    for q in queries:
        all_cids = q["union_cids"] + q["extra_gold_cids"]
        start = len(pairs)
        for cid in all_cids:
            pairs.append((q["query"], chunk_texts.get(cid, "")))
        slices.append((q["query_id"], start, len(pairs), len(q["union_cids"])))

    print(f"Scoring {len(pairs)} total (query, passage) pairs across {len(queries)} queries...")
    t1 = time.time()
    raw_logits = model.predict(pairs, batch_size=32, show_progress_bar=False)
    raw_logits = np.asarray(raw_logits, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -60.0, 60.0)))
    print(f"Scored {len(pairs)} pairs in {time.time() - t1:.1f}s")

    out = {}
    for qid, s, e, u_len in slices:
        q_logits = raw_logits[s:e].tolist()
        q_probs = probs[s:e].tolist()
        out[qid] = {
            "union_logits": q_logits[:u_len],
            "extra_gold_logits": q_logits[u_len:],
            "union_probs": q_probs[:u_len],
            "extra_gold_probs": q_probs[u_len:],
        }

    out_path = out_dir / "partD_4_ref_ettin32m_full.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
