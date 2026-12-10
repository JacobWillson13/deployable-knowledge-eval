# Deployable Knowledge — Vertex AI, Local CUDA & RAG Evaluation *(DRAFT)*

> **DRAFT — Pre-Release Candidate.** Review open items in `LICENSE`, `UPSTREAM.md`, and `docs/` before publishing.

Patches, deployment configs, retrieval benchmarks, trace-analysis tools, and an evaluation harness for **[Deployable Knowledge](https://github.com/Deployable-Knowledge/Deployable-Knowledge)** (`v1.1.1`, commit `289792542b1daf0ce47d2eac2d44634d0293697a`), a local-first document question-answering workbench.

All empirical results in `docs/` and `results/` were measured on **about 520 publicly available academic research papers (not redistributed)** (37,382 passages). **Read [`docs/EVALUATION.md`](docs/EVALUATION.md) for the full evaluation story, methodology, post-run corrections, defects found, and recommendations.**

---

## At a glance

| Finding | Evidence |
| --- | --- |
| Agent mode is the largest single improvement | Same model, agent vs default: +32.6 pts (Gemini 4 Hydrogen), +30.9 (Gemini 3.8 Flash), +13.8 (Gemma 4 26B) |
| Best configuration found | Hydrogen in agent mode: 97 to 99% key-fact score on 33 hard questions, 99%+ list recall, about $0.60 per question, about 2 minutes median |
| Retrieval, not reading, is the bottleneck | 75 to 96% of missed facts were never retrieved; given the right passages, even Gemma 4 4B covered 91.8% of facts |
| DK's shipped reranker hurts strong embeddings | Reciprocal rank fusion (RRF) instead of the cross-encoder: +5.1 pts default-mode answer quality [+0.3, +9.8], +11.4 pts list recall, about 6.7x faster search |
| Agent cost is a software problem | Stock DK broke Vertex prompt caching; the fix cut agent-mode cost by about 63% at list prices |
| Cloud embeddings stop mattering in agent mode | Gemini minus Nomic embeddings in agent mode: -2.2 pts [-5.6, 0.0] |
| Small local models read well but cannot search | Gemma 4 4B: 91.8% with perfect passages, 44.0% in agent mode; it stops after one search |

*Brackets are 95% paired bootstrap confidence intervals over questions. Full narrative and appendices: [`docs/EVALUATION.md`](docs/EVALUATION.md).*

---

## Applying the Patches

Pinned to upstream `v1.1.1` (does not apply cleanly to `origin/main` as of `95d30f4`; see [`patches/README.md`](patches/README.md) for per-patch environment variables and differences from the evaluated build). Requires Git (with `user.name` and `user.email` configured) and Node.js 22.x:

```bash
# Core patches only (0001–0009, recommended):
./scripts/apply-patches.sh ./Deployable-Knowledge

# Or include experimental patches (the evaluated feature set plus later fixes):
./scripts/apply-patches.sh --with-experimental ./Deployable-Knowledge

cd ./Deployable-Knowledge
npm ci && npm run build
```

Relative to the evaluated snapshot, `--with-experimental` still differs in pre-release hardening fixes: Vertex credential egress restrictions (`*.googleapis.com` HTTPS only unless `DK_VERTEX_ALLOW_CUSTOM_ENDPOINT=1`), opt-in CUDA (`DK_LLAMA_GPU=auto`), `NFC` BM25 normalization (bit-for-bit identical on Phase 1 queries), dropped search-tool prompt-hint steering, bounded hybrid candidate pools (`MAX_CANDIDATE_TOP_K=500`), stricter tool/env validation, and fixed local context-window compaction. See [`patches/README.md`](patches/README.md) for the complete diff.

For native CUDA compilation of `node-llama-cpp` (`DK_LLAMA_GPU=auto`) and `systemd` service setup on NVIDIA DGX Spark (`linux-arm64` / GB10), see [`deploy/INSTALL-DGX-SPARK.md`](deploy/INSTALL-DGX-SPARK.md) and [`deploy/cuda-enable.md`](deploy/cuda-enable.md).

---

## Repository Layout

```text
├── README.md                    # This overview (DRAFT)
├── UPSTREAM.md                  # Upstream DK v1.1.1 pin and MIT license text
├── LICENSE                      # MIT license (placeholder holder — confirm)
├── patches/
│   ├── core/                    # 0001..0009 production patch series
│   ├── experimental/            # 0001..0004 opt-in evaluation switches
│   └── README.md                # Patch table, env vars, diffs vs evaluated build
├── scripts/apply-patches.sh     # Clone upstream v1.1.1 and apply patches/
├── deploy/                      # systemd unit, drop-in, CUDA & DGX Spark guides
├── docs/
│   ├── EVALUATION.md            # Full evaluation narrative, findings & repro recipe
│   ├── FINAL_REPORT.md          # Final qset_v2 run (16 setups, paired CIs, turn ladder)
│   ├── PHASE1_REPORT.md         # Hybrid search bench & reranker diagnosis
│   ├── PHASE1B_E2E_REPORT.md    # End-to-end RRF & BM25 tests
│   ├── PHASE2_DEFAULT_CONFIRM_REPORT.md  # Default-mode fusion isolation
│   ├── upstream-issues.md       # Upstream bug write-ups with reproductions
│   └── history/                 # Sanitized Round 1–3 and Pilot 1–2 reports
├── eval/                        # Multi-arm harness, grader, question schema & examples
├── benchmarks/                  # Research-quality hybrid search benchmark scripts
├── analysis/trace/              # Multi-turn agent trace analysis scripts
└── results/                     # Sanitized aggregate CSVs (list-price estimates)
```

---

## License

Upstream Deployable Knowledge is licensed under the MIT License (see [`UPSTREAM.md`](UPSTREAM.md)). Additions in this repository are licensed under the MIT License (see [`LICENSE`](LICENSE)).
