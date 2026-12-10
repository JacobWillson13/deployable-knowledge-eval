# Enabling CUDA on DGX Spark (`linux-arm64` / GB10) for Deployable Knowledge

Deployable Knowledge bundles `node-llama-cpp` (`3.22.2`, prebuilt binaries `v0.7.0`), which only publishes a CPU prebuild (`@node-llama-cpp/linux-arm64`) on npm for `linux-arm64` and excludes `'cuda'` in `AUTO_GPU` by default because packaged desktop installers omit CUDA libraries.

On the DGX Spark (**NVIDIA GB10**, compute capability `12.1` / `sm_121`, CUDA `13.0`), enabling native CUDA gives ~`2,808 tok/s` prompt processing (~67× over CPU) and ~`54 tok/s` generation (~4.3× over CPU) on `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, and accelerates local `nomic-embed-text-v1.5` embeddings as well.

---

## Steps Applied

1. **Stop the running service** (if active):
   ```bash
   sudo systemctl stop deployable-knowledge.service
   ```

2. **Compile `node-llama-cpp`'s native CUDA addon in the project root**:
   `/usr/local/cuda/bin` is not on the default non-interactive `PATH`, so pass it explicitly:
   ```bash
   cd <INSTALL_DIR>
   PATH="/usr/local/cuda/bin:$PATH" npx --no node-llama-cpp source download --gpu cuda
   ```
   This unpacks `node-llama-cpp`'s bundled local `llama.cpp` source (`v0.7.0`) and compiles `Release/llama-addon.node` (`GGML_CUDA=1`, `GGML_NATIVE=ON` -> `sm_121`) into:
   - `node_modules/node-llama-cpp/llama/localBuilds/`
   - `node_modules/node-llama-cpp/llama/lastBuild.json`

   Verify CUDA detection:
   ```bash
   npx --no node-llama-cpp inspect gpu
   ```
   Confirm the output shows `CUDA: available` and `CUDA device: NVIDIA GB10`.

3. **Enable CUDA opt-in via `DK_LLAMA_GPU=auto`**:
   *(Added in `patches/core/0003-Add-opt-in-CUDA-support-for-local-llama.cpp-via-DK_L.patch`.)*
   By default, `AUTO_GPU` in `src/lib/server/providers/llamacpp/runtime.ts` keeps upstream `{ type: 'auto', exclude: ['cuda'] }` to match the packaged installers. Setting `DK_LLAMA_GPU=auto` (or `DK_LLAMA_GPU=cuda`) in the environment switches `AUTO_GPU` to `'auto'` (or `'cuda'`) for both local chat (`LlamaCpp`) and local embeddings (`LlamaCppEmbeddingProvider` in `src/lib/server/embeddings/llamacpp.ts`), so both use `backend=cuda` when `gpuMode` / `embedding.device` is `'auto'`.

4. **Rebuild the SvelteKit production bundle and restart the service**:
   ```bash
   npm run build
   sudo systemctl start deployable-knowledge.service
   ```

---

## Important Maintenance Note: `npm install` / `npm ci`

Running `npm install`, `npm ci`, or upgrading `node-llama-cpp` replaces `node_modules/node-llama-cpp/` and **wipes** `node_modules/node-llama-cpp/llama/localBuilds/` (and `lastBuild.json`), reverting `node-llama-cpp` back to its `@node-llama-cpp/linux-arm64` CPU prebuild without failing at startup.

Whenever `npm install` or `npm ci` is run:
1. Re-run the CUDA addon build in `<INSTALL_DIR>`:
   ```bash
   PATH="/usr/local/cuda/bin:$PATH" npx --no node-llama-cpp source download --gpu cuda
   ```
2. Verify with `npx --no node-llama-cpp inspect gpu` (`CUDA: available`), then restart `deployable-knowledge.service`.
