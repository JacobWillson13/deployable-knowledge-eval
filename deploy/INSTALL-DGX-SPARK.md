# Installing Patched Deployable Knowledge on NVIDIA DGX Spark

This guide installs Deployable Knowledge (`v1.1.1` + `patches/core/`, or `--with-experimental` for the evaluated feature set plus later fixes) as a local `systemd` service with native CUDA acceleration on NVIDIA DGX Spark (`linux-arm64` / GB10) and optional Google Cloud Vertex AI authentication.

## Prerequisites

- Node.js 22.x (e.g. via `nvm`) and npm 10.x
- Git configured with `user.name` and `user.email` (required by `git am`)
- NVIDIA CUDA Toolkit (`/usr/local/cuda/bin`) and build toolchain (`cmake`, `gcc`/`g++`)
- Optional (for Vertex AI provider): Google Cloud CLI (`gcloud`) with Application Default Credentials (`gcloud auth application-default login`)

## 1. Clone Upstream and Apply Patches

```bash
# Core patches only (recommended):
./scripts/apply-patches.sh ~/apps/Deployable-Knowledge

# Or include experimental patches (the evaluated feature set plus later fixes;
# still differs from the evaluated snapshot in credential egress guards,
# opt-in CUDA, NFC BM25 normalization, and hardening — see patches/README.md):
# ./scripts/apply-patches.sh --with-experimental ~/apps/Deployable-Knowledge

cd ~/apps/Deployable-Knowledge
npm ci
```

## 2. Enable Native CUDA for `node-llama-cpp`

By default on `linux-arm64`, `node-llama-cpp` installs a CPU-only prebuild. Compile the native CUDA addon before building (see [cuda-enable.md](cuda-enable.md) for full details and maintenance notes):

```bash
PATH="/usr/local/cuda/bin:$PATH" npx --no node-llama-cpp source download --gpu cuda
npx --no node-llama-cpp inspect gpu   # verify: CUDA: available (NVIDIA GB10)
```

In this patch series (`patches/core/0003-...`), CUDA auto-selection is opt-in via `DK_LLAMA_GPU=auto` (keeping upstream's non-CUDA default when unset). Set `DK_LLAMA_GPU=auto` in the `systemd` unit below.

## 3. Build the Production Bundle and Apply Migrations

```bash
npm run build
npm run db:migrate
```

When running the built Node server with a working directory separate from `<INSTALL_DIR>`, set `DK_MIGRATIONS_DIR=<INSTALL_DIR>/drizzle` (included in `deployable-knowledge.service.example`) so Drizzle migrations resolve cleanly at startup.

## 4. Install the `systemd` Unit and Drop-in

Copy the example service file, replace `<USERNAME>`, `<GROUP>`, `<HOME_DIR>`, `<INSTALL_DIR>`, and `<NODE_BIN_DIR>` with your local values (keeping `DK_MIGRATIONS_DIR` and `DK_LLAMA_GPU=auto`), and install the drop-in:

```bash
sudo cp deploy/deployable-knowledge.service.example /etc/systemd/system/deployable-knowledge.service
sudo $EDITOR /etc/systemd/system/deployable-knowledge.service

sudo mkdir -p /etc/systemd/system/deployable-knowledge.service.d
sudo cp deploy/override.conf /etc/systemd/system/deployable-knowledge.service.d/override.conf

sudo systemctl daemon-reload
sudo systemctl enable --now deployable-knowledge.service
sudo systemctl status deployable-knowledge.service
```

The drop-in (`override.conf`) sets:
- `BODY_SIZE_LIMIT=512M` for large PDF/archive uploads.
- `METADATA_SERVER_DETECTION=none` to prevent `google-auth-library` from stalling on GCE metadata probes outside GCP.
- `NODE_OPTIONS=--dns-result-order=ipv4first` to avoid IPv6 DNS timeouts against Google APIs.

## 5. Optional Desktop Launcher

```bash
mkdir -p ~/.local/share/applications
cp deploy/deployable-knowledge.desktop ~/.local/share/applications/
```

Open `http://127.0.0.1:5173` in a browser to complete initial setup and optionally add a Google Cloud Vertex AI provider (using your own GCP project and region via ADC).
