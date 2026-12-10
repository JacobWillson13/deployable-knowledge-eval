#!/usr/bin/env bash
set -euo pipefail

UPSTREAM_REPO="${DK_UPSTREAM_REPO:-https://github.com/Deployable-Knowledge/Deployable-Knowledge.git}"
UPSTREAM_TAG="v1.1.1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$(cd "${SCRIPT_DIR}/../patches" && pwd)"

WITH_EXPERIMENTAL=0
POSITIONAL=()

usage() {
  cat <<'EOF'
Usage: apply-patches.sh [--with-experimental] [TARGET_DIR] [BRANCH_NAME]

Clones Deployable Knowledge v1.1.1 and applies the patch series with `git am`.
By default, only patches/core/ is applied. Pass --with-experimental to also
apply patches/experimental/ (the evaluated feature set plus later fixes;
differs from the evaluated snapshot in credential egress guards, opt-in CUDA,
NFC BM25 normalization, and hardening — see patches/README.md).

Requirements:
  - Git with user.name and user.email configured (required by `git am`)
  - Node.js 22.x and npm 10.x for `npm ci && npm run build`

Environment overrides:
  DK_UPSTREAM_REPO   Override the upstream clone URL or local mirror path.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-experimental)
      WITH_EXPERIMENTAL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      POSITIONAL+=("$@")
      break
      ;;
    -*)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

TARGET_DIR="${POSITIONAL[0]:-./Deployable-Knowledge}"
BRANCH_NAME="${POSITIONAL[1]:-dk-patches}"

if [[ -e "${TARGET_DIR}" ]]; then
  echo "Error: target directory already exists: ${TARGET_DIR}" >&2
  exit 1
fi

if [[ -z "$(git config user.name || true)" || -z "$(git config user.email || true)" ]]; then
  echo "Error: Git user.name and user.email must be configured before running 'git am'." >&2
  echo "Set them with:" >&2
  echo "  git config --global user.name \"Your Name\"" >&2
  echo "  git config --global user.email \"you@example.com\"" >&2
  exit 1
fi

echo "Cloning ${UPSTREAM_REPO} at ${UPSTREAM_TAG} into ${TARGET_DIR}..."
git clone --branch "${UPSTREAM_TAG}" "${UPSTREAM_REPO}" "${TARGET_DIR}"

cd "${TARGET_DIR}"
git checkout -b "${BRANCH_NAME}"

shopt -s nullglob
CORE_PATCHES=("${PATCH_DIR}"/core/*.patch)
if [[ ${#CORE_PATCHES[@]} -eq 0 ]]; then
  echo "Error: no core patches found under ${PATCH_DIR}/core/" >&2
  exit 1
fi

echo "Applying ${#CORE_PATCHES[@]} core patches from ${PATCH_DIR}/core/..."
git am --3way "${CORE_PATCHES[@]}"
TOTAL_APPLIED=${#CORE_PATCHES[@]}

if [[ "${WITH_EXPERIMENTAL}" -eq 1 ]]; then
  EXP_PATCHES=("${PATCH_DIR}"/experimental/*.patch)
  if [[ ${#EXP_PATCHES[@]} -eq 0 ]]; then
    echo "Error: no experimental patches found under ${PATCH_DIR}/experimental/" >&2
    exit 1
  fi
  echo "Applying ${#EXP_PATCHES[@]} experimental patches from ${PATCH_DIR}/experimental/..."
  git am --3way "${EXP_PATCHES[@]}"
  TOTAL_APPLIED=$((TOTAL_APPLIED + ${#EXP_PATCHES[@]}))
fi

echo ""
if [[ "${WITH_EXPERIMENTAL}" -eq 1 ]]; then
  echo "Applied ${TOTAL_APPLIED} patches (core + experimental) cleanly on top of ${UPSTREAM_TAG}."
else
  echo "Applied ${TOTAL_APPLIED} core patches cleanly on top of ${UPSTREAM_TAG}."
fi
echo "Next steps (requires Node.js 22):"
echo "  cd ${TARGET_DIR}"
echo "  npm ci && npm run build"
