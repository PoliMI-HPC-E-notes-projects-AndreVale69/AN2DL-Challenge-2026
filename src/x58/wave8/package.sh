#!/usr/bin/env bash
# Build SHA256SUMS over every deliverable file (render/input caches, locks and temp files excluded).
set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -path './cache/*' ! -name '*.lock' ! -name '.status.tmp' ! -name '*.partial.npy' ! -name 'SHA256SUMS' ! -name '*.tmp*' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS
echo "files: $(wc -l < SHA256SUMS)"; sha256sum SHA256SUMS
