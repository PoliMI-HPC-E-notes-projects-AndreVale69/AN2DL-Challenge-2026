#!/bin/sh
# Bootstrap uv/Python if missing, then select and install one locked backend.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
yes_mode=false
for arg in "$@"; do [ "$arg" != --yes ] || yes_mode=true; done
confirm() {
    if "$yes_mode"; then return 0; fi
    printf '%s [y/N] ' "$1"
    read -r answer || return 1
    case "$answer" in y|Y|yes|YES|Yes) return 0;; *) return 1;; esac
}
# uv's standalone installer normally uses this user-level directory.
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    confirm "Install uv from astral.sh?" || exit 1
    command -v curl >/dev/null 2>&1 || { echo "Install curl or uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT HUP INT TERM
    curl -fsSL https://astral.sh/uv/install.sh -o "$installer"
    sh "$installer"
fi
command -v uv >/dev/null 2>&1 || { echo "uv not found; check its installation directory." >&2; exit 1; }
if ! uv python find --no-python-downloads 3.12 >/dev/null 2>&1; then
    confirm "Install Python 3.12 using uv?" || exit 1
    uv python install 3.12
fi
exec uv run --no-project --no-python-downloads --python 3.12 python "$root/scripts/prepare-env.py" "$@"
