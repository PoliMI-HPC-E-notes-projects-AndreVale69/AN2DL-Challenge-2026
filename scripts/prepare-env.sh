#!/bin/sh
# Bootstrap uv/Python if missing, then select and install one locked backend.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
yes_mode=false
for arg in "$@"; do [ "$arg" != --yes ] || yes_mode=true; done
# Keep logs plain when redirected, or when NO_COLOR is requested.
color() {
    if [ -t 1 ] && [ -z "${NO_COLOR+x}" ] && [ "${TERM:-}" != dumb ]; then
        printf '\033[%sm%s\033[0m\n' "$1" "$2"
    else
        printf '%s\n' "$2"
    fi
}
confirm() {
    printf '\n%s\n' "$1"
    if "$yes_mode"; then
        color '32' '  [1] Install (automatically selected)'
        return 0
    fi
    color '32' '  [1] Install'
    printf '  [2] Exit setup (default)\n'
    while true; do
        printf '  Choose 1 or 2 [2]: '
        read -r answer || return 1
        case "$answer" in
            1|y|Y|yes|YES|Yes) return 0;;
            ''|2|n|N|no|NO|No) return 1;;
            *) color '33' '  Please enter 1 or 2.';;
        esac
    done
}
color '1;36' '======================================================'
color '1;36' '  AL DENTE LAYERS | AN2DL environment setup'
color '1;36' '======================================================'
color '1;36' '[Before setup] Check uv and Python 3.12'
# uv's standalone installer normally uses this user-level directory.
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    confirm "uv is missing. Install the Python package manager from astral.sh?" || exit 1
    command -v curl >/dev/null 2>&1 || { echo "Install curl or uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT HUP INT TERM
    curl -fsSL https://astral.sh/uv/install.sh -o "$installer"
    sh "$installer"
fi
command -v uv >/dev/null 2>&1 || { echo "uv not found; check its installation directory." >&2; exit 1; }
if ! uv python find --no-python-downloads 3.12 >/dev/null 2>&1; then
    confirm "Python 3.12 is missing. Install it using uv?" || exit 1
    uv python install 3.12
fi
color '32' '  [OK] uv and Python 3.12 are ready.'
exec uv run --no-project --no-python-downloads --python 3.12 python "$root/scripts/prepare-env.py" "$@"
