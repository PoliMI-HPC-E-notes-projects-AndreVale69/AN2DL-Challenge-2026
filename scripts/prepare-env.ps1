# Bootstrap uv/Python if missing, then select and install one locked backend.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$forward = $args
function Confirm-Install([string]$Message) {
    if ($forward -contains '--yes') { return $true }
    return (Read-Host "$Message [y/N]") -match '^(y|yes)$'
}
$env:Path = "$HOME\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (-not (Confirm-Install 'Install uv from astral.sh?')) { exit 1 }
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv not found; check its installation directory.' }
Push-Location $root
try {
    uv python find --no-python-downloads 3.12 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        if (-not (Confirm-Install 'Install Python 3.12 using uv?')) { exit 1 }
        uv python install 3.12
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    uv run --no-project --no-python-downloads --python 3.12 python "$root/scripts/prepare-env.py" @forward
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $bin = uv tool dir --bin
    if ($LASTEXITCODE -eq 0) { $env:Path = "$bin;$env:Path" }
} finally {
    Pop-Location
}
