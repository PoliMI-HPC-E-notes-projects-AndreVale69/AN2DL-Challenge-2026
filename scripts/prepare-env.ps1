# Bootstrap uv/Python if missing, then select and install one locked backend.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$forward = $args
function Write-Status([string]$Message, [string]$Color = 'Cyan') {
    if (Test-Path Env:NO_COLOR) { Write-Host $Message }
    else { Write-Host $Message -ForegroundColor $Color }
}
function Confirm-Install([string]$Message) {
    Write-Host ""
    Write-Host $Message
    if ($forward -contains '--yes') {
        Write-Status '  [1] Install (automatically selected)' 'Green'
        return $true
    }
    Write-Status '  [1] Install' 'Green'
    Write-Host '  [2] Exit setup (default)'
    while ($true) {
        $answer = (Read-Host '  Choose 1 or 2 [2]').Trim()
        if ($answer -match '^(1|y|yes)$') { return $true }
        if ($answer -match '^(|2|n|no)$') { return $false }
        Write-Status '  Please enter 1 or 2.' 'Yellow'
    }
}
Write-Status '======================================================'
Write-Status '  AL DENTE LAYERS | AN2DL environment setup'
Write-Status '======================================================'
Write-Status '[Before setup] Check uv and Python 3.12'
$env:Path = "$HOME\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (-not (Confirm-Install 'uv is missing. Install the Python package manager from astral.sh?')) { exit 1 }
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv not found; check its installation directory.' }
Push-Location $root
try {
    uv python find --no-python-downloads 3.12 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        if (-not (Confirm-Install 'Python 3.12 is missing. Install it using uv?')) { exit 1 }
        uv python install 3.12
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Status '  [OK] uv and Python 3.12 are ready.' 'Green'
    uv run --no-project --no-python-downloads --python 3.12 python "$root/scripts/prepare-env.py" @forward
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $bin = uv tool dir --bin
    if ($LASTEXITCODE -eq 0) { $env:Path = "$bin;$env:Path" }
} finally {
    Pop-Location
}
