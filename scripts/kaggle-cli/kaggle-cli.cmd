@echo off
setlocal DisableDelayedExpansion
if defined _ARGCOMPLETE (
    uv run --project "%~dp0..\.." --locked --no-sync python "%~dp0complete.py"
    exit /b
)
uv run --project "%~dp0..\.." --locked --no-sync kaggle %*
exit /b %errorlevel%
