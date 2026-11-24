@echo off
setlocal DisableDelayedExpansion
if defined _ARGCOMPLETE (
    uv run --project "%~dp0..\.." --locked python "%~dp0complete.py"
    exit /b
)
uv run --project "%~dp0..\.." --locked kaggle %*
exit /b %errorlevel%
