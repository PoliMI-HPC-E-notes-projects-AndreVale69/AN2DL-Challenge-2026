"""Install an optional user-level launcher for this checkout's Kaggle CLI."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess

import argcomplete


def install_bash_completion(bin_dir: Path) -> None:
    """Register Bash completion persistently, without filename fallback."""
    completion = bin_dir / ".kaggle-cli-completion.bash"
    completion.write_text(argcomplete.shellcode(
        ["kaggle-cli"], shell="bash", complete_arguments=["-o", "nospace"]
    ), encoding="utf-8")
    profile = Path.home() / ".bashrc"
    source = f"[ ! -f {shlex.quote(str(completion))} ] || . {shlex.quote(str(completion))}"
    existing = profile.read_text(encoding="utf-8") if profile.exists() else ""
    if source not in existing.splitlines():
        with profile.open("a", encoding="utf-8") as file:
            file.write(f"\n# Kaggle CLI completion\n{source}\n")
    print(f"Bash completion installed: {completion}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion", choices=["bash"], help="Install persistent Bash completion")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    bin_dir = Path(subprocess.check_output(["uv", "tool", "dir", "--bin"], text=True).strip())
    bin_dir.mkdir(parents=True, exist_ok=True)

    windows_legacy = None
    if os.name == "nt":
        launcher = bin_dir / "kaggle-cli.cmd"
        project = str(root).replace("%", "%%")
        windows_legacy = (
            '@echo off\r\nsetlocal DisableDelayedExpansion\r\n'
            f'uv run --project "{project}" --locked kaggle %*\r\n'
            'exit /b %errorlevel%\r\n'
        )
        script = str(root / "scripts" / "kaggle-cli" / "kaggle-cli.cmd").replace("%", "%%")
        content = f'@echo off\r\nsetlocal DisableDelayedExpansion\r\n"{script}" %*\r\n'
    else:
        launcher = bin_dir / "kaggle-cli"
        content = f'#!/bin/sh\nexec {shlex.quote(str(root / "scripts" / "kaggle-cli" / "kaggle-cli"))} "$@"\n'

    # Upgrade the old root launcher only if it belongs to this exact checkout.
    payload = content.encode("utf-8")
    legacy = (
        f'#!/bin/sh\nexec {shlex.quote(str(root / "kaggle-cli"))} "$@"\n'.encode("utf-8")
        if os.name != "nt" else windows_legacy.encode("utf-8")
    )
    if launcher.is_symlink():
        raise SystemExit(f"Refusing to overwrite existing launcher: {launcher}")
    if launcher.exists():
        existing = launcher.read_bytes()
        if existing not in (payload, legacy):
            raise SystemExit(f"Refusing to overwrite existing launcher: {launcher}")
        if existing != payload:
            launcher.write_bytes(payload)
    else:
        with launcher.open("xb") as file:
            file.write(payload)
    if os.name != "nt":
        launcher.chmod(0o755)

    print(f"Installed: {launcher}", flush=True)
    subprocess.run(["uv", "tool", "update-shell"], check=True)
    if args.completion == "bash":
        install_bash_completion(bin_dir)



if __name__ == "__main__":
    main()
