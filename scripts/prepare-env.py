"""Prepare the locked challenge environment, with hardware-aware backend selection."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("cpu", "cu126", "cu130", "cu132", "xpu")
# Explicitly supported by the pinned PyTorch release, not just by CUDA generally.
# References: https://dev-discuss.pytorch.org/t/3337
# https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html
# https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html
LEGACY_MAJOR = {5, 6}
MODERN_MAJOR = {8, 9, 10, 12}
INTEL_GPU = re.compile(r"\b(arc|meteor lake|lunar lake|arrow lake|battlemage|alchemist|panther lake|data center gpu max)\b", re.I)
ENV = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(ROOT / ".venv"))


def capture(args: list[str]) -> str:
    """A missing command, inaccessible GPU or timed-out driver is not fatal."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15, check=False)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nvidia_executable() -> str | None:
    paths = [shutil.which("nvidia-smi"), "/usr/lib/wsl/lib/nvidia-smi"]
    if os.name == "nt":
        paths += [
            str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"),
            str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"),
        ]
    return next((p for p in paths if p and Path(p).is_file()), None)


def choose_cuda(banner: str, devices: str) -> tuple[str | None, str]:
    """Choose the newest locked build supporting every reported GPU and the driver.

    Use the CUDA version supported by the driver (nvidia-smi), not the locally
    installed toolkit. This is deliberately conservative about minor-version
    compatibility and future architectures. The runtime smoke test is decisive.
    """
    version = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", banner)
    if not version:
        return None, "NVIDIA driver did not report its supported CUDA version."
    cuda = tuple(map(int, version.groups()))
    capabilities = []
    descriptions = []
    for row in csv.reader(devices.splitlines(), skipinitialspace=True):
        if len(row) < 3:
            continue
        name, capability, driver = (value.strip() for value in row[:3])
        match = re.fullmatch(r"(\d+)\.(\d+)", capability)
        if not match:
            return None, f"Unknown compute capability for {name}."
        capabilities.append(tuple(map(int, match.groups())))
        descriptions.append(f"{name} (SM {capability}, driver {driver})")
    if not capabilities:
        return None, "No NVIDIA GPU compute capability could be detected."
    detail = f"{'; '.join(descriptions)}; driver CUDA {cuda[0]}.{cuda[1]}"
    # CUDA 12.6 is the legacy wheel (no Blackwell); CUDA 13.x drops pre-Turing.
    def supports(cc: tuple[int, int], profile: str) -> bool:
        major, minor = cc
        if profile == "cu126":
            return major in LEGACY_MAJOR or major == 7 or major in {8, 9}
        return (major == 7 and minor == 5) or major in MODERN_MAJOR

    for profile, required in (("cu132", (13, 2)), ("cu130", (13, 0)), ("cu126", (12, 6))):
        if cuda >= required and all(supports(cc, profile) for cc in capabilities):
            return profile, detail
    return None, detail + "; no common supported locked CUDA build. Update the driver or choose CPU."


def intel_gpu() -> str:
    if platform.system() == "Linux":
        # A container may see host PCI/sysfs entries without permission to open
        # the GPU. Require an accessible Intel DRM render node before selecting XPU.
        accessible = []
        for render in Path("/sys/class/drm").glob("renderD*"):
            try:
                node = Path("/dev/dri") / render.name
                if (render / "device/vendor").read_text().strip() == "0x8086" and os.access(node, os.R_OK | os.W_OK):
                    accessible.append(render)
            except OSError:
                continue
        if not accessible:
            return ""
        # PCI descriptions distinguish supported Arc/Core Ultra from older UHD iGPUs.
        lines = capture(["lspci", "-nn"]).splitlines()
        devices = [line for line in lines if re.search(r"VGA compatible|3D controller|Display controller", line, re.I)]
        for line in devices:
            if "Intel" in line and INTEL_GPU.search(line):
                return line
        # lspci may be missing. Identify the tested Meteor Lake graphics PCI ID.
        for render in accessible:
            device = render / "device"
            try:
                if (device / "vendor").read_text().strip() == "0x8086" and (device / "device").read_text().strip() == "0x7d55":
                    return "Intel Meteor Lake graphics (8086:7d55)"
            except OSError:
                continue
    elif platform.system() == "Windows":
        names = capture(["powershell.exe", "-NoProfile", "-Command",
                         "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
        return next((line for line in names.splitlines() if "Intel" in line and INTEL_GPU.search(line)), "")
    return ""


def platform_supported() -> bool:
    system, machine = platform.system(), platform.machine().lower()
    return ((system == "Linux" and machine in {"x86_64", "amd64", "aarch64", "arm64"})
            or (system == "Windows" and machine in {"amd64", "x86_64"})
            or (system == "Darwin" and machine == "arm64"))


def gpu_platform() -> bool:
    return platform.system() in {"Linux", "Windows"} and platform.machine().lower() in {"x86_64", "amd64"}


def detect() -> tuple[str, str]:
    if platform.system() == "Darwin":
        return "cpu", "Apple Silicon uses the native PyTorch wheel (CPU and MPS if available)."
    if not gpu_platform():
        return "cpu", "No supported GPU wheel is configured for this platform."
    nvidia = nvidia_executable()
    reason = "No supported NVIDIA GPU or Intel Arc GPU detected."
    if nvidia:
        selected, reason = choose_cuda(capture([nvidia]), capture([
            nvidia, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader,nounits"]))
        if selected:
            return selected, reason
    intel = intel_gpu()
    if intel:
        return "xpu", f"{intel}; driver/runtime functionality will be tested after installation."
    return "cpu", reason


def confirmed(message: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input(f"{message} [y/N] ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def uv(*args: str) -> None:
    subprocess.run(["uv", *args], cwd=ROOT, env=ENV, check=True)


def sync(profile: str) -> None:
    # Default uv sync selects CPU. Explicit GPU extras must exclude that group.
    extra = ("--extra", "cpu") if profile == "cpu" else ("--no-group", "cpu-default", "--extra", profile)
    uv("sync", "--locked", "--python", "3.12", *extra)


def smoke_test(profile: str) -> None:
    # --no-sync is essential: a plain uv run would select the default CPU group.
    code = """
import sys, torch
from torch import nn
profile = sys.argv[1]
if profile.startswith('cu'):
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert torch.version.cuda.replace('.', '') == profile[2:], (torch.version.cuda, profile)
    device = torch.device('cuda')
    print(torch.cuda.get_device_name(0), flush=True)
elif profile == 'xpu':
    assert torch.xpu.is_available(), 'XPU unavailable'
    device = torch.device('xpu')
    print(torch.xpu.get_device_name(0), flush=True)
else:
    assert torch.version.cuda is None and '+xpu' not in torch.__version__, 'Unexpected GPU build'
    device = torch.device('cpu')
    if torch.backends.mps.is_available():
        print('Apple MPS also available', flush=True)
torch.manual_seed(42)
model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8*6*6, 4)).to(device)
x = torch.randn(4, 3, 8, 8, device=device)
y = torch.randint(4, (4,), device=device)
opt = torch.optim.AdamW(model.parameters())
loss = nn.functional.cross_entropy(model(x), y)
loss.backward()
opt.step()
assert torch.isfinite(loss).item()
print(f'PyTorch {torch.__version__} | {device} | training smoke test passed', flush=True)
"""
    uv("run", "--locked", "--no-sync", "python", "-c", code, profile)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", choices=("auto", *BACKENDS), default="auto", help="Override hardware detection")
    parser.add_argument("--yes", action="store_true", help="Approve installation and CPU fallback non-interactively")
    parser.add_argument("--detect-only", action="store_true", help="Print the selected profile without syncing")
    parser.add_argument("--skip-kaggle", action="store_true", help="Do not install the optional global Kaggle shortcut")
    args = parser.parse_args()
    if not platform_supported():
        print(f"Unsupported platform for this lock: {platform.system()} {platform.machine()}. See README.", file=sys.stderr)
        return 2
    if args.extra not in ("auto", "cpu") and not gpu_platform():
        parser.error("CUDA and XPU extras are only configured for x86-64 Linux/Windows")
    profile, reason = detect() if args.extra == "auto" else (args.extra, "Explicit override")
    # Check configuration so a future profile change cannot silently drift from the lock.
    with (ROOT / "pyproject.toml").open("rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]
    if profile not in extras:
        parser.error(f"Profile {profile!r} is not defined in pyproject.toml")
    print(f"System: {platform.system()} {platform.machine()}\nDetected: {reason}\nSelected profile: {profile}", flush=True)
    if profile == "cpu" and args.extra == "auto" and platform.system() != "Darwin":
        print("Warning: falling back to CPU.", file=sys.stderr, flush=True)
    if args.detect_only:
        return 0
    uv("lock", "--check")
    if not confirmed(f"Synchronize .venv with the locked {profile} dependencies? GPU builds can be several GB.", args.yes):
        print("Cancelled; project dependencies were not installed.")
        return 1
    try:
        sync(profile)
        smoke_test(profile)
    except subprocess.CalledProcessError:
        if profile == "cpu" or not confirmed(f"{profile} installation or smoke test failed. Fall back to CPU?", args.yes):
            print("Setup failed. Check the driver and wheel compatibility, then rerun.", file=sys.stderr)
            return 1
        profile = "cpu"
        sync(profile)
        smoke_test(profile)
    if not args.skip_kaggle and confirmed("Install the optional global kaggle-cli shortcut?", args.yes):
        completion = ["--completion", "bash"] if Path(os.environ.get("SHELL", "")).name == "bash" else []
        try:
            uv("run", "--locked", "--no-sync", "python", "scripts/kaggle-cli/install.py", *completion)
        except subprocess.CalledProcessError:
            print("Environment ready; optional Kaggle shortcut installation failed. See README.", file=sys.stderr)
    print(f"Ready: {profile}. Launch notebooks with: uv run --locked --no-sync jupyter lab src", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
