"""Environment check (stdlib only). Works on Windows and inside WSL2/Linux.

Writes reports/env_check_<platform>.json and prints a summary.
Usage:
    python scripts/00_env_check.py
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], timeout: int = 30) -> dict:
    exe = shutil.which(cmd[0])
    if exe is None:
        return {"cmd": " ".join(cmd), "found": False}
    try:
        env = dict(os.environ, WSL_UTF8="1")
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
        out = p.stdout or b""
        # wsl.exe without WSL_UTF8 support prints UTF-16LE
        text = out.decode("utf-16-le") if out[1:2] == b"\x00" else out.decode("utf-8", "replace")
        return {"cmd": " ".join(cmd), "found": True, "returncode": p.returncode,
                "stdout": text.strip(), "stderr": (p.stderr or b"").decode("utf-8", "replace").strip()}
    except Exception as e:  # noqa: BLE001
        return {"cmd": " ".join(cmd), "found": True, "error": repr(e)}


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    info: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "in_wsl": is_wsl(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
    }
    info["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader"])
    info["nvidia_smi_cuda"] = run(["nvidia-smi"])
    if info["nvidia_smi_cuda"].get("stdout"):
        line = [l for l in info["nvidia_smi_cuda"]["stdout"].splitlines() if "CUDA Version" in l]
        info["driver_max_cuda"] = line[0].split("CUDA Version:")[1].strip(" |") if line else None
        info["nvidia_smi_cuda"].pop("stdout")
    info["nvcc"] = run(["nvcc", "--version"])
    info["ffmpeg"] = run(["ffmpeg", "-version"])
    if info["ffmpeg"].get("stdout"):
        info["ffmpeg"]["stdout"] = info["ffmpeg"]["stdout"].splitlines()[0]
    if info["system"] == "Windows":
        info["wsl_status"] = run(["wsl", "--status"])
        info["wsl_list"] = run(["wsl", "-l", "-v"])
    try:
        import torch  # type: ignore
        info["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                         "cuda_available": torch.cuda.is_available(),
                         "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception as e:  # noqa: BLE001
        info["torch"] = {"error": repr(e)}
    du = shutil.disk_usage(ROOT)
    info["disk_free_gb_project_drive"] = round(du.free / 1e9, 1)

    tag = "wsl" if info["in_wsl"] else info["system"].lower()
    out = ROOT / "reports" / f"env_check_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
