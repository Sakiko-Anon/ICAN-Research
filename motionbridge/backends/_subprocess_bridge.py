"""Cross-environment subprocess bridge (native Python or WSL2 Conda env) with zero hardcoded paths."""

from __future__ import annotations

import os
import platform
import shlex
import subprocess
from pathlib import Path
from typing import Optional


def to_wsl_path(path: Path | str) -> str:
    """Convert a Windows path (e.g. D:\\foo\\bar) to a WSL mount path (/mnt/d/foo/bar)."""
    s = str(path)
    if s.startswith("/"):
        return s
    p = Path(s).resolve()
    drive = p.drive.rstrip(":").lower()
    if not drive:
        return p.as_posix()
    rest = p.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def resolve_asset_path(raw_path: Optional[str], assets_root: Optional[Path | str] = None) -> Optional[Path]:
    """Resolve a relative path against `assets_root` (or CWD) without hardcoding machine paths."""
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        return p
    base = Path(assets_root).resolve() if assets_root else Path.cwd().resolve()
    return (base / p).resolve()


def run_worker_module(
    module_name: str,
    worker_args: list[str],
    *,
    repo_root: Path,
    wsl_distro: Optional[str] = None,
    conda_env: Optional[str] = None,
    python_executable: Optional[str] = None,
    env_vars: Optional[dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a MotionBridge backend worker either natively or inside a WSL2 Conda environment."""
    is_windows = platform.system().lower() == "windows"
    extra_env = dict(env_vars or {})

    if is_windows and (wsl_distro or conda_env):
        distro = wsl_distro or "Ubuntu-22.04"
        wsl_root = to_wsl_path(repo_root)
        py_cmd = (
            f"~/miniconda3/envs/{shlex.quote(conda_env)}/bin/python"
            if conda_env
            else (shlex.quote(python_executable) if python_executable else "python3")
        )
        # Convert any Windows paths passed in worker_args
        conv_args = [
            to_wsl_path(a) if (len(a) >= 2 and a[1] == ":") else a
            for a in worker_args
        ]
        exports = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in extra_env.items())
        export_prefix = f"{exports} " if exports else ""
        bash_cmd = (
            f"cd {shlex.quote(wsl_root)} && "
            f"PYTHONPATH={shlex.quote(wsl_root)}:${{PYTHONPATH:-}} {export_prefix}"
            f"{py_cmd} -m {shlex.quote(module_name)} "
            + " ".join(shlex.quote(a) for a in conv_args)
        )
        cmd = ["wsl", "-d", distro, "--", "bash", "-lc", bash_cmd]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    # Native Linux / Windows Python invocation
    py = python_executable or (
        str(Path.home() / "miniconda3" / "envs" / conda_env / "bin" / "python")
        if (conda_env and not is_windows)
        else "python"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update({k: str(v) for k, v in extra_env.items()})
    cmd = [py, "-m", module_name, *worker_args]
    return subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
