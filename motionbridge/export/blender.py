"""Headless Blender exporter (.blend / .glb / .fbx) with readback audit and keyframe preview."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from motionbridge.backends._subprocess_bridge import to_wsl_path
from motionbridge.export.motion_npz import export_motion_npz
from motionbridge.schema.result import MotionResult
from motionbridge.schema.validation import validate_result


def detect_blender_executable(preferred: str = "auto", wsl_distro: Optional[str] = "Ubuntu-22.04") -> tuple[str, bool]:
    """Locate Blender executable, returning (command_or_path, use_wsl)."""
    if preferred and preferred != "auto":
        if preferred.startswith("/") and platform.system().lower() == "windows":
            return preferred, True
        return preferred, False

    # Prefer native Blender if found on PATH or standard Windows install path
    found = shutil.which("blender")
    if found:
        return found, False
    if platform.system().lower() == "windows":
        for ver in ("4.5", "4.4", "4.3", "4.2", "4.1", "4.0"):
            cand = Path(f"C:/Program Files/Blender Foundation/Blender {ver}/blender.exe")
            if cand.is_file():
                return str(cand), False
        # Fallback to WSL2 Blender if available
        if wsl_distro:
            probe = subprocess.run(
                ["wsl", "-d", wsl_distro, "--", "bash", "-lc", "test -x /home/felix/bin/blender && echo OK"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0 and "OK" in probe.stdout:
                return "/home/felix/bin/blender", True
    raise FileNotFoundError("No Blender executable found (checked PATH, Program Files, and WSL2).")


def export_blender_animation(
    result: MotionResult,
    rig_asset_path: Path | str,
    output_dir: Path | str,
    *,
    blender_executable: str = "auto",
    wsl_distro: Optional[str] = "Ubuntu-22.04",
    save_blend: bool = True,
    save_glb: bool = True,
    save_fbx: bool = True,
    render_preview: bool = False,
    preview_frames: Optional[list[int]] = None,
) -> dict[str, Any]:
    """Export a MotionResult via headless Blender to editable .blend/.glb/.fbx and perform readback verification."""
    validate_result(result)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rig_path = Path(rig_asset_path).resolve()
    if not rig_path.is_file():
        raise FileNotFoundError(f"Rig asset not found: {rig_path}")

    npz_path = export_motion_npz(result, out_dir / "motion.npz")
    audit_path = out_dir / "export_audit.json"
    job_path = out_dir / "_blender_job.json"
    worker_script = (Path(__file__).resolve().parent / "_blender_worker.py").resolve()

    exe, use_wsl = detect_blender_executable(blender_executable, wsl_distro=wsl_distro)

    job_payload = {
        "npz": to_wsl_path(npz_path) if use_wsl else str(npz_path),
        "rig_asset": to_wsl_path(rig_path) if use_wsl else str(rig_path),
        "out_dir": to_wsl_path(out_dir) if use_wsl else str(out_dir),
        "audit_out": to_wsl_path(audit_path) if use_wsl else str(audit_path),
        "fps": int(round(result.fps)),
        "save_blend": bool(save_blend),
        "save_glb": bool(save_glb),
        "save_fbx": bool(save_fbx),
        "render_preview": bool(render_preview),
        "preview_frames": preview_frames,
    }
    job_path.write_text(json.dumps(job_payload, indent=2), encoding="utf-8")

    if use_wsl:
        wsl_script = to_wsl_path(worker_script)
        wsl_job = to_wsl_path(job_path)
        cmd = [
            "wsl",
            "-d",
            wsl_distro or "Ubuntu-22.04",
            "--",
            exe,
            "--background",
            "--python",
            wsl_script,
            "--",
            wsl_job,
        ]
    else:
        cmd = [exe, "--background", "--python", str(worker_script), "--", str(job_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not audit_path.is_file():
        raise RuntimeError(
            f"Blender export failed (rc={proc.returncode}).\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["blender_executable"] = exe
    audit["used_wsl"] = use_wsl
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
