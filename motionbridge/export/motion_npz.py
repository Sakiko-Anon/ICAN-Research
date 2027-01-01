"""Legacy-compatible motion.npz bridge exporter/reader for existing Blender & visualization tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from motionbridge.schema.result import MotionResult
from motionbridge.schema.validation import validate_result


def export_motion_npz(result: MotionResult, output_path: Path | str) -> Path:
    """Export MotionResult to historical `motion.npz` format (strictly allow_pickle=False)."""
    validate_result(result)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "global_positions": result.global_positions_fk.astype(np.float64),
        "positions_fk": result.global_positions_fk.astype(np.float64),
        "local_rotations": result.local_rotations.astype(np.float64),
        "root_positions": result.root_positions.astype(np.float64),
        "joint_names": np.asarray(result.skeleton.joint_names),
        "joint_ids": np.asarray(result.skeleton.joint_ids),
        "parents": result.skeleton.parents.astype(np.int32),
        "tpos_offsets": result.skeleton.rest_offsets.astype(np.float64),
        "rest_global_positions": result.skeleton.rest_global_positions.astype(np.float64),
        "fps": np.asarray(int(round(result.fps)), dtype=np.int64),
        "timestamps": result.timestamps.astype(np.float64),
        "source_indices": result.source_frame_ids.astype(np.int64),
        "backend_name": np.asarray(result.backend_name),
    }
    if result.global_positions_direct is not None:
        payload["positions_direct"] = result.global_positions_direct.astype(np.float64)
    np.savez_compressed(out, **payload)
    return out


def load_motion_npz(npz_path: Path | str) -> dict[str, np.ndarray]:
    with np.load(Path(npz_path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
