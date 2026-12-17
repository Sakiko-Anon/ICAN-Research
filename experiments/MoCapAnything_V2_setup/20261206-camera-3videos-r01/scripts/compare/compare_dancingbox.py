#!/usr/bin/env python3
"""Compare timeline coverage and report unpaired, ground-truth-free diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

EXP = Path(__file__).resolve().parents[2]
DB = EXP.parents[2] / "dancingbox/results_5090/camera_tests"
FPS = 30
WILD = "wild 模式无 GT。MAV2 与 DancingBox 的诊断量分别描述各自输出，不能据此评价 3D 精度。"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    def clean(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value
    path.write_text(json.dumps(clean(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def bvh_info(path):
    hierarchy, motion = path.read_text(encoding="utf-8").split("MOTION", 1)
    tokens = re.findall(r"[^\s{}]+|[{}]", hierarchy)
    parents = {}
    stack = []
    for index, token in enumerate(tokens):
        if token in ("ROOT", "JOINT"):
            name = tokens[index + 1]
            parents[name] = stack[-1] if stack else None
        elif token == "{":
            stack.append(tokens[index - 1])
        elif token == "}":
            stack.pop()
    frames = int(re.search(r"Frames:\s*(\d+)", motion)[1])
    timing = re.search(r"Frame Time:\s*([0-9.eE+-]+)", motion)
    rows = np.loadtxt(motion[timing.end():].splitlines(), ndmin=2)
    channels = sum(map(int, re.findall(r"CHANNELS\s+(\d+)", hierarchy)))
    if rows.shape != (frames, channels) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid BVH motion rows in {path}")
    return parents, frames, float(timing[1])


def stats(values):
    valid = values[np.isfinite(values)]
    if not valid.size:
        return {"mean": None, "p95": None, "max": None}
    return {"mean": float(valid.mean()), "p95": float(np.percentile(valid, 95)),
            "max": float(valid.max())}


def motion_metrics(raw, names, parents):
    count = len(names)
    pose = raw[:, :count].astype(np.float64)
    joint = {name: pose[:, i] for i, name in enumerate(names)}
    finite = np.isfinite(pose)
    coordinates = np.where(finite, pose, np.nan)
    result = {
        "pose_shape_with_padding": list(raw.shape),
        "analyzed_joints": count,
        "ignored_padding_joints": raw.shape[1] - count,
        "nan_count": int(np.isnan(pose).sum()),
        "inf_count": int(np.isinf(pose).sum()),
        "nonfinite_frames_0based": np.flatnonzero(~finite.all(axis=(1, 2))).tolist(),
        "joint_order": names,
        "units": "Native pose_pred units (no metric calibration). Derivatives use 30 fps.",
        "derivatives": {},
        "bone_length": {},
        "limb_displacement": {},
    }
    for order, name in enumerate(("speed", "acceleration", "jitter_jerk"), start=1):
        values = np.linalg.norm(np.diff(coordinates, n=order, axis=0), axis=2) * FPS ** order
        result["derivatives"][name] = {
            "definition": f"Norm of order-{order} backward finite difference, units/s^{order}",
            "first_defined_frame_0based": order,
            "summary": stats(values),
            "per_frame_per_joint": [[None] * count for _ in range(min(order, len(pose)))] + values.tolist(),
        }
    for name, parent in parents.items():
        if parent is None:
            continue
        lengths = np.linalg.norm(joint[name] - joint[parent], axis=1)
        valid = lengths[np.isfinite(lengths)]
        result["bone_length"][name] = {
            "parent": parent, "valid_frames": int(valid.size),
            "mean": float(valid.mean()) if valid.size else None,
            "variance_population": float(valid.var()) if valid.size else None,
        }
    for side, side_name in (("L", "left"), ("R", "right")):
        for limb, tip, anchor in (("arm", "Wrist", "Shoulder"), ("leg", "Ankle", "Hip")):
            tip_name, anchor_name = f"{tip}_{side}", f"{anchor}_{side}"
            relative = joint[tip_name] - joint[anchor_name]
            values = np.linalg.norm(relative - relative[0], axis=1)
            result["limb_displacement"][f"{side_name}_{limb}"] = {
                "definition": f"Change in {anchor_name} → {tip_name} vector from frame 0, Euclidean norm",
                "summary": stats(values),
                "per_frame": values.tolist(),
            }
    return result, coordinates


def bbox_window(bboxes, mapped, keep):
    indices = np.flatnonzero(keep)
    boxes = bboxes[indices]
    zero = np.equal(boxes, 0).all(axis=(2, 3))
    centers = boxes.mean(axis=2)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=2)
    parts = {}
    for part in range(boxes.shape[1]):
        maximum = int(steps[:, part].argmax()) if len(steps) else None
        parts[str(part)] = {
            "zero_bbox_count": int(zero[:, part].sum()),
            "zero_bbox_original_frames_0based": mapped[indices[zero[:, part]]].tolist(),
            "center_step": stats(steps[:, part]),
            "max_step_original_frame_0based": int(mapped[indices[maximum + 1]]) if maximum is not None else None,
            "max_step_touches_zero_bbox": bool(zero[maximum:maximum + 2, part].any()) if maximum is not None else None,
        }
    return {"samples": int(len(indices)), "all_zero_frame_count": int(zero.all(axis=1).sum()),
            "parts": parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vid", choices=["video01", "video02", "video03"])
    parser.add_argument("expected_frames", type=int)
    parser.add_argument("--smoke", action="store_true", help="Use the 32-frame MAV2 smoke prefix of video01")
    args = parser.parse_args()
    if args.smoke and (args.vid, args.expected_frames) != ("video01", 32):
        parser.error("--smoke requires video01 32")
    vid, expected = args.vid, args.expected_frames
    tag, subject = ("smoke", "smoke32") if args.smoke else (vid, vid)
    prefix = EXP / f"outputs/mav2_raw_{tag}/videos_{tag}/Mannequin22#{subject}/Mannequin22_Mannequin22"
    pose_path, bvh_path = (Path(str(prefix) + suffix) for suffix in ("_pose_pred.npy", "_rot6d_pred.bvh"))
    py_species = EXP / "preprocessing/work/zoo/species_info_dict.npy"
    # Trusted local preprocessing artifact contains a pickled dictionary.
    names = list(np.load(py_species, allow_pickle=True).item()["Mannequin22"]["joints_name"])
    parents, bvh_frames, bvh_dt = bvh_info(bvh_path)
    if names != list(parents) or len(names) != 22:
        raise ValueError("BVH and Mannequin22 species joint orders differ")
    raw = np.load(pose_path, allow_pickle=False)
    if raw.ndim != 3 or raw.shape[1] < len(names) or raw.shape[2] != 3:
        raise ValueError(f"Invalid pose shape {raw.shape}")
    metrics, coordinates = motion_metrics(raw, names, parents)

    db_vid = f"video_{vid[-2:]}"
    folder = DB / db_vid
    diag_path = folder / "mocap/diagnostics.json"
    map_path = folder / "mocap/mocap_frame_mapping.csv"
    input_map_path = folder / "input/frame_mapping.csv"
    db_metadata_path = folder / "input/metadata.json"
    mav2_metadata_path = EXP / f"inputs/frame_mapping/{vid[-2:]}_mapping.json"
    db_metadata = read_json(db_metadata_path)
    mav2_metadata = read_json(mav2_metadata_path)
    matching_sha = db_metadata["original_sha256"] == mav2_metadata["src_sha256"]
    bbox_path = folder / "mocap/bboxs.npy"
    camera_report = DB / "CAMERA_TEST_REPORT.md"
    diag = read_json(diag_path)
    with map_path.open(encoding="utf-8-sig", newline="") as stream:
        mapping = list(csv.DictReader(stream))
    with input_map_path.open(encoding="utf-8-sig", newline="") as stream:
        original_count = sum(1 for _ in csv.DictReader(stream))
    mapped = np.array([int(row["original_frame"]) for row in mapping])
    bboxes = np.load(bbox_path, allow_pickle=False)
    if list(bboxes.shape) != diag["bbox_shape"] or len(mapped) != len(bboxes) or not np.isfinite(bboxes).all():
        raise ValueError("DancingBox raw boxes disagree with archived diagnostics or mapping")
    validation = read_json(DB / "validation.json")["videos"][db_vid]
    comparison_frames = int(validation["comparison"]["nb_read_frames"])
    overlap = (mapped >= 0) & (mapped < min(len(raw), bvh_frames, expected))
    full_boxes = bbox_window(bboxes, mapped, np.ones(len(mapped), dtype=bool))
    if (full_boxes["all_zero_frame_count"] != diag["all_zero_frames"] or
            {k: p["zero_bbox_count"] for k, p in full_boxes["parts"].items()} != diag["zero_frames_per_part"]):
        raise ValueError("DancingBox bbox zero counts disagree with archived diagnostics")
    report_row = next(row for row in camera_report.read_text(encoding="utf-8").splitlines()
                      if row.startswith(f"| {vid[-2:]} | interval=") or
                      row.startswith(f"| {vid[-2:]} | **interval="))
    archived_note = report_row.rsplit("|", 2)[-2].strip()
    aligned = bool(
        len(raw) == bvh_frames == expected and np.isclose(bvh_dt, 1 / FPS, rtol=0.001)
        and matching_sha and db_metadata["fps"] == FPS
        and original_count == db_metadata["frames"] == comparison_frames and (args.smoke or original_count == expected)
        and np.array_equal(mapped, np.arange(0, original_count, diag["sampling_interval"]))
        and np.allclose([float(row["timestamp_seconds"]) for row in mapping], mapped / FPS, atol=1e-7)
    )
    scope = "冒烟测试，仅覆盖 video01 前 32 帧" if args.smoke else "完整视频"
    report = {
        "video": vid, "scope": scope, "evaluation_limit": WILD,
        "sources": {key: str(path) for key, path in {
            "pose": pose_path, "bvh": bvh_path, "species_info": py_species, "bbox": bbox_path,
            "mocap_frame_mapping": map_path, "input_frame_mapping": input_map_path,
            "dancingbox_input_metadata": db_metadata_path, "mav2_input_metadata": mav2_metadata_path,
            "diagnostics": diag_path, "validation": DB / "validation.json",
            "camera_report": camera_report,
        }.items()},
        "timeline": {
            "aligned": aligned, "source_sha256_matches": matching_sha,
            "mav2_original_sha256": mav2_metadata["src_sha256"],
            "dancingbox_original_sha256": db_metadata["original_sha256"],
            "expected_mav2_frames": expected, "mav2_pose_frames": len(raw),
            "mav2_bvh_frames": bvh_frames, "mav2_bvh_frame_time_seconds": bvh_dt,
            "source_fps": FPS, "dancingbox_source_frames": original_count,
            "dancingbox_comparison_video_frames": comparison_frames,
            "dancingbox_mocap_samples_full_clip": len(mapping),
            "dancingbox_sampling_interval": diag["sampling_interval"],
            "dancingbox_mocap_fps": diag["mocap_fps"],
            "shared_original_frames_0based": mapped[overlap].tolist(),
        },
        "dancingbox": {
            "camera_report_observations_full_clip": archived_note,
            "archived_diagnostics_full_clip": diag,
            "recomputed_bbox_within_overlap": bbox_window(bboxes, mapped, overlap),
            "center_step_definition": "Euclidean distance between consecutive sampled bbox centers, including zero transitions.",
        },
        "mav2": metrics,
    }
    out = EXP / "outputs/compare" / ("smoke" if args.smoke else vid)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "compare.json", report)
    write_json(out / "overlay_data.json", {
        "scope": scope, "joint_order": names, "parents": parents,
        "coordinate_note": "MAV2 raw pose coordinates and DancingBox native bbox coordinates. "
                           "2D overlay requires method-specific projection and camera calibration.",
        "frames_0based": list(range(len(raw))), "times_seconds": (np.arange(len(raw)) / FPS).tolist(),
        "mav2_pose_xyz": coordinates.tolist(), "dancingbox_original_frames_0based": mapped[overlap].tolist(),
        "dancingbox_bbox_corners_xyz": bboxes[overlap].tolist(),
    })
    lines = [
        f"# {vid} 对照", "", scope, "", WILD, "",
        f"- MAV2 pose / BVH / 预期均按 30 fps 对照，分别为 {len(raw)} / {bvh_frames} / {expected} 帧。",
        f"- 两套归档的原视频 SHA-256 {'一致' if matching_sha else '不一致'}。",
        f"- DancingBox 原视频与对照视频 {original_count} / {comparison_frames} 帧。"
        f"MoCap 全片 {len(mapping)} 个采样点（间隔 {diag['sampling_interval']}，{diag['mocap_fps']:g} fps），"
        f"共有 {overlap.sum()} 个采样点落在 MAV2 范围内。时间轴核验 {'通过' if aligned else '失败'}。",
        f"- DancingBox 全片原报告观测：{archived_note}。",
        f"- MAV2 的 {len(names)} 个有效关节共有 {metrics['nan_count']} 个 NaN、{metrics['inf_count']} 个 Inf。", "",
        "## DancingBox 重叠范围内的 bbox 诊断", "",
        "| 部件索引 | 置零样本 | 最大中心步长（归档坐标） | 到达原始帧（0 起始） | 经过置零样本 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for part, value in report["dancingbox"]["recomputed_bbox_within_overlap"]["parts"].items():
        maximum = value["center_step"]["max"]
        lines.append(f"| {part} | {value['zero_bbox_count']} | "
                     f"{format(maximum, '.6g') if maximum is not None else '—'} | "
                     f"{value['max_step_original_frame_0based']} | {value['max_step_touches_zero_bbox']} |")
    lines += ["", "## MAV2 逐帧诊断", "",
              "速度、加速度和 jitter（jerk，三阶差分）使用 pose 原生坐标，按 30 fps 换算。"
              "骨长采用每条父子关节边的跨帧总体方差。四肢曲线采用相对肩或髋的末端向量相对第 0 帧的位移。", ""]
    for name, derivative in metrics["derivatives"].items():
        summary = derivative["summary"]
        p95 = summary["p95"]
        lines.append(f"- {name} 全有效帧关节 P95：{format(p95, '.6g') if p95 is not None else '—'}。")
    lines += ["", "逐关节、逐帧数组、骨长方差及四肢曲线见 [compare.json](compare.json)。"
              "两侧三维坐标和原始帧映射见 [overlay_data.json](overlay_data.json)，叠到源画面需要额外的投影标定。", ""]
    (out / "compare.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{vid} {scope}: timeline={'PASS' if aligned else 'FAIL'} ({out})")
    return 0 if aligned else 1


if __name__ == "__main__":
    raise SystemExit(main())
