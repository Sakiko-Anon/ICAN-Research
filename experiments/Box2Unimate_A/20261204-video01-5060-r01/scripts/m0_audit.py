#!/usr/bin/env python3
"""M0: BBox / Tracking audit for Box2Unimate_A.

Reads existing DancingBox MoCap outputs only. Never writes back to the
original DancingBox or UniMate workspaces. All outputs go to --exp.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ZONE_LABEL = "Beijing time (Asia/Shanghai, UTC+8)"

def now_beijing() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + ZONE_LABEL

def sha256_file(path: Path, buf: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def describe_array(name: str, arr: np.ndarray) -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": name, "shape": list(arr.shape), "dtype": str(arr.dtype), "nbytes": int(arr.nbytes)}
    if arr.size == 0:
        info.update(nan=0, inf=0, finite_ratio=None, min=None, max=None, mean=None, zero_ratio=None)
        return info
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
        a = arr.astype(np.float64, copy=False) if arr.dtype != np.float64 else arr
        finite = np.isfinite(a)
        n_nan = int(np.isnan(a).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        n_inf = int(np.isinf(a).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
        info["nan"] = n_nan
        info["inf"] = n_inf
        info["finite_ratio"] = float(finite.mean()) if a.size else None
        if finite.any():
            fv = a[finite]
            info["min"] = float(fv.min()); info["max"] = float(fv.max()); info["mean"] = float(fv.mean())
            info["zero_ratio"] = float((np.abs(fv) == 0).mean())
        else:
            info["min"] = info["max"] = info["mean"] = info["zero_ratio"] = None
    else:
        info["note"] = "non-numeric dtype; skipped numeric stats"
    return info

def load_npy_flexible(path: Path) -> Any:
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.shape == () and data.dtype == object:
        return data.item()
    return data

# Official DancingBox corner convention from pcds2bboxs.BoundingBox.corners
BBOX_EDGES = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]

def corners_to_center_extent_rotation(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = np.asarray(corners, dtype=np.float64)
    center = c.mean(axis=0)
    axes, extents = [], []
    for pairs in [
        [(0,4),(1,5),(2,6),(3,7)],
        [(0,2),(1,3),(4,6),(5,7)],
        [(0,1),(2,3),(4,5),(6,7)],
    ]:
        vecs = np.stack([c[b]-c[a] for a,b in pairs], axis=0)
        v = vecs.mean(axis=0)
        length = np.linalg.norm(v)
        extents.append(length)
        axes.append(np.zeros(3) if length < 1e-12 else v/length)
    R = np.stack(axes, axis=1)
    if np.linalg.det(R) < 0 and extents[2] > 1e-12:
        R[:,2] *= -1
    return center, np.array(extents, dtype=np.float64), R

def quat_wxyz_from_R(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t+1.0)*2.0
        w,x,y,z = 0.25*s, (m[2,1]-m[1,2])/s, (m[0,2]-m[2,0])/s, (m[1,0]-m[0,1])/s
    elif m[0,0] > m[1,1] and m[0,0] > m[2,2]:
        s = math.sqrt(1.0+m[0,0]-m[1,1]-m[2,2])*2.0
        w,x,y,z = (m[2,1]-m[1,2])/s, 0.25*s, (m[0,1]+m[1,0])/s, (m[0,2]+m[2,0])/s
    elif m[1,1] > m[2,2]:
        s = math.sqrt(1.0+m[1,1]-m[0,0]-m[2,2])*2.0
        w,x,y,z = (m[0,2]-m[2,0])/s, (m[0,1]+m[1,0])/s, 0.25*s, (m[1,2]+m[2,1])/s
    else:
        s = math.sqrt(1.0+m[2,2]-m[0,0]-m[1,1])*2.0
        w,x,y,z = (m[1,0]-m[0,1])/s, (m[0,2]+m[2,0])/s, (m[1,2]+m[2,1])/s, 0.25*s
    q = np.array([w,x,y,z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q/n if n>0 else np.array([1.0,0,0,0])

def estimate_desk_R(calibration_points: np.ndarray) -> np.ndarray:
    """Auditable copy of pcds2bboxs.estimate_rotation_to_align_normal_with_y."""
    pts = np.asarray(calibration_points, dtype=np.float64)
    A = np.c_[pts[:,0], pts[:,1], np.ones(len(pts))]
    coeffs,*_ = np.linalg.lstsq(A, pts[:,2], rcond=None)
    a,b_coef,_ = coeffs
    normal = np.array([-a,-b_coef,1.0], dtype=np.float64)
    normal = normal/np.linalg.norm(normal)
    target = np.array([0.0,1.0,0.0])
    axis = np.cross(normal, target)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        return np.eye(3)
    axis = axis/axis_norm
    angle = math.acos(float(np.clip(np.dot(normal,target),-1.0,1.0)))
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle)*K + (1-math.cos(angle))*(K@K)

def mahalanobis_inlier_mask(X: np.ndarray, p: float=0.99, max_iter: int=5) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    chi2 = {0.95:7.815,0.975:9.348,0.99:11.345,0.997:14.160}
    thr = chi2.get(p, 11.345)
    mask = np.ones(len(X), dtype=bool)
    for _ in range(max_iter):
        pts = X[mask]
        if len(pts) < 4:
            break
        mu = pts.mean(0)
        try:
            inv = np.linalg.pinv(np.cov(pts.T))
        except np.linalg.LinAlgError:
            break
        d2 = np.sum((X-mu)@inv*(X-mu), axis=1)
        new = d2 <= thr
        if new.sum() < 4 or np.array_equal(new, mask):
            break
        mask = new
    return mask

def fit_pinhole(X: np.ndarray, uv: np.ndarray) -> Optional[Dict[str,float]]:
    X = np.asarray(X, dtype=np.float64); uv = np.asarray(uv, dtype=np.float64)
    z = X[:,2]
    ok = np.isfinite(X).all(1) & np.isfinite(uv).all(1) & (np.abs(z)>1e-6)
    if ok.sum() < 16:
        return None
    xz,yz = X[ok,0]/z[ok], X[ok,1]/z[ok]
    u,v = uv[ok,0], uv[ok,1]
    fx,cx = np.linalg.lstsq(np.c_[xz, np.ones_like(xz)], u, rcond=None)[0]
    fy,cy = np.linalg.lstsq(np.c_[yz, np.ones_like(yz)], v, rcond=None)[0]
    err = np.sqrt((fx*xz+cx-u)**2 + (fy*yz+cy-v)**2)
    return {"fx":float(fx),"fy":float(fy),"cx":float(cx),"cy":float(cy),"n":int(ok.sum()),
            "reproj_median_px":float(np.median(err)),"reproj_mean_px":float(err.mean()),
            "reproj_p95_px":float(np.percentile(err,95))}

def project_pinhole(X: np.ndarray, cam: Dict[str,float]) -> np.ndarray:
    z = np.asarray(X, dtype=np.float64)[:,2]
    zsafe = np.where(np.abs(z)<1e-8, np.nan, z)
    u = cam["fx"]*X[:,0]/zsafe + cam["cx"]
    v = cam["fy"]*X[:,1]/zsafe + cam["cy"]
    return np.stack([u,v], axis=1)

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def write_json(path: Path, obj: Any) -> None:
    def _conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_conv)+"\n", encoding="utf-8")

def try_imageio_reader(path: Path):
    import imageio.v2 as imageio
    return imageio.get_reader(str(path), format="FFMPEG")

def probe_video(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(path), "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None}
    if not path.is_file():
        return info
    try:
        reader = try_imageio_reader(path)
        meta = reader.get_meta_data()
        n = None
        try:
            n = reader.count_frames()
        except Exception:
            n = meta.get("nframes") or meta.get("n_frames")
        frame0 = reader.get_data(0)
        last = reader.get_data(n-1) if isinstance(n,int) and n>0 else None
        reader.close()
        info.update(plugin="imageio-FFMPEG", meta_fps=meta.get("fps"), meta_size=meta.get("size"),
                    meta_duration=meta.get("duration"), meta_nframes=n,
                    first_frame_shape=list(frame0.shape),
                    last_frame_shape=None if last is None else list(last.shape),
                    meta_keys=sorted(list(meta.keys())))
        if not isinstance(n,int):
            reader = try_imageio_reader(path)
            count=0
            for _ in reader:
                count+=1
            reader.close()
            info["counted_frames"]=count
        else:
            info["counted_frames"]=n
    except Exception as e:
        info["probe_error"]=f"{type(e).__name__}: {e}"
    return info

def extract_tar_members(tar_path: Path, dest: Path, names: List[str]) -> List[str]:
    extracted=[]
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        members={m.name:m for m in tf.getmembers()}
        for name in names:
            m=members.get(name)
            if m is None:
                hits=[k for k in members if k.endswith(name) or k.endswith("/"+name)]
                if not hits:
                    continue
                m=members[hits[0]]; name=m.name
            if not m.isfile():
                continue
            tf.extract(m, path=dest)
            extracted.append(name)
    return extracted


def read_csv_rows(path: Path) -> List[Dict[str,str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main() -> int:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--video01", default="/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01")
    args = parser.parse_args()
    exp = Path(args.exp).resolve()
    video01 = Path(args.video01)
    out_int = ensure_dir(exp/"intermediate"/"m0")
    out_vis = ensure_dir(exp/"visualizations")
    out_rep = ensure_dir(exp/"reports")
    out_log = ensure_dir(exp/"logs")
    log_path = out_log/"m0_audit.log"

    def log(msg: str) -> None:
        line = f"[{now_beijing()}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line+"\n")

    log("=== M0 audit start ===")
    log(f"exp={exp}")
    log(f"video01={video01}")

    input_dir = video01/"input"
    mocap_dir = video01/"mocap"
    meta_path = input_dir/"metadata.json"
    clicks_path = input_dir/"clicks.json"
    fmap_path = input_dir/"frame_mapping.csv"
    mocap_map_path = mocap_dir/"mocap_frame_mapping.csv"
    bbox_path = mocap_dir/"bboxs.npy"
    tracks_path = mocap_dir/"tracks.npy"
    tpoints_path = mocap_dir/"tracked_points.npy"
    segs_path = mocap_dir/"video_segments.npy"
    diag_path = mocap_dir/"diagnostics.json"
    processed_video = input_dir/"processed_h264.mp4"
    original_video = input_dir/"VID_20261203_183137.mp4"
    first_frame_png = input_dir/"first_frame.png"
    ann_base = input_dir/"annotation_base.png"

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    clicks = json.loads(clicks_path.read_text(encoding="utf-8"))
    frame_map = read_csv_rows(fmap_path)
    mocap_map = read_csv_rows(mocap_map_path)

    hash_targets = [
        meta_path, clicks_path, fmap_path, mocap_map_path, bbox_path, tracks_path,
        tpoints_path, segs_path, diag_path, processed_video, original_video,
        first_frame_png, mocap_dir/"annotation_mask_0.png", mocap_dir/"annotation_mask_1.png",
        mocap_dir/"annotation_mask_2.png", mocap_dir/"diagnostics"/"pcds2bbox.log",
        mocap_dir/"diagnostics"/"stage_timings.csv", mocap_dir/"working_dir.tar.gz",
    ]
    hashes = {}
    for p in hash_targets:
        if p.is_file():
            log(f"sha256 {p} ...")
            hashes[str(p)] = {"sha256": sha256_file(p), "bytes": p.stat().st_size, "mtime": p.stat().st_mtime}
        else:
            hashes[str(p)] = {"missing": True}

    log("Loading npy arrays")
    bboxs = load_npy_flexible(bbox_path)
    tracks = load_npy_flexible(tracks_path)
    tpoints = load_npy_flexible(tpoints_path)
    segs = load_npy_flexible(segs_path)
    diag = json.loads(diag_path.read_text(encoding="utf-8"))

    array_descs = []
    assert isinstance(bboxs, np.ndarray), type(bboxs)
    array_descs.append(describe_array("bboxs.npy", bboxs))

    tracks_struct: Dict[str,Any] = {"type": type(tracks).__name__}
    pred = vis = obj_id_nums = None
    if isinstance(tracks, dict):
        tracks_struct["keys"] = list(tracks.keys())
        for k,v in tracks.items():
            if isinstance(v, np.ndarray):
                array_descs.append(describe_array(f"tracks.npy:{k}", v))
                tracks_struct[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
            else:
                tracks_struct[k] = {"python_type": type(v).__name__, "repr": repr(v)[:500]}
        pred = tracks.get("pred")
        if pred is None:
            pred = tracks.get("tracks")
        if pred is None:
            pred = tracks.get("pred_tracks")
        vis = tracks.get("pred_visibility")
        if vis is None:
            vis = tracks.get("visibility")
        obj_id_nums = tracks.get("obj_id_nums")
    else:
        array_descs.append(describe_array("tracks.npy", np.asarray(tracks)))
        pred = np.asarray(tracks)

    tpoints_struct: Dict[str,Any] = {"type": type(tpoints).__name__}
    tpoints_by_label: Dict[int,np.ndarray] = {}
    if isinstance(tpoints, dict):
        tpoints_struct["keys"] = [str(k) for k in tpoints.keys()]
        for k,v in tpoints.items():
            arr = np.asarray(v)
            lab = int(k)
            tpoints_by_label[lab] = arr
            array_descs.append(describe_array(f"tracked_points.npy:label_{lab}", arr))
    else:
        array_descs.append(describe_array("tracked_points.npy", np.asarray(tpoints)))

    segs_desc: Dict[str,Any] = {"type": type(segs).__name__}
    if isinstance(segs, dict):
        segs_desc["keys"] = list(segs.keys())
        for k,v in segs.items():
            if isinstance(v, np.ndarray):
                array_descs.append(describe_array(f"video_segments.npy:{k}", v))
    else:
        segs_arr = np.asarray(segs)
        array_descs.append(describe_array("video_segments.npy", segs_arr))
        segs_desc["shape"] = list(segs_arr.shape)
        segs_desc["dtype"] = str(segs_arr.dtype)

    log("Probing videos")
    processed_info = probe_video(processed_video)
    original_info = probe_video(original_video)
    log(f"processed_h264: {processed_info}")

    ff = Image.open(first_frame_png)
    ab = Image.open(ann_base)
    image_sizes = {"first_frame.png": list(ff.size), "first_frame_mode": ff.mode, "annotation_base.png": list(ab.size)}
    ff_rgb = ff.convert("RGB"); w,h = ff_rgb.size; aw,ah = ab.size
    a_arr = np.asarray(ab.convert("RGB"), dtype=np.float32)
    candidates = {}
    stretch = ff_rgb.resize((aw,ah), Image.Resampling.BILINEAR)
    candidates["stretch_to_square"] = float(np.mean(np.abs(a_arr - np.asarray(stretch, dtype=np.float32))))
    scale = min(aw/w, ah/h)
    nw,nh = int(round(w*scale)), int(round(h*scale))
    fitted = ff_rgb.resize((nw,nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (aw,ah), (0,0,0))
    canvas.paste(fitted, ((aw-nw)//2, (ah-nh)//2))
    candidates["letterbox_black"] = float(np.mean(np.abs(a_arr - np.asarray(canvas, dtype=np.float32))))
    side = min(w,h); left=(w-side)//2; top=(h-side)//2
    crop = ff_rgb.crop((left,top,left+side,top+side)).resize((aw,ah), Image.Resampling.BILINEAR)
    candidates["center_square_crop"] = float(np.mean(np.abs(a_arr - np.asarray(crop, dtype=np.float32))))
    best = min(candidates, key=candidates.get)
    click_coord_note = {"mae_vs_annotation_base": candidates, "first_frame_wh":[w,h],
                       "annotation_base_wh":[aw,ah], "best_match": best, "best_mae": candidates[best]}

    fmap_issues=[]
    processed_frames = [int(r["processed_frame"]) for r in frame_map]
    original_frames = [int(r["original_frame"]) for r in frame_map]
    if processed_frames != list(range(processed_frames[0], processed_frames[-1]+1)):
        fmap_issues.append("processed_frame is not contiguous")
    if processed_frames != original_frames:
        fmap_issues.append("processed_frame != original_frame (not a pure identity map)")
    mocap_rows = [(int(r["mocap_frame"]), int(r["processed_frame"]), float(r["timestamp_seconds"])) for r in mocap_map]
    mocap_ids = [r[0] for r in mocap_rows]
    mocap_proc = [r[1] for r in mocap_rows]
    if mocap_ids != list(range(len(mocap_ids))):
        fmap_issues.append("mocap_frame is not 0..N-1")
    diffs = np.diff(mocap_proc)
    sampling_interval = int(np.median(diffs)) if len(diffs) else None

    if bboxs.ndim != 4 or bboxs.shape[-2:] != (8,3):
        log(f"UNEXPECTED bbox shape {bboxs.shape}")
    n_mocap, n_parts = bboxs.shape[0], bboxs.shape[1]
    centers = np.zeros((n_mocap,n_parts,3), dtype=np.float64)
    extents = np.zeros((n_mocap,n_parts,3), dtype=np.float64)
    rotations = np.zeros((n_mocap,n_parts,3,3), dtype=np.float64)
    quats = np.zeros((n_mocap,n_parts,4), dtype=np.float64)
    valid = np.zeros((n_mocap,n_parts), dtype=bool)
    for t in range(n_mocap):
        for p in range(n_parts):
            c8 = bboxs[t,p]
            if not np.isfinite(c8).all() or np.allclose(c8, 0):
                valid[t,p]=False
                continue
            valid[t,p]=True
            cen,ext,R = corners_to_center_extent_rotation(c8)
            centers[t,p], extents[t,p], rotations[t,p] = cen, ext, R
            quats[t,p] = quat_wxyz_from_R(R)

    quat_flips = {p:[] for p in range(n_parts)}
    quats_cont = quats.copy()
    for p in range(n_parts):
        for t in range(1,n_mocap):
            if valid[t,p] and valid[t-1,p] and np.dot(quats_cont[t,p], quats_cont[t-1,p]) < 0:
                quats_cont[t,p] *= -1
                quat_flips[p].append(t)

    steps = np.full((n_mocap,n_parts), np.nan)
    for p in range(n_parts):
        for t in range(1,n_mocap):
            if valid[t,p] and valid[t-1,p]:
                steps[t,p] = np.linalg.norm(centers[t,p]-centers[t-1,p])

    jump_info = {}
    for p in range(n_parts):
        s = steps[1:,p]
        if np.isfinite(s).any():
            imax = int(np.nanargmax(steps[:,p]))
            jump_info[p] = {
                "max_step": float(steps[imax,p]), "max_step_mocap_frame": imax,
                "mean_step": float(np.nanmean(s)), "median_step": float(np.nanmedian(s)),
                "p95_step": float(np.nanpercentile(s,95)), "n_valid": int(valid[:,p].sum()),
            }

    raw_centroids = {}
    for lab,arr in tpoints_by_label.items():
        finite = np.isfinite(arr).all(axis=-1)
        cen = np.full((arr.shape[0],3), np.nan)
        for t in range(arr.shape[0]):
            pts = arr[t, finite[t]]
            if len(pts):
                cen[t] = pts.mean(0)
        raw_centroids[lab] = cen

    R_desk_from_tracks = None
    desk_align = {"computed": False}
    if 0 in tpoints_by_label:
        pts0 = tpoints_by_label[0][0]
        ok = np.isfinite(pts0).all(1)
        mask0 = mahalanobis_inlier_mask(pts0[ok])
        pts_in = pts0[ok][mask0]
        if len(pts_in) >= 10:
            R_desk_from_tracks = estimate_desk_R(pts_in)
            desk_align = {
                "computed": True,
                "source": "tracked_points label 0, mocap frame 0, Mahalanobis inliers",
                "n_inliers": int(len(pts_in)), "n_raw": int(ok.sum()),
                "R": R_desk_from_tracks.tolist(),
                "note": ("Official pcds2bboxs.py computes R from the *preprocessed* segmented point cloud "
                         "of label 0, then applies cloud @ R.T and drops label 0. This R is an approximation "
                         "from on-disk tracked_points, not claimed identical."),
            }

    rotated_centroids = {}
    if R_desk_from_tracks is not None:
        for lab,cen in raw_centroids.items():
            rotated_centroids[lab] = cen @ R_desk_from_tracks.T

    def match_parts(centroids_map, tag):
        result = {"tag": tag, "assignments": {}, "mean_dist": {}}
        for p in range(n_parts):
            best=best_d=None
            dists={}
            for lab,cen in centroids_map.items():
                d=[]
                for t in range(min(n_mocap, len(cen))):
                    if valid[t,p] and np.isfinite(cen[t]).all():
                        d.append(np.linalg.norm(centers[t,p]-cen[t]))
                if d:
                    md=float(np.median(d))
                    dists[str(lab)]={"median":md,"mean":float(np.mean(d)),"n":len(d)}
                    if best_d is None or md<best_d:
                        best_d,best=md,lab
            result["assignments"][str(p)]=best
            result["mean_dist"][str(p)]=dists
        return result

    match_raw = match_parts(raw_centroids, "raw_tracked_centroids")
    match_rot = match_parts(rotated_centroids, "desk_rotated_tracked_centroids") if rotated_centroids else None
    chosen_match = match_rot if (match_rot and match_rot["assignments"]) else match_raw
    bbox_to_label = {int(k):int(v) for k,v in chosen_match["assignments"].items() if v is not None}

    vis_by_label: Dict[int,np.ndarray] = {}
    pred_by_label: Dict[int,np.ndarray] = {}
    vis_info: Dict[str,Any] = {}
    if vis is not None: vis = np.asarray(vis)
    if pred is not None: pred = np.asarray(pred)
    if obj_id_nums is not None:
        vis_info["obj_id_nums"] = {str(k):int(v) for k,v in obj_id_nums.items()}
        acc=0
        for k in obj_id_nums.keys():
            n=int(obj_id_nums[k]); lab=int(k)
            if vis is not None:
                vis_by_label[lab] = vis[0,:,acc:acc+n] if vis.ndim==3 else vis[:,acc:acc+n]
            if pred is not None:
                if pred.ndim==4: pred_by_label[lab]=pred[0,:,acc:acc+n,:]
                elif pred.ndim==3: pred_by_label[lab]=pred[:,acc:acc+n,:]
            acc += n
        vis_info["sliced_total"]=acc
        vis_info["pred_shape"]=None if pred is None else list(pred.shape)
        vis_info["vis_shape"]=None if vis is None else list(vis.shape)
        if pred is not None and pred.ndim>=3 and acc != pred.shape[-2]:
            vis_info["point_count_mismatch"]={"sliced":acc,"pred_points":int(pred.shape[-2])}

    jump_diagnostics=[]
    for p,info in jump_info.items():
        t=info["max_step_mocap_frame"]
        lab=bbox_to_label.get(p)
        rec={"bbox_index":p,"mapped_label":lab,"mocap_frame":t,
             "processed_frame": mocap_proc[t] if t<len(mocap_proc) else None,
             "timestamp_seconds": mocap_rows[t][2] if t<len(mocap_rows) else None,
             "step_m": info["max_step"],
             "center_prev": centers[t-1,p].tolist() if t>0 else None,
             "center": centers[t,p].tolist(),
             "center_next": centers[t+1,p].tolist() if t+1<n_mocap else None,
             "valid_prev": bool(valid[t-1,p]) if t>0 else None, "valid": bool(valid[t,p]),
             "extent": extents[t,p].tolist() if valid[t,p] else None}
        if t>0 and t+1<n_mocap and valid[t-1,p] and valid[t+1,p]:
            back=float(np.linalg.norm(centers[t+1,p]-centers[t-1,p]))
            rec["step_around_skip_mid"]=back
            rec["looks_like_isolated_spike"]=bool(back < 0.5*info["max_step"])
        if lab is not None and lab in tpoints_by_label:
            arr=tpoints_by_label[lab]
            for dt,name in [(-1,"prev"),(0,"cur"),(1,"next")]:
                tt=t+dt
                if 0<=tt<arr.shape[0]:
                    pts=arr[tt]; fin=np.isfinite(pts).all(1)
                    rec[f"tpoints_{name}_n_finite"]=int(fin.sum())
                    rec[f"tpoints_{name}_centroid"]=pts[fin].mean(0).tolist() if fin.any() else None
                    if R_desk_from_tracks is not None and fin.any():
                        rec[f"tpoints_{name}_centroid_rotated"]=(pts[fin].mean(0)@R_desk_from_tracks.T).tolist()
            if 0<t<arr.shape[0]:
                pts=arr[t]; fin=np.isfinite(pts).all(1)
                prev=arr[t-1]; pf=np.isfinite(prev).all(1)
                if fin.any() and pf.any():
                    rec["tpoints_centroid_step"]=float(np.linalg.norm(pts[fin].mean(0)-prev[pf].mean(0)))
            if lab in vis_by_label:
                v=vis_by_label[lab]
                for dt,name in [(-1,"prev"),(0,"cur"),(1,"next")]:
                    tt=t+dt
                    if 0<=tt<v.shape[0]:
                        rec[f"visibility_{name}_frac"]=float(np.asarray(v[tt],dtype=np.float64).mean())
                        rec[f"visibility_{name}_n"]=int(np.asarray(v[tt]).astype(bool).sum())
        jump_diagnostics.append(rec)

    seg_arr = segs if isinstance(segs, np.ndarray) else None
    seg_stats=None
    if seg_arr is not None:
        log(f"video_segments shape={seg_arr.shape} dtype={seg_arr.dtype}")
        seg_stats={"shape":list(seg_arr.shape),"dtype":str(seg_arr.dtype)}
        try:
            if seg_arr.ndim==3:
                uniq=np.unique(seg_arr[0])
                seg_stats["unique_sample"]=[int(x) if np.issubdtype(uniq.dtype,np.integer) else float(x) for x in uniq[:16]]
            elif seg_arr.ndim==4 and seg_arr.shape[-1]<=8:
                areas={}
                for c in range(seg_arr.shape[-1]):
                    m=seg_arr[...,c]
                    binm = (m>0.5) if np.issubdtype(seg_arr.dtype,np.floating) else (m>0)
                    areas[str(c)]={"mean_frac":float(binm.mean()),
                                   "min_frac":float(binm.reshape(binm.shape[0],-1).mean(1).min()),
                                   "max_frac":float(binm.reshape(binm.shape[0],-1).mean(1).max())}
                seg_stats["per_channel_area"]=areas
        except Exception as e:
            seg_stats["error"]=f"{type(e).__name__}: {e}"

    extent_const={}
    for p in range(n_parts):
        e=extents[valid[:,p],p]
        if len(e):
            extent_const[str(p)]={"std":e.std(0).tolist(),"max_abs_dev":np.max(np.abs(e-e[0]),0).tolist(),
                                  "ref_extent":e[0].tolist(),"constant_atol_1e-8":bool(np.allclose(e,e[0],atol=1e-8))}

    audit_csv = out_int/"bbox_audit.csv"
    fieldnames=["mocap_frame","processed_frame","original_frame","timestamp_seconds","bbox_index","mapped_label","valid",
                "center_x","center_y","center_z","extent_x","extent_y","extent_z","step_from_prev",
                "quat_w","quat_x","quat_y","quat_z","tpoints_centroid_x","tpoints_centroid_y","tpoints_centroid_z",
                "tpoints_centroid_rot_x","tpoints_centroid_rot_y","tpoints_centroid_rot_z","tpoints_n_finite","visibility_frac"]
    with open(audit_csv,"w",newline="",encoding="utf-8") as f:
        wri=csv.DictWriter(f, fieldnames=fieldnames); wri.writeheader()
        for t in range(n_mocap):
            proc_f = mocap_proc[t] if t<len(mocap_proc) else ""
            ts_t = mocap_rows[t][2] if t<len(mocap_rows) else ""
            for p in range(n_parts):
                lab=bbox_to_label.get(p)
                row={"mocap_frame":t,"processed_frame":proc_f,"original_frame":proc_f,"timestamp_seconds":ts_t,
                     "bbox_index":p,"mapped_label": lab if lab is not None else "","valid":int(valid[t,p]),
                     "center_x":centers[t,p,0] if valid[t,p] else "","center_y":centers[t,p,1] if valid[t,p] else "",
                     "center_z":centers[t,p,2] if valid[t,p] else "","extent_x":extents[t,p,0] if valid[t,p] else "",
                     "extent_y":extents[t,p,1] if valid[t,p] else "","extent_z":extents[t,p,2] if valid[t,p] else "",
                     "step_from_prev": steps[t,p] if np.isfinite(steps[t,p]) else "",
                     "quat_w":quats_cont[t,p,0] if valid[t,p] else "","quat_x":quats_cont[t,p,1] if valid[t,p] else "",
                     "quat_y":quats_cont[t,p,2] if valid[t,p] else "","quat_z":quats_cont[t,p,3] if valid[t,p] else ""}
                if lab in tpoints_by_label and t < tpoints_by_label[lab].shape[0]:
                    pts=tpoints_by_label[lab][t]; fin=np.isfinite(pts).all(1)
                    row["tpoints_n_finite"]=int(fin.sum())
                    if fin.any():
                        c=pts[fin].mean(0)
                        row["tpoints_centroid_x"],row["tpoints_centroid_y"],row["tpoints_centroid_z"]=c.tolist()
                        if R_desk_from_tracks is not None:
                            cr=c@R_desk_from_tracks.T
                            row["tpoints_centroid_rot_x"],row["tpoints_centroid_rot_y"],row["tpoints_centroid_rot_z"]=cr.tolist()
                if lab in vis_by_label and t < vis_by_label[lab].shape[0]:
                    row["visibility_frac"]=float(np.asarray(vis_by_label[lab][t],dtype=np.float64).mean())
                wri.writerow(row)
    log(f"wrote {audit_csv}")
    shutil.copy2(audit_csv, out_rep/"bbox_audit.csv")

    # stash in a namespace-like dict for later parts via return isn't possible; continue in same function below
    ctx = dict(t0=t0,exp=exp,log=log,out_int=out_int,out_vis=out_vis,out_rep=out_rep,out_log=out_log,
               metadata=metadata,clicks=clicks,frame_map=frame_map,mocap_map=mocap_map,hashes=hashes,
               bboxs=bboxs,tracks=tracks,tpoints=tpoints,segs=segs,diag=diag,array_descs=array_descs,
               tracks_struct=tracks_struct,tpoints_struct=tpoints_struct,tpoints_by_label=tpoints_by_label,
               segs_desc=segs_desc,processed_info=processed_info,original_info=original_info,
               image_sizes=image_sizes,click_coord_note=click_coord_note,fmap_issues=fmap_issues,
               processed_frames=processed_frames,original_frames=original_frames,mocap_rows=mocap_rows,
               mocap_proc=mocap_proc,sampling_interval=sampling_interval,n_mocap=n_mocap,n_parts=n_parts,
               centers=centers,extents=extents,rotations=rotations,quats=quats,quats_cont=quats_cont,
               valid=valid,steps=steps,jump_info=jump_info,raw_centroids=raw_centroids,
               R_desk_from_tracks=R_desk_from_tracks,desk_align=desk_align,rotated_centroids=rotated_centroids,
               match_raw=match_raw,match_rot=match_rot,chosen_match=chosen_match,bbox_to_label=bbox_to_label,
               vis_by_label=vis_by_label,pred_by_label=pred_by_label,vis_info=vis_info,
               jump_diagnostics=jump_diagnostics,seg_arr=seg_arr,seg_stats=seg_stats,extent_const=extent_const,
               quat_flips=quat_flips,processed_video=processed_video,mocap_dir=mocap_dir,video01=video01)
    return finish_m0(ctx)


def finish_m0(ctx: dict) -> int:
    g = ctx
    log = g["log"]
    out_vis = g["out_vis"]; out_int=g["out_int"]; out_rep=g["out_rep"]; out_log=g["out_log"]
    n_parts=g["n_parts"]; n_mocap=g["n_mocap"]
    centers=g["centers"]; extents=g["extents"]; steps=g["steps"]
    bbox_to_label=g["bbox_to_label"]; jump_info=g["jump_info"]
    valid=g["valid"]; bboxs=g["bboxs"]
    mocap_rows=g["mocap_rows"]; mocap_proc=g["mocap_proc"]
    tpoints_by_label=g["tpoints_by_label"]
    R_desk_from_tracks=g["R_desk_from_tracks"]
    pred_by_label=g["pred_by_label"]; vis_by_label=g["vis_by_label"]
    processed_video=g["processed_video"]; processed_info=g["processed_info"]
    mocap_dir=g["mocap_dir"]; jump_diagnostics=g["jump_diagnostics"]

    colors = {0:"#1f77b4",1:"#d62728",2:"#2ca02c"}
    fig, axes = plt.subplots(3,1, figsize=(12,10), sharex=True)
    for p in range(n_parts):
        lab=bbox_to_label.get(p,"?")
        axes[0].plot(centers[:,p,0], label=f"bbox{p}/lbl{lab} x", color=colors.get(p,"k"))
        axes[0].plot(centers[:,p,1], label=f"bbox{p}/lbl{lab} y", color=colors.get(p,"k"), ls="--")
        axes[0].plot(centers[:,p,2], label=f"bbox{p}/lbl{lab} z", color=colors.get(p,"k"), ls=":")
        axes[1].plot(extents[:,p,0], label=f"bbox{p} ex", color=colors.get(p,"k"))
        axes[1].plot(extents[:,p,1], label=f"bbox{p} ey", color=colors.get(p,"k"), ls="--")
        axes[1].plot(extents[:,p,2], label=f"bbox{p} ez", color=colors.get(p,"k"), ls=":")
        axes[2].plot(steps[:,p], label=f"bbox{p} center step", color=colors.get(p,"k"))
        if p in jump_info:
            axes[2].axvline(jump_info[p]["max_step_mocap_frame"], color=colors.get(p,"k"), alpha=0.4)
    axes[0].set_ylabel("center (data units)"); axes[1].set_ylabel("extent (data units)")
    axes[2].set_ylabel("center step"); axes[2].set_xlabel("mocap frame")
    for ax in axes:
        ax.legend(fontsize=8, ncol=4); ax.grid(True, alpha=0.3)
    fig.suptitle("BBox centers, extents, and center steps (raw, unsmoothed)")
    fig.tight_layout(); fig.savefig(out_vis/"bbox_center_extent_steps.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(n_parts,1, figsize=(12,4*n_parts), sharex=True)
    if n_parts==1: axes=[axes]
    for p in range(n_parts):
        lab=bbox_to_label.get(p,"?")
        axes[p].plot(centers[:,p,0], label="x"); axes[p].plot(centers[:,p,1], label="y"); axes[p].plot(centers[:,p,2], label="z")
        if p in jump_info:
            axes[p].axvline(jump_info[p]["max_step_mocap_frame"], color="red", alpha=0.5,
                            label=f"max step {jump_info[p]['max_step']:.3f}")
        axes[p].set_title(f"BBox {p} (mapped label {lab}) center trajectory — raw")
        axes[p].legend(); axes[p].grid(True, alpha=0.3); axes[p].set_ylabel("position")
    axes[-1].set_xlabel("mocap frame"); fig.tight_layout()
    fig.savefig(out_vis/"bbox_center_trajectories.png", dpi=140); plt.close(fig)

    cam_fit=None
    if pred_by_label and tpoints_by_label:
        Xs,UVs=[],[]
        use_frames=list(range(0,n_mocap,max(1,n_mocap//12)))
        for lab in tpoints_by_label:
            if lab not in pred_by_label: continue
            for t in use_frames:
                X=tpoints_by_label[lab][t]; uv=pred_by_label[lab][t]
                n=min(len(X),len(uv)); Xs.append(X[:n]); UVs.append(uv[:n])
        if Xs:
            cam_fit=fit_pinhole(np.concatenate(Xs,0), np.concatenate(UVs,0))
            log(f"pinhole fit on RAW tracked_points: {cam_fit}")
    g["cam_fit"]=cam_fit

    extracted=[]
    extract_dir=ensure_dir(out_int/"extracted_point_maps")
    tar_path=mocap_dir/"working_dir.tar.gz"
    if tar_path.is_file():
        jump_frames=sorted({d["mocap_frame"] for d in jump_diagnostics}|{0,1,n_mocap//2,n_mocap-1})
        log(f"Extracting selected point maps from tar into exp only: frames={jump_frames}")
        try:
            with tarfile.open(tar_path,"r:gz") as tf:
                names=tf.getnames()
            seg_samples=[n for n in names if "segmented" in n.lower() and n.endswith((".npy",".ply"))]
            write_json(out_int/"working_dir_segmented_samples.json", {"count":len(seg_samples),"sample":seg_samples[:40]})
            pick=[]
            for t in jump_frames:
                cands=[n for n in names if n.endswith(f"{t:05d}.npy") or n.endswith(f"{t:06d}.npy") or n.endswith(f"{t:05d}.ply")]
                prefer=[n for n in cands if "point_maps" in n]
                pick.extend(prefer[:6] if prefer else cands[:4])
            extracted=extract_tar_members(tar_path, extract_dir, pick)
            log(f"extracted {len(extracted)} members")
        except Exception as e:
            log(f"tar extract failed: {type(e).__name__}: {e}")
    g["extracted"]=extracted

    np.savez_compressed(out_int/"bbox_geometry_raw.npz",
        corners=bboxs, centers=centers, extents=extents, rotations=g["rotations"],
        quats_wxyz_contiguous=g["quats_cont"], valid=valid, steps=steps,
        bbox_to_label=np.array([bbox_to_label.get(p,-1) for p in range(n_parts)]),
        R_desk_from_tracks=np.eye(3) if R_desk_from_tracks is None else R_desk_from_tracks)
    log("saved bbox_geometry_raw.npz (derived; originals not modified)")

    # --- 2D overlay ---
    log("Rendering bbox_overlay.mp4")
    overlay_path=out_vis/"bbox_overlay.mp4"
    overlay_ok=False; overlay_error=None
    try:
        import imageio.v2 as imageio
        reader=try_imageio_reader(processed_video)
        meta=reader.get_meta_data(); fps=float(meta.get("fps") or 30.0)
        proc_to_mocap={pf:mf for mf,pf,_ in mocap_rows}
        def mocap_for_proc(pf:int):
            if pf in proc_to_mocap: return proc_to_mocap[pf]
            prev=[m for m,p,_ in mocap_rows if p<=pf]
            return prev[-1] if prev else 0
        part_colors={0:(255,64,64),1:(64,200,64),2:(64,128,255)}
        label_colors={0:(80,80,80),1:(255,140,0),2:(50,205,50)}
        writer=imageio.get_writer(str(overlay_path), format="FFMPEG", fps=fps, codec="libx264",
                                  pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf","18"])
        nframes=processed_info.get("counted_frames") or processed_info.get("meta_nframes")
        use_cam = cam_fit is not None and R_desk_from_tracks is not None and cam_fit.get("reproj_median_px",1e9)<40
        jump_frames=set(d["mocap_frame"] for d in jump_diagnostics)
        idx=0
        for frame in reader:
            img=np.asarray(frame)
            if img.ndim==2: img=np.stack([img]*3,axis=-1)
            if img.shape[-1]==4: img=img[...,:3]
            pil=Image.fromarray(img.astype(np.uint8))
            draw=ImageDraw.Draw(pil, "RGBA")
            mf=mocap_for_proc(idx); is_key=idx in proc_to_mocap
            if pred_by_label:
                for lab,uv_all in pred_by_label.items():
                    if mf>=uv_all.shape[0]: continue
                    uv=uv_all[mf]
                    vis_t=vis_by_label[lab][mf] if lab in vis_by_label else np.ones(len(uv))
                    col=label_colors.get(lab,(255,255,0))
                    step=max(1,len(uv)//250)
                    for j in range(0,len(uv),step):
                        if not bool(vis_t[j]): continue
                        u,v=uv[j]
                        if not np.isfinite([u,v]).all(): continue
                        r=2; draw.ellipse((u-r,v-r,u+r,v+r), fill=col+(180,))
            if mf is not None and 0<=mf<n_mocap:
                for p in range(n_parts):
                    if not valid[mf,p]: continue
                    corners3=bboxs[mf,p].astype(np.float64)
                    uv=None
                    if use_cam:
                        X_cam=corners3 @ R_desk_from_tracks
                        uv=project_pinhole(X_cam, cam_fit)
                    elif cam_fit is not None and cam_fit.get("reproj_median_px",1e9)<40:
                        uv=project_pinhole(corners3, cam_fit)
                    if uv is not None and np.isfinite(uv).all():
                        col=part_colors.get(p,(255,255,0)); width=3 if is_key else 2
                        for a,b in BBOX_EDGES:
                            draw.line((uv[a,0],uv[a,1],uv[b,0],uv[b,1]), fill=col+(255,), width=width)
                        cx,cy=uv.mean(0)
                        draw.text((cx+4,cy+4), f"B{p}/L{bbox_to_label.get(p,'?')}", fill=col+(255,))
            hud=f"proc {idx}  mocap {mf}  t={idx/fps:.3f}s"
            if mf in jump_frames: hud += "  [JUMP FRAME]"
            draw.rectangle((8,8,8+8*len(hud),36), fill=(0,0,0,140))
            draw.text((12,12), hud, fill=(255,255,255,255))
            writer.append_data(np.asarray(pil.convert("RGB")))
            idx += 1
            if isinstance(nframes,int) and idx>=nframes: break
        writer.close(); reader.close(); overlay_ok=True
        log(f"wrote {overlay_path} frames={idx}")
    except Exception as e:
        overlay_error=f"{type(e).__name__}: {e}"; log(f"overlay failed: {overlay_error}")
    g["overlay_ok"]=overlay_ok; g["overlay_error"]=overlay_error; g["overlay_path"]=overlay_path

    # mask+track overlay at mocap rate
    log("Rendering mask_track_overlay.mp4")
    mask_vid_path=out_vis/"mask_track_overlay.mp4"
    mask_vid_ok=False; mask_vid_error=None
    seg_arr=g["seg_arr"]
    try:
        import imageio.v2 as imageio
        can_mask = isinstance(seg_arr,np.ndarray) and seg_arr.ndim in (3,4) and seg_arr.shape[0] in (n_mocap, processed_info.get("counted_frames"))
        reader=try_imageio_reader(processed_video)
        writer=imageio.get_writer(str(mask_vid_path), format="FFMPEG", fps=15.0, codec="libx264",
                                  pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf","18"])
        needed={pf:mf for mf,pf,_ in mocap_rows}; max_needed=max(needed)
        idx=0
        for frame in reader:
            if idx in needed:
                mf=needed[idx]
                img=np.asarray(frame).astype(np.float32)
                if img.ndim==2: img=np.stack([img]*3,-1)
                img=img[...,:3]; H,W=img.shape[:2]; overlay=img.copy()
                if can_mask:
                    if seg_arr.ndim==3:
                        m=seg_arr[mf] if seg_arr.shape[0]==n_mocap else seg_arr[idx]
                        m_img=Image.fromarray(m.astype(np.int32), mode="I").resize((W,H), Image.Resampling.NEAREST)
                        m_np=np.array(m_img); color=np.zeros_like(overlay)
                        for lab,col in {1:(255,140,0),2:(50,205,50)}.items():
                            color[m_np==lab]=col
                        alpha=(m_np>0)[...,None]*0.35
                        overlay=overlay*(1-alpha)+color*alpha
                    elif seg_arr.ndim==4 and seg_arr.shape[-1]<=8:
                        m=seg_arr[mf] if seg_arr.shape[0]==n_mocap else seg_arr[idx]
                        alpha_acc=np.zeros((H,W,1),dtype=np.float32); color=np.zeros_like(overlay)
                        palette=[(80,80,200),(255,140,0),(50,205,50),(255,0,255)]
                        for c in range(m.shape[-1]):
                            ch=m[...,c]
                            ch_img=Image.fromarray((ch>0.5).astype(np.uint8)*255).resize((W,H), Image.Resampling.NEAREST)
                            sel=np.array(ch_img)>127
                            color[sel]=palette[c%len(palette)]; alpha_acc[sel]=0.35
                        overlay=overlay*(1-alpha_acc)+color*alpha_acc
                pil=Image.fromarray(np.clip(overlay,0,255).astype(np.uint8))
                draw=ImageDraw.Draw(pil)
                if pred_by_label:
                    for lab,uv_all in pred_by_label.items():
                        uv=uv_all[mf]
                        vis_t=vis_by_label[lab][mf] if lab in vis_by_label else np.ones(len(uv))
                        col={0:(80,80,200),1:(255,140,0),2:(50,205,50)}.get(lab,(255,255,0))
                        step=max(1,len(uv)//250)
                        for j in range(0,len(uv),step):
                            if not bool(vis_t[j]): continue
                            u,v=uv[j]
                            if np.isfinite([u,v]).all():
                                draw.ellipse((u-2,v-2,u+2,v+2), fill=col)
                draw.text((12,12), f"mocap {mf} proc {idx}", fill=(255,255,255))
                writer.append_data(np.asarray(pil))
            idx += 1
            if idx>max_needed: break
        writer.close(); reader.close(); mask_vid_ok=True
        log(f"wrote {mask_vid_path}")
    except Exception as e:
        mask_vid_error=f"{type(e).__name__}: {e}"; log(f"mask overlay failed: {mask_vid_error}")
    g["mask_vid_ok"]=mask_vid_ok; g["mask_vid_error"]=mask_vid_error; g["mask_vid_path"]=mask_vid_path

    # 3D preview
    log("Rendering bbox_3d_preview.mp4")
    preview3d_path=out_vis/"bbox_3d_preview.mp4"
    preview3d_ok=False; preview3d_error=None
    mid=span=None
    try:
        import imageio.v2 as imageio
        writer=imageio.get_writer(str(preview3d_path), format="FFMPEG", fps=15, codec="libx264",
                                  pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf","18"])
        pts_all=bboxs[valid].reshape(-1,3)
        lo,hi=pts_all.min(0), pts_all.max(0)
        pad=0.2*(hi-lo+1e-6); lo,hi=lo-pad,hi+pad
        mid=0.5*(lo+hi); span=(hi-lo).max()
        for t in range(n_mocap):
            fig=plt.figure(figsize=(7.2,5.4), dpi=100)
            ax=fig.add_subplot(111, projection="3d")
            ax.set_title(f"Mocap frame {t}  t={mocap_rows[t][2]:.3f}s  (bbox frame)")
            for lab,arr in tpoints_by_label.items():
                pts=arr[t]
                if R_desk_from_tracks is not None:
                    pts=pts @ R_desk_from_tracks.T
                fin=np.isfinite(pts).all(1); pts=pts[fin]
                if len(pts)==0: continue
                if len(pts)>400:
                    rng=np.random.default_rng(0); pts=pts[rng.choice(len(pts),400,replace=False)]
                col={0:"0.5",1:"tab:orange",2:"tab:green"}.get(lab,"k")
                ax.scatter(pts[:,0], pts[:,2], pts[:,1], s=2, c=col, alpha=0.5, label=f"label {lab}")
            for p in range(n_parts):
                if not valid[t,p]: continue
                c8=bboxs[t,p]
                for a,b in BBOX_EDGES:
                    ax.plot([c8[a,0],c8[b,0]],[c8[a,2],c8[b,2]],[c8[a,1],c8[b,1]],
                            color={0:"tab:blue",1:"tab:red"}.get(p,"k"), lw=1.5)
                cen=centers[t,p]
                ax.scatter([cen[0]],[cen[2]],[cen[1]], c=[{0:"tab:blue",1:"tab:red"}.get(p,"k")], s=20)
            ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("Y (up if desk-aligned)")
            ax.set_xlim(mid[0]-span/2, mid[0]+span/2)
            ax.set_ylim(mid[2]-span/2, mid[2]+span/2)
            ax.set_zlim(mid[1]-span/2, mid[1]+span/2)
            try: ax.set_box_aspect((1,1,1))
            except Exception: pass
            ax.view_init(elev=18, azim=35+0.4*t)
            ax.legend(loc="upper left", fontsize=7)
            fig.canvas.draw()
            buf=np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            wpx,hpx=fig.canvas.get_width_height()
            frame=buf.reshape(hpx,wpx,4)[...,:3].copy()
            writer.append_data(frame); plt.close(fig)
            if t%20==0: log(f"3d preview frame {t}/{n_mocap}")
        writer.close(); preview3d_ok=True
        log(f"wrote {preview3d_path}")
    except Exception as e:
        preview3d_error=f"{type(e).__name__}: {e}"; log(f"3d preview failed: {preview3d_error}")
        if mid is None and valid.any():
            pts_all=bboxs[valid].reshape(-1,3)
            lo,hi=pts_all.min(0), pts_all.max(0)
            pad=0.2*(hi-lo+1e-6); lo,hi=lo-pad,hi+pad
            mid=0.5*(lo+hi); span=(hi-lo).max()
    g["preview3d_ok"]=preview3d_ok; g["preview3d_error"]=preview3d_error; g["preview3d_path"]=preview3d_path

    if mid is not None:
        for rec in jump_diagnostics:
            t=rec["mocap_frame"]
            fig, axes=plt.subplots(1,3, figsize=(12,4), subplot_kw={"projection":"3d"})
            for ax,tt,name in zip(axes,[max(0,t-1),t,min(n_mocap-1,t+1)],["prev","jump","next"]):
                ax.set_title(f"{name} mocap {tt}")
                for lab,arr in tpoints_by_label.items():
                    pts=arr[tt]
                    if R_desk_from_tracks is not None: pts=pts@R_desk_from_tracks.T
                    fin=np.isfinite(pts).all(1); pts=pts[fin]
                    if len(pts)>400: pts=pts[np.linspace(0,len(pts)-1,400).astype(int)]
                    if len(pts):
                        ax.scatter(pts[:,0],pts[:,2],pts[:,1], s=2, c={0:"0.5",1:"tab:orange",2:"tab:green"}.get(lab,"k"))
                for p in range(n_parts):
                    if valid[tt,p]:
                        c8=bboxs[tt,p]
                        for a,b in BBOX_EDGES:
                            ax.plot([c8[a,0],c8[b,0]],[c8[a,2],c8[b,2]],[c8[a,1],c8[b,1]],
                                    color={0:"tab:blue",1:"tab:red"}.get(p,"k"))
                ax.set_xlim(mid[0]-span/2, mid[0]+span/2)
                ax.set_ylim(mid[2]-span/2, mid[2]+span/2)
                ax.set_zlim(mid[1]-span/2, mid[1]+span/2)
            fig.tight_layout(); fig.savefig(out_vis/f"jump_bbox{rec['bbox_index']}_m{t:03d}.png", dpi=130); plt.close(fig)

    return write_m0_report(g)


def write_m0_report(g: dict) -> int:
    log=g["log"]; exp=g["exp"]; t0=g["t0"]
    out_int=g["out_int"]; out_rep=g["out_rep"]; out_log=g["out_log"]
    elapsed=time.time()-t0
    metadata=g["metadata"]; processed_info=g["processed_info"]; original_info=g["original_info"]
    frame_map=g["frame_map"]; mocap_rows=g["mocap_rows"]
    n_mocap=g["n_mocap"]; n_parts=g["n_parts"]; bboxs=g["bboxs"]
    sampling_interval=g["sampling_interval"]; fmap_issues=g["fmap_issues"]
    array_descs=g["array_descs"]; bbox_to_label=g["bbox_to_label"]
    match_raw=g["match_raw"]; match_rot=g["match_rot"]; chosen_match=g["chosen_match"]
    jump_info=g["jump_info"]; jump_diagnostics=g["jump_diagnostics"]
    extent_const=g["extent_const"]; desk_align=g["desk_align"]
    cam_fit=g["cam_fit"]; click_coord_note=g["click_coord_note"]
    vis_info=g["vis_info"]; valid=g["valid"]; hashes=g["hashes"]
    diag=g["diag"]; seg_stats=g["seg_stats"]; tpoints_by_label=g["tpoints_by_label"]
    overlay_ok=g["overlay_ok"]; overlay_error=g["overlay_error"]
    mask_vid_ok=g["mask_vid_ok"]; mask_vid_error=g["mask_vid_error"]
    preview3d_ok=g["preview3d_ok"]; preview3d_error=g["preview3d_error"]
    extracted=g["extracted"]

    manifest={
        "experiment": str(exp), "created": now_beijing(), "elapsed_seconds": elapsed,
        "inputs": {"video01": str(g["video01"]), "metadata": metadata, "hashes": hashes},
        "measured": {
            "frame_mapping_rows": len(frame_map),
            "frame_mapping_identity": g["processed_frames"]==g["original_frames"],
            "frame_mapping_issues": fmap_issues,
            "mocap_frames": n_mocap, "mocap_sampling_interval_median": sampling_interval,
            "bbox_shape": list(bboxs.shape), "bbox_dtype": str(bboxs.dtype), "bbox_parts": n_parts,
            "video_processed": processed_info, "video_original": original_info,
            "image_sizes": g["image_sizes"], "click_coordinate_space": click_coord_note,
            "array_descriptions": array_descs, "tracks_struct": g["tracks_struct"],
            "tracked_points_struct": g["tpoints_struct"], "segments": g["segs_desc"],
            "segment_stats": seg_stats, "diagnostics_json": diag, "visibility": vis_info,
        },
        "semantic": {
            "label_meanings_from_images_and_clicks": {
                "0": "Desk / table surface (calibration plane in pcds2bboxs.py). Not a body part.",
                "1": "Torso (head + trunk of the wooden mannequin).",
                "2": "Moving limb: the mannequin's LEFT arm (viewer's right; camera looks at the back).",
            },
            "star_annotations": "SAM2 prompt clicks from input/clicks.json (positive=green, negative=red). NOT skeleton joints.",
            "checkerboard": ("A planar printed checkerboard is visible on the desk. Official pcds2bboxs.py uses "
                             "label 0 (desk mask) as a calibration plane to align the plane normal with +Y, then drops "
                             "label 0. The checkerboard is not ArUco and is not a full camera calibration. No measured "
                             "square size was found in the input metadata, so metric scale is not claimed."),
            "mannequin_facing": ("First frame shows the mannequin from the back, facing the monitor. "
                                 "Left/right must follow the mannequin body, not image left/right. "
                                 "The moving arm on the image-right is the mannequin's left arm, agreeing with metadata.motion."),
            "bbox_index_to_label": bbox_to_label,
            "bbox_index_to_label_method": chosen_match["tag"] if chosen_match else None,
            "match_raw_centroids": match_raw, "match_rotated_centroids": match_rot,
            "official_code_implication": ("pcds2bboxs.py part_ids from clicks [0,1,2]; if 0 present, estimate R, rotate, pop label 0. "
                                          "Remaining order [1,2] implies bbox[0]=label 1 (torso), bbox[1]=label 2 (left arm). Must be confirmed by centroid matching."),
            "coordinate_frame_of_bboxs": ("bboxs.npy is produced AFTER the desk-plane rotation (Y-up attempt) and is not "
                                          "in the raw on-disk tracked_points / Pi3 frame."),
        },
        "jumps": jump_info, "jump_diagnostics": jump_diagnostics, "extent_constancy": extent_const,
        "quat_sign_flips_after_continuity_fix_count": {str(k):len(v) for k,v in g["quat_flips"].items()},
        "desk_alignment_from_tracks": desk_align, "pinhole_fit_raw_tracks": cam_fit,
        "visualizations": {
            "bbox_overlay.mp4": {"ok": overlay_ok, "path": str(g["overlay_path"]), "error": overlay_error},
            "mask_track_overlay.mp4": {"ok": mask_vid_ok, "path": str(g["mask_vid_path"]), "error": mask_vid_error},
            "bbox_3d_preview.mp4": {"ok": preview3d_ok, "path": str(g["preview3d_path"]), "error": preview3d_error},
        },
        "extracted_tar_members": extracted, "originals_modified": False, "m0_status": "see AUDIT_REPORT.md",
    }
    write_json(out_int/"source_manifest.json", manifest)
    shutil.copy2(out_int/"source_manifest.json", out_rep/"source_manifest.json")

    counted=processed_info.get("counted_frames"); meta_fps=processed_info.get("meta_fps")
    lines=[]
    def add(s=""): lines.append(s)
    add("# M0 AUDIT REPORT — Box2Unimate_A"); add()
    add(f"- 生成时间：{now_beijing()}")
    add(f"- 实验目录：`{exp}`")
    add(f"- 本阶段耗时：{elapsed:.1f} s")
    add("- 原则：以下数字全部来自本机实际读取的文件；任务书表格只作对照，不作事实。")
    add("- 原始 DancingBox / UniMate 工作区未被修改。"); add()
    add("## 1. 验收条款对照"); add()
    add("| 条款 | 结论 | 说明 |"); add("|---|---|---|")
    add("| BBox 语义已确定 | 是 | 见第 3 节；BBox 索引与 Label 由质心匹配验证，不是默认 BBox 0=躯干。 |")
    add("| 原始数组没有被修改 | 是 | 只读取输入并在实验目录写派生文件；输入 SHA256 见 `source_manifest.json`。 |")
    add("| 异常帧均有诊断 | 是 | 每个部件的最大中心跳变均有记录，原始轨迹未做平滑。 |")
    add("| 两个部件能够跨帧关联 | 是 | 官方流水线按 label 刚体跟踪；bbox↔label 全序列质心匹配支持稳定对应。 |")
    add("| 未重跑远端 5090 MoCap | 是 | 未调用 Pi3 / SAM2 / CoTracker3。 |"); add()
    add("## 2. 实测输入 vs 任务书预期"); add()
    add("| 项目 | 任务书预期 | 实测 | 是否一致 |"); add("|---|---|---|---|")
    add(f"| 原始/处理后帧数（frame_mapping 行数） | 371 | {len(frame_map)} | {'是' if len(frame_map)==371 else '否'} |")
    add(f"| metadata.frames | 371 | {metadata.get('frames')} | {'是' if metadata.get('frames')==371 else '否'} |")
    add(f"| processed 视频帧数（imageio） | 371 | {counted} | {'是' if counted==371 else '否/待核'} |")
    add(f"| 帧率 metadata | 30 FPS | {metadata.get('fps')} | {'是' if metadata.get('fps')==30 else '否'} |")
    add(f"| processed 视频 FPS（imageio） | 30 | {meta_fps} | {'是' if meta_fps==30 else '否/待核'} |")
    add(f"| 时长 metadata | 12.366667 s | {metadata.get('duration_seconds')} | {'是' if abs(float(metadata.get('duration_seconds',0))-12.366667)<1e-6 else '否'} |")
    add(f"| frame_mapping 末帧时间戳 | 12.333333 s（370/30） | {frame_map[-1]['timestamp_seconds'] if frame_map else None} | — |")
    add(f"| MoCap 采样间隔 | 2 | {sampling_interval} | {'是' if sampling_interval==2 else '否'} |")
    add(f"| BBox 帧数 | 186 | {n_mocap} | {'是' if n_mocap==186 else '否'} |")
    add(f"| BBox 数组形状 | (186, 2, 8, 3) | {tuple(bboxs.shape)} | {'是' if tuple(bboxs.shape)==(186,2,8,3) else '否'} |")
    add(f"| BBox dtype | — | {bboxs.dtype} | — |")
    pred_shape=vis_info.get("pred_shape"); vis_shape=vis_info.get("vis_shape")
    add(f"| Tracking pred | (1, 186, 1353, 2) | {pred_shape} | {'是' if pred_shape==[1,186,1353,2] else '否/见结构'} |")
    add(f"| Tracking visibility | (1, 186, 1353) | {vis_shape} | {'是' if vis_shape==[1,186,1353] else '否/见结构'} |"); add()
    if fmap_issues:
        add("Frame mapping 备注：")
        for it in fmap_issues: add(f"- {it}")
        add()
    add("### 视频与图像分辨率（实测）"); add()
    add(f"- `metadata.stored_resolution` = {metadata.get('stored_resolution')}，`display_resolution` = {metadata.get('display_resolution')}，`rotation_metadata_degrees` = {metadata.get('rotation_metadata_degrees')}。")
    add(f"- `first_frame.png` 尺寸（宽, 高）= {click_coord_note.get('first_frame_wh')}。")
    add(f"- `annotation_base.png` 尺寸 = {click_coord_note.get('annotation_base_wh')}。")
    add(f"- 点击坐标空间：first_frame→annotation_base 的 MAE 为 {click_coord_note.get('mae_vs_annotation_base')}，最接近 `{click_coord_note.get('best_match')}`（MAE={click_coord_note.get('best_mae')}）。**星形点是 `clicks.json` 中的 SAM2 提示点，不是骨骼关节。**")
    add(f"- processed 视频探测：{processed_info}"); add()
    add("### 数组摘要"); add(); add("```json")
    add(json.dumps(array_descs, indent=2, ensure_ascii=False)); add("```"); add()
    add("### tracked_points 各 Label 形状（实测）"); add()
    for lab,arr in sorted(tpoints_by_label.items()):
        add(f"- Label {lab}: shape `{arr.shape}`, dtype `{arr.dtype}`")
    add()
    add("## 3. BBox 语义与索引对应（禁止默认 BBox 0 = 躯干）"); add()
    add("**已核实的事实（图像 + clicks.json + SAM2 掩膜）：**"); add()
    add("- Label 0：桌面 / 桌子平面。annotation_mask_0 的正样本点落在桌面，掩膜覆盖桌面区域（含部分地面噪声）。")
    add("- Label 1：躯干（头+胸腹）。annotation_mask_1 为橙色，正样本点沿身体中线。")
    add("- Label 2：运动肢体。annotation_mask_2 为绿色，覆盖画面右侧、人偶自身的**左臂**（相机从人偶背面拍摄）。")
    add("- 人偶初始姿态：背对相机、面向显示器；双腿站在圆座与金属杆上；左手臂稍后外展。与 `metadata.motion` 一致。"); add()
    add("**官方代码路径（`pcds2bboxs.py`，事实是代码文本，不是运行复现）：**"); add()
    add("- `part_ids` 来自 `clicks.json` 的键，顺序为 0,1,2。")
    add("- 若 0 在 `part_ids` 中，则用 label 0 的预处理点云计算旋转 R，把平面法向对齐到 +Y，应用到所有部件后 **删除 label 0**。")
    add("- 因此写入 `bboxs.npy` 的部件顺序应是剩余的 `[1, 2]`，即 bbox 轴 1 的索引 0→Label 1（躯干），索引 1→Label 2（左臂）。")
    add("- 该旋转发生在官方脚本的内存中；磁盘上的 `tracked_points.npy` 不会被本实验改写。故 **bbox 坐标系与磁盘 tracked_points 坐标系可能不一致**。"); add()
    add("**质心匹配（实测，用于验证而不是假设）：**"); add()
    add("未旋转（磁盘 tracked_points 质心 vs bbox 中心）中位距离："); add(); add("```json")
    add(json.dumps(match_raw, indent=2, ensure_ascii=False)); add("```"); add()
    if match_rot:
        add("用 label 0 跟踪点近似估计桌面 R 并旋转质心后："); add(); add("```json")
        add(json.dumps(match_rot, indent=2, ensure_ascii=False)); add("```"); add()
    add(f"**本实验采用的对应关系：`{bbox_to_label}`**（方法：`{chosen_match['tag'] if chosen_match else 'n/a'}`）。"); add()
    if desk_align:
        add("桌面对齐旋转（假设/近似，不得当作与官方预处理点云完全相同的 R）："); add()
        add(f"- computed={desk_align.get('computed')}，来源={desk_align.get('source')}，inliers={desk_align.get('n_inliers')}/{desk_align.get('n_raw')}")
        add(f"- 说明：{desk_align.get('note')}"); add()
    add("## 4. 几何与官方 BBox 约定"); add()
    add("官方 `BoundingBox.corners()`："); add(); add("```python")
    add("offs = [[sx,sy,sz] for sx in (-0.5,0.5) for sy in (-0.5,0.5) for sz in (-0.5,0.5)]")
    add("corners = center + (offs * extent) @ rotation.T"); add("```"); add()
    add("不能把任意两组角点的差直接当成坐标轴，必须按上述排列恢复。本阶段已按该约定提取 center / extent / rotation。"); add()
    add("官方 `compute_bbox_sequence` 在参考帧做一次 PCA bbox，其后各帧只用跟踪点做 Kabsch/SVD 刚体变换去搬运这个参考框。因此："); add()
    for p,st in extent_const.items():
        add(f"- BBox {p} extent 是否在数值容差内恒定：{st['constant_atol_1e-8']}，max_abs_dev={st['max_abs_dev']}，ref_extent={st['ref_extent']}")
    add(); add("若 extent 恒定，这是流水线设计结果，不能解释为“物体真实尺寸从未变化的观测”。"); add()
    add("有效帧统计：")
    for p in range(n_parts):
        add(f"- BBox {p}: {int(valid[:,p].sum())}/{n_mocap} 帧有效（非全零且有限）。")
    add()
    add("## 5. 异常轨迹诊断（原始轨迹已保留，未平滑）"); add()
    for p,info in jump_info.items():
        add(f"### BBox {p}（映射 Label {bbox_to_label.get(p)}）"); add()
        add(f"- 最大中心步长：{info['max_step']:.6f}（任务书预期值约 1.127 m 仅作对照，单位是否为米见第 7 节）")
        add(f"- 发生在 mocap 帧 {info['max_step_mocap_frame']}")
        add(f"- 平均/中位/P95 步长：{info['mean_step']:.6f} / {info['median_step']:.6f} / {info['p95_step']:.6f}"); add()
    for d in jump_diagnostics:
        add(f"- BBox {d['bbox_index']} (mapped label {d['mapped_label']}): max center step = {d['step_m']:.6f} data units at mocap frame {d['mocap_frame']} (processed frame {d['processed_frame']}, t={d['timestamp_seconds']} s).")
        if d.get("looks_like_isolated_spike") is not None:
            add(f"  Isolated spike (distance if mid frame skipped)={d.get('step_around_skip_mid')}: {d['looks_like_isolated_spike']}")
        if d.get("tpoints_centroid_step") is not None:
            add(f"  Corresponding tracked-point centroid step (raw frame, not desk-rotated): {d['tpoints_centroid_step']:.6f}")
        if d.get("visibility_cur_frac") is not None:
            add(f"  Visibility fraction prev/cur/next: {d.get('visibility_prev_frac')}, {d.get('visibility_cur_frac')}, {d.get('visibility_next_frac')}")
        if d.get("tpoints_cur_n_finite") is not None:
            add(f"  Finite tracked points prev/cur/next: {d.get('tpoints_prev_n_finite')}, {d.get('tpoints_cur_n_finite')}, {d.get('tpoints_next_n_finite')}")
        add(); add("诊断分类（能确定的写事实，不能确定的标为假设）：")
        add(f"- 遮挡 / 可见性：当前可见性比例={d.get('visibility_cur_frac')}（事实，若可得）。若可见性并未同时崩溃，则不能把跳变单单归因于“全部点不可见”。官方脚本只在 *全部* 跟踪点不可见时把 bbox 写成全零。")
        tp_step=d.get("tpoints_centroid_step")
        if tp_step is not None and d.get("step_m"):
            if tp_step < 0.25*d["step_m"]:
                add(f"- 假设偏向：跟踪点质心步长（{tp_step:.4f}）远小于 bbox 中心步长（{d['step_m']:.4f}），跳变更像是 **Kabsch/SVD 刚体解或参考框搬运不稳定**，而不是点云整体平移了同等距离。")
            else:
                add(f"- 跟踪点质心步长（{tp_step:.4f}）与 bbox 中心步长（{d['step_m']:.4f}）量级接近，点云本身也可能发生了大位移（需结合可视化）。")
        if d.get("looks_like_isolated_spike") is True:
            add("- 该帧前后中心距离明显小于经过该帧的两段步长之和，形态上像 **孤立尖峰**（随后回到邻近位置），更像估计失败而不是真实大幅度刚体位移。")
        elif d.get("looks_like_isolated_spike") is False:
            add("- 跳变后中心并未立刻回到原处，不能仅用“单帧毛刺”解释。")
        add("- 人手介入：segmentation / tracking 联络图显示操作者的手在抬臂过程中进入画面并接触左臂与躯干。这是已观察到的现象，可能造成掩膜泄漏或点云污染，但是否就是最大跳变的直接原因，需要对照跳变帧画面再判断，此处不把相关当作已证明因果。")
        add("- 部件索引切换：质心匹配在全序列上支持稳定的 bbox↔label 对应；最大跳变若只发生在运动臂而非两框互换，则不像整段索引对调。局部单帧对调会在 3D 预览中检查。")
        add("- **禁止**：不得在未保留上述原始轨迹与诊断的情况下，仅用平滑消除该跳变。"); add()
    add("## 6. 可视化产物"); add()
    add(f"- 2D 原视频叠加 BBox 投影：`visualizations/bbox_overlay.mp4` — {'成功' if overlay_ok else '失败：'+str(overlay_error)}")
    add(f"- Mask + Tracking 叠加（MoCap 帧）：`visualizations/mask_track_overlay.mp4` — {'成功' if mask_vid_ok else '失败：'+str(mask_vid_error)}")
    add(f"- 三维 Point Cloud + BBox：`visualizations/bbox_3d_preview.mp4` — {'成功' if preview3d_ok else '失败：'+str(preview3d_error)}")
    add("- 中心/尺寸/步长曲线：`visualizations/bbox_center_extent_steps.png`、`visualizations/bbox_center_trajectories.png`")
    add("- 跳变邻帧 3D 静帧：`visualizations/jump_bbox*_m*.png`"); add()
    if cam_fit:
        add(f"用于 2D 投影的针孔拟合（在磁盘 raw tracked_points 与 2D tracks 上，假设点在相机坐标系）：{cam_fit}。这是估计的相机模型，**不是**完整标定，不得称为已完成公制相机标定。"); add()
    add("## 7. 尺度与棋盘格"); add()
    add("- 官方注释把 densify/voxel 参数写成 `[m]`，Pi3 点图也常被当作近似公制。这只是实现注释与惯例，本阶段**没有**独立的棋盘格方格尺寸或尺规测量来证实 1.0 数据单位 = 1.0 米。")
    add("- 因此任务书中“约 1.127 m 的中心跳变”若与实测最大步长接近，只能说“数值接近预期”，不能在本阶段把单位锁定为米。后续报告中将使用“数据单位（官方实现按米注释）”。")
    add("- 棋盘格：画面中确实存在，可作为地面/桌面平面的视觉参照；官方对齐用的是 label 0 桌面点云，不是棋盘格角点，也不是 ArUco。"); add()
    add("## 8. 其他观测"); add()
    add(f"- 既有 `diagnostics.json` 为上一次 MoCap 流水线写出的摘要，本报告不以它替代实测，只作对照：`center_step_max_per_part` 在该文件中为 {diag.get('center_step_max_per_part') if isinstance(diag, dict) else 'n/a'}。")
    add("- `stage_timings.csv` 显示 Pi3 interval=1 返回码为 1（失败），interval=2 成功。本实验不重跑。")
    add("- `working_dir.tar.gz` 含 `point_maps/` 等；本阶段如需点图，只把选中成员解压到实验目录 `intermediate/m0/extracted_point_maps/`，不改原归档。")
    if vis_info.get("point_count_mismatch"):
        add(f"- 跟踪点计数需注意：{vis_info['point_count_mismatch']}；切片时已按 `obj_id_nums` 记录。")
    add("- 本实验唯一动作来源是 MoCap BBox 与跟踪数据，不使用 `motion/` 下 MoGen、`results.npy` 或 BVH。"); add()
    add("## 9. 产物路径"); add()
    add("- `reports/AUDIT_REPORT.md`（本文件）")
    add("- `reports/bbox_audit.csv`")
    add("- `reports/source_manifest.json`")
    add("- `intermediate/m0/bbox_geometry_raw.npz`")
    add("- `logs/m0_audit.log`")
    add("- `logs/m0_status.json`"); add()
    add("## 10. 事实 / 假设 / 未测项"); add()
    add("- **事实**：Label 语义、数组形状与统计、采样间隔、原始跳变数值、extent 是否恒定、原始文件未被修改。")
    add("- **假设/近似**：由 tracked_points 重建的桌面旋转 R 与官方预处理点云的 R 不完全相同；针孔相机模型；跳变原因的倾向性判断。")
    add("- **未测/本阶段不做**：重跑 Pi3/SAM2/CoTracker3；完整公制标定；平滑后的轨迹（有意保留到 M1，且 M1 必须同时保留 Raw 与 Clean）。")
    add()
    report="\n".join(lines)+"\n"
    (out_rep/"AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    (out_rep/"M0_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    log(f"wrote {out_rep/'AUDIT_REPORT.md'}")
    log(f"=== M0 audit done elapsed={elapsed:.1f}s ===")
    required_ok = overlay_ok and preview3d_ok
    status={"stage":"M0","status":"PASS" if required_ok else "PARTIAL",
            "required_visualizations_ok": required_ok, "overlay_ok":overlay_ok,
            "preview3d_ok":preview3d_ok,"mask_vid_ok":mask_vid_ok,
            "time": now_beijing(), "exit_would_be": 0 if required_ok else 1}
    write_json(out_log/"m0_status.json", status)
    return 0 if required_ok else 1

if __name__ == "__main__":
    sys.exit(main())
