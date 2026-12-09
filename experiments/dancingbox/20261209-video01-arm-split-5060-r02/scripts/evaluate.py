"""Evaluate SAM2 raw threshold and 8-connected largest-region masks separately."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from provenance import HERE, R01, SHARED, WORK, mapping

sys.path.insert(0, str(R01 / "scripts"))
from verify_mask_consistency import largest_cc

NEW = ("B_v03a", "B_v03b", "B_v03c")
KEY = (0, 19, 20, 27, 35, 36, 38, 39, 40, 42, 44, 53, 67)
COMPARE = (0, 27, 36, 39, 40, 44, 53, 67)
IDS = (2, 3)
MASK_TYPES = ("threshold", "largest_cc")
MAJOR = 0.25
CROP = (250, 38, 504, 282)
COLORS = ((68, 212, 120), (249, 89, 99), (255, 221, 64), (70, 220, 249))
AUDIT = HERE / "audit"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def label_visibility(timeline):
    rows = []
    for line in read_csv(HERE / "config/visibility_review.csv"):
        for f in range(int(line["mocap_start"]), int(line["mocap_end"])+1):
            rows.append({"mocap": f, "source": int(timeline[f]["processed_frame"]),
                         "original_frame": int(timeline[f]["original_frame"]),
                         "timestamp_seconds": timeline[f]["timestamp_seconds"],
                         "upper_visibility": line["upper_visibility"],
                         "forearm_visibility": line["forearm_visibility"],
                         "evidence": line["observation"]})
    assert [r["mocap"] for r in rows] == list(range(68))
    return rows


def load_old(work, obj_ids):
    stored = np.load(work / "video_segments.npy", allow_pickle=True).item()
    assert set(stored) == set(range(68))
    assert all(set(stored[f]) == set(obj_ids) for f in stored)
    arr = np.stack([[stored[f][o][0] for o in obj_ids] for f in range(68)])
    assert arr.shape == (68, len(obj_ids), 504, 504) and arr.dtype == bool
    return arr


def load_new(tag, attempt):
    with np.load(HERE / f"outputs/{tag}/{attempt}/threshold_masks.npz") as data:
        assert data["mocap"].tolist() == list(range(68))
        assert data["ids"].tolist() == [0, 1, 2, 3]
        arr = data["masks"]
    assert arr.shape == (68, 4, 504, 504) and arr.dtype == bool
    return arr


def cc_series(array):
    return np.stack([np.stack([largest_cc(mask) for mask in frame]) for frame in array])


def ratio(n, d):
    return round(n/d, 6) if d else None


def centroid(mask):
    y, x = np.nonzero(mask)
    return (float(x.mean()), float(y.mean())) if len(x) else (None, None)


def distance(p1, p2):
    return round(math.dist(p1, p2), 3) if None not in (*p1, *p2) else None


def interval_runs(frames):
    groups = []
    for f in frames:
        if not groups or f != groups[-1][-1]+1:
            groups.append([f])
        else:
            groups[-1].append(f)
    return [(group[0], group[-1]) for group in groups]


def verify_historical(cc):
    summary = {}
    for tag, work in WORK.items():
        masks = cc[tag]
        atoms = 0
        for f in range(68):
            point = np.load(SHARED / f"point_maps/{f:05d}.npy", allow_pickle=True).item()
            header = (work / f"point_maps_segmented/{f:06d}.ply").open("rb")
            with header:
                vertices = next(int(line.split()[2]) for line in header if line.startswith(b"element vertex "))
            assert vertices == int(masks[f].sum()), (tag, f, vertices)
            for obj, mask in enumerate(masks[f]):
                saved = np.load(work / f"point_maps_segmented/{f:06d}_{obj}.npy", allow_pickle=True).item()
                for key in ("world_points", "world_points_conf"):
                    assert np.array_equal(saved[key], point[key][0, 0][mask], equal_nan=True), (tag, f, obj, key)
                atoms += 1
        summary[tag] = {"ply_vertex_counts_matched": 68, "object_xyz_and_confidence_arrays_matched": atoms}
        print(f"{tag}: matched 68 PLY counts and {atoms} saved XYZ/confidence objects", flush=True)
    return summary


def frame_rows(tag, kind, masks, a_arm, both_lcc, visibility):
    rows = []
    prior = [(None, None)] * 2
    for f, (parts, ref, lcc, visible) in enumerate(zip(masks, a_arm, both_lcc, visibility, strict=True)):
        record = {"version": tag, "mask_type": kind, **{k: v for k,v in visible.items() if k != "evidence"},
                  "a_arm_area_px": int(ref.sum())}
        if tag == "A_v01":
            xy = centroid(parts[2])
            record.update(whole_arm_area_px=int(parts[2].sum()), whole_arm_lcc_px=int(lcc[2].sum()),
                          whole_arm_cx=xy[0], whole_arm_cy=xy[1], whole_arm_step_px=distance(prior[0], xy))
            prior[0] = xy
        else:
            upper, forearm = parts[2:4]
            overlap = int(np.count_nonzero(upper & forearm))
            for i, (name, mask, connected) in enumerate(zip(("upper", "forearm"), (upper, forearm), lcc[2:4])):
                area = int(mask.sum())
                center = centroid(mask)
                inside = int((mask & ref).sum())
                record.update({
                    f"{name}_area_px": area, f"{name}_lcc_area_px": int(connected.sum()),
                    f"{name}_cx": center[0], f"{name}_cy": center[1],
                    f"{name}_step_px": distance(prior[i], center),
                    f"{name}_outside_a_px": area-inside, f"{name}_outside_a_frac": ratio(area-inside, area),
                    f"{name}_a_coverage": ratio(inside, int(ref.sum())),
                })
                prior[i] = center
            up, fa = record["upper_area_px"], record["forearm_area_px"]
            smaller = ratio(overlap, min(up, fa))
            record.update(intersection_px=overlap, arm_iou=ratio(overlap, up+fa-overlap),
                          overlap_small_frac=smaller, major_overlap=smaller is not None and smaller >= MAJOR,
                          center_separation_px=distance(centroid(upper), centroid(forearm)),
                          union_outside_a_px=int(((upper | forearm) & ~ref).sum()))
        rows.append(record)
    return rows


def build_probe_rows(tag, kind, masks, probes, visible):
    measurements = defaultdict(list)
    for p in probes:
        frame, x, y = (int(p[k]) for k in ("mocap", "x", "y"))
        measurements[frame].append({**p, "mocap": frame, "version": tag, "mask_type": kind,
                                    "source": visible[frame]["source"],
                                    "id2": int(masks[frame, 2, y, x]), "id3": int(masks[frame, 3, y, x])})
    results = []
    for f, points in measurements.items():
        roles = {p["role"]: (p["id2"], p["id3"]) for p in points}
        upper, forearm = roles.get("upper"), roles.get("forearm")
        if upper is None or forearm is None:
            status = "UNSCORED"
        elif upper == (1, 0) and forearm == (0, 1):
            status = "SEPARATE"
        elif upper == (0, 1) and forearm == (1, 0):
            status = "SWAPPED"
        elif upper == (1, 1) or forearm == (1, 1):
            status = "SHARED_CORE"
        else:
            status = "MISSED_OR_WRONG_CORE"
        hand = any(roles.get("hand", (0, 0)))
        palm = any(roles.get("palm", (0, 0)))
        results.append({"version": tag, "mask_type": kind, "mocap": f, "source": visible[f]["source"],
                        "status": status, "hand_probe_hit": hand, "palm_probe_hit": palm,
                        "clean_sample": status == "SEPARATE" and not (hand or palm)})
    return [p for points in measurements.values() for p in points], results


def summarize(rows, probe_results):
    groups = defaultdict(list)
    summary = {}
    for row in rows:
        groups[(row["version"],row["mask_type"])].append(row)
    for (version, kind), all_rows in groups.items():
        if version == "A_v01":
            continue
        post = all_rows[40:]
        probes = [p for p in probe_results if p["version"] == version and p["mask_type"] == kind
                  and p["mocap"] >= 40 and p["status"] != "UNSCORED"]
        visible = [r for r in all_rows if r["forearm_visibility"] in ("VISIBLE", "PARTIAL")]
        stable = [r["mocap"] for r in post if r["forearm_area_px"] and r["upper_area_px"] and not r["major_overlap"]]
        sequences = interval_runs(stable)
        summary.setdefault(version, {})[kind] = {
            "forearm_empty": [r["mocap"] for r in all_rows if not r["forearm_area_px"]],
            "upper_empty": [r["mocap"] for r in all_rows if not r["upper_area_px"]],
            "forearm_empty_by_visibility": dict(Counter(r["forearm_visibility"] for r in all_rows if not r["forearm_area_px"])),
            "forearm_nonempty_when_occluded": [r["mocap"] for r in all_rows if r["forearm_visibility"] == "OCCLUDED" and r["forearm_area_px"]],
            "upper_visible_nonempty_n": sum(bool(r["upper_area_px"]) for r in all_rows),
            "forearm_visible_nonempty_n": sum(bool(r["forearm_area_px"]) for r in visible),
            "forearm_visible_n": len(visible),
            "major_overlap_all_n": sum(r["major_overlap"] for r in all_rows),
            "major_overlap_post_n": sum(r["major_overlap"] for r in post),
            "any_overlap_all_n": sum(r["intersection_px"] > 0 for r in all_rows),
            "peak_overlap_post_px": max(r["intersection_px"] for r in post),
            "peak_overlap_all_px": max(r["intersection_px"] for r in all_rows),
            "post_geometry_valid_n": len(stable), "post_n": len(post),
            "post_first_streak": sequences[0][1]-40+1 if sequences and sequences[0][0] == 40 else 0,
            "post_longest_streak": max((last-first+1 for first,last in sequences), default=0),
            "post_forearm_median_outside_a_frac": float(np.median([r["forearm_outside_a_frac"] for r in post if r["forearm_area_px"]]))
            if any(r["forearm_area_px"] for r in post) else None,
            "post_probe_separate_n": sum(p["status"] == "SEPARATE" for p in probes),
            "post_probe_clean_n": sum(p["clean_sample"] for p in probes),
            "post_probe_n": len(probes),
        }
    return summary


def failure_intervals(rows, timeline):
    output = []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["version"], row["mask_type"])].append(row)
    for (tag, kind), group in groups.items():
        if tag == "A_v01":
            continue
        checks = {
            "forearm_empty_occluded": lambda r: not r["forearm_area_px"] and r["forearm_visibility"] == "OCCLUDED",
            "forearm_empty_uncertain": lambda r: not r["forearm_area_px"] and r["forearm_visibility"] == "UNCERTAIN",
            "forearm_empty_visible": lambda r: not r["forearm_area_px"] and r["forearm_visibility"] in ("VISIBLE", "PARTIAL"),
            "forearm_nonempty_occluded": lambda r: r["forearm_area_px"] and r["forearm_visibility"] == "OCCLUDED",
            "major_overlap": lambda r: r["major_overlap"],
            "both_cover_majority_of_a": lambda r: r["upper_a_coverage"] >= 0.5 and r["forearm_a_coverage"] >= 0.5,
            "upper_outside_a_majority": lambda r: (r["upper_outside_a_frac"] or 0) >= 0.5,
            "forearm_outside_a_majority": lambda r: (r["forearm_outside_a_frac"] or 0) >= 0.5,
        }
        for event, matches in checks.items():
            for first, last in interval_runs(r["mocap"] for r in group if matches(r)):
                output.append({"version": tag, "mask_type": kind, "event": event, "mocap_start": first,
                               "mocap_end": last, "source_start": timeline[first]["processed_frame"],
                               "source_end": timeline[last]["processed_frame"], "frames": last-first+1})
    return output


def geometry(cc, attempt, timeline):
    geometry_rows = []
    clouds = {tag: [] for tag in NEW}
    for f in range(68):
        point = np.load(SHARED / f"point_maps/{f:05d}.npy", allow_pickle=True).item()
        xyz, conf = (point[key][0,0] for key in ("world_points", "world_points_conf"))
        valid = np.isfinite(xyz).all(axis=-1) & np.isfinite(conf)
        assert xyz.shape == (504,504,3) and conf.shape == (504,504)
        for tag in (*WORK.keys(), *NEW):
            upper = cc[tag][f, 2]
            forearm = cc[tag][f, 3] if tag != "A_v01" else np.zeros_like(upper)
            shared = int((upper & forearm & valid).sum())
            for obj in IDS if tag != "A_v01" else (2,):
                mask = cc[tag][f,obj]
                y, x = np.where(mask & valid)
                coords = xyz[y,x]
                axis = [None]*3
                spans = [None]*3
                med_conf = None
                if len(coords) >= 3:
                    centered = coords.astype(np.float64) - coords.mean(axis=0, dtype=np.float64)
                    _, s, basis = np.linalg.svd(centered, full_matrices=False)
                    axis = (s / np.sqrt(len(coords)-1)).tolist()
                    p = centered @ basis.T
                    spans = (np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0)).tolist()
                    med_conf = float(np.median(conf[y,x]))
                geometry_rows.append({"version": tag, "mocap": f, "source": timeline[f]["processed_frame"],
                                      "obj_id": obj, "pixels": int(mask.sum()), "finite_xyz_n": len(coords), "positive_conf_logit_n": int((conf[y,x] > 0).sum()),
                                      "unique_xyz_n": len(np.unique(coords,axis=0)), "shared_valid_xyz_n": shared,
                                      "exclusive_valid_xyz_n": len(coords)-shared, "confidence_logit_median": med_conf,
                                      **{f"pca{k+1}_std": v for k,v in enumerate(axis)},
                                      **{f"pca{k+1}_p05_p95_span": v for k,v in enumerate(spans)}})
                if tag in clouds:
                    clouds[tag].append((f,obj,coords,conf[y,x],np.column_stack((x,y)).astype(np.uint16)))
    for tag, frames in clouds.items():
        np.savez_compressed(HERE / f"outputs/{tag}/{attempt}/point_clouds_lcc.npz",
                            frame_obj=np.array([(f,obj) for f,obj,*_ in frames]),
                            offsets=np.r_[0,np.cumsum([len(xyz) for _,_,xyz,_,_ in frames])],
                            xyz=np.concatenate([xyz for _,_,xyz,_,_ in frames]),
                            confidence=np.concatenate([conf for _,_,_,conf,_ in frames]),
                            xy=np.concatenate([xy for _,_,_,_,xy in frames]))
    return geometry_rows


def polygon_checks(mask_sets, timeline):
    polygons = json.loads((HERE / "config/reference_polygons.json").read_text(encoding="utf-8"))
    rows = []
    for frame, by_role in polygons.items():
        f = int(frame)
        point = np.load(SHARED / f"point_maps/{f:05d}.npy", allow_pickle=True).item()
        valid = np.isfinite(point["world_points"][0,0]).all(axis=-1)
        conf = point["world_points_conf"][0,0]
        valid &= np.isfinite(conf)
        for role, coords in by_role.items():
            canvas = Image.new("1", (504,504))
            ImageDraw.Draw(canvas).polygon([tuple(xy) for xy in coords], fill=1)
            reference = np.asarray(canvas, dtype=bool)
            obj = 2 if role == "upper_outline" else 3
            for kind, sets in mask_sets.items():
                for tag, masks in sets.items():
                    if tag == "A_v01":
                        continue
                    mask = masks[f,obj]
                    in_ref = int((mask & reference).sum())
                    rows.append({"version": tag, "mask_type": kind, "mocap": f,
                                 "source": timeline[f]["processed_frame"], "reference": role,
                                 "reference_px": int(reference.sum()), "mask_px": int(mask.sum()),
                                 "intersection_px": in_ref, "reference_coverage": ratio(in_ref,int(reference.sum())),
                                 "iou": ratio(in_ref,int((mask | reference).sum())) if role.endswith("_outline") else None,
                                 "reference_overlap_valid_xyz_n": int((mask & reference & valid).sum())})
    return rows

def point_geometry_preview(path, attempt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(HERE / f"outputs/B_v03b/{attempt}/point_clouds_lcc.npz") as f:
        frame_obj, offsets, xyz, xy = (f[key] for key in ("frame_obj","offsets","xyz","xy"))
    frames = [0,40,47,53,67]
    figure, axes = plt.subplots(2,len(frames),figsize=(13,5),layout="constrained")
    for col, frame in enumerate(frames):
        for obj, color in zip(IDS,("#00a65c","#d52b45")):
            index, = np.flatnonzero((frame_obj[:,0] == frame) & (frame_obj[:,1] == obj))
            sl = slice(offsets[index],offsets[index+1])
            axes[0,col].scatter(xy[sl,0],xy[sl,1],s=1,c=color)
            axes[1,col].scatter(xyz[sl,0],xyz[sl,2],s=1,c=color)
        axes[0,col].invert_yaxis()
        axes[0,col].set_title(f"M{frame} / S{frame*2}")
        axes[0,col].set_xlabel("Pi3 image x (px)")
        axes[1,col].set_xlabel("Pi3 world x")
        for axis in axes[:,col]:
            axis.set_aspect("equal",adjustable="datalim")
            axis.tick_params(labelsize=7)
    axes[0,0].set_ylabel("Pi3 image y (px)")
    axes[1,0].set_ylabel("Pi3 world z")
    figure.suptitle("B_v03b: finite points inside each largest connected mask (ID2 green, ID3 red)")
    figure.savefig(path,dpi=160)
    plt.close(figure)

def tile(rgb, arm, forearm, reference, text, source_rgb=True):
    result = np.asarray(rgb, dtype=np.float32).copy() if source_rgb else np.full((*arm.shape,3), (21,27,35), dtype=np.float32)
    for mask, color in zip((arm & ~forearm, forearm & ~arm, arm & forearm), COLORS):
        result[mask] = result[mask]*0.38 + np.asarray(color)*0.62 if source_rgb else color
    if reference is not None:
        result[reference & ~ndimage.binary_erosion(reference)] = COLORS[-1]
    panel = Image.fromarray(result.astype(np.uint8)).crop(CROP)
    labeled = Image.new("RGB", (panel.width, panel.height+19), (21,27,35))
    labeled.paste(panel, (0,19))
    ImageDraw.Draw(labeled).text((4,3), text, fill=(230,237,245))
    return labeled


def sheet(rows, path):
    w,h = rows[0][0].size
    canvas = Image.new("RGB", (w*len(rows[0]), h*len(rows)), (21,27,35))
    for y, row in enumerate(rows):
        for x, panel in enumerate(row):
            canvas.paste(panel, (x*w, y*h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def draw_overlays(threshold, cc, timeline, probes, baseline_only):
    raw = [Image.open(SHARED / f"images_processed/{f:05d}.jpg").convert("RGB") for f in range(68)]
    for rep, masks in zip(MASK_TYPES, (threshold, cc)):
        for group in ("historical", "r02"):
            versions = tuple(WORK) if group == "historical" else NEW
            if group == "r02" and baseline_only:
                continue
            all_rows = []
            safe_rows = []
            for f in COMPARE:
                ref = masks["A_v01"][f,2]
                empty = np.zeros_like(ref)
                label = f"M{f:02} S{int(timeline[f]['processed_frame']):03}"
                row = [tile(raw[f], empty, empty, ref, f"{label} source + A boundary")]
                safe = []
                for tag in versions:
                    up = masks[tag][f,2]
                    fa = empty if tag == "A_v01" else masks[tag][f,3]
                    row.append(tile(raw[f],up,fa,ref if tag != "A_v01" else None,tag))
                    safe.append(tile(raw[f],up,fa,ref if tag != "A_v01" else None,f"{label} {tag}",False))
                all_rows.append(row)
                safe_rows.append(safe)
            local = "audit" if group == "historical" else "comparisons"
            sheet(all_rows,HERE/f"overlays/{local}/{group}_{rep}_rgb.png")
            sheet(safe_rows,HERE/f"overlays/{local}/{group}_{rep}_masks.png")
        for tag in masks:
            if tag == "A_v01" or (tag in WORK and rep == "largest_cc"):
                continue
            rows = []
            for f in range(68):
                label = f"{tag} M{f:02} S{int(timeline[f]['processed_frame']):03}"
                up, fa = masks[tag][f,2:4]
                panel = tile(raw[f],up,fa,masks["A_v01"][f,2],label)
                if tag in NEW:
                    directory = HERE / f"overlays/{tag}/frames/{rep}"
                    directory.mkdir(parents=True,exist_ok=True)
                    panel.save(directory/f"{f:05}.png")
                rows.append(panel)
            if rep == "threshold":
                for lower in range(0,68,20):
                    panels = rows[lower:lower+20]
                    sheet([panels[k:k+5] for k in range(0,len(panels),5)],
                          HERE / f"overlays/{tag if tag in NEW else 'audit'}/{tag}_{lower:02}_{min(lower+19,67):02}_rgb.png")
    for tag in NEW:
        if baseline_only:
            break
        config = json.loads((HERE/f"config/clicks_{tag}.json").read_text(encoding="utf-8"))
        anchors = []
        for anchor in config["anchors"]:
            f = anchor["mocap"]
            img = raw[f].copy()
            draw = ImageDraw.Draw(img)
            for obj in IDS:
                color = COLORS[obj-2]
                for x,y,pos in anchor["clicks"][str(obj)]:
                    if pos:
                        draw.ellipse((x-3,y-3,x+3,y+3), outline=color, width=2)
                    else:
                        draw.line((x-3,y-3,x+3,y+3),fill=color,width=1)
                        draw.line((x-3,y+3,x+3,y-3),fill=color,width=1)
            ref = threshold["A_v01"][f,2]
            anchors.append(tile(img,np.zeros_like(ref),np.zeros_like(ref),None,f"{tag} M{f} S{timeline[f]['processed_frame']} clicks"))
        sheet([anchors], HERE/f"overlays/{tag}/clicks_rgb.png")
    probe_frames = defaultdict(list)
    for p in probes:
        probe_frames[int(p["mocap"])].append(p)
    probe_panels = []
    for f, points in sorted(probe_frames.items()):
        img = raw[f].copy()
        draw = ImageDraw.Draw(img)
        for p in points:
            x,y = int(p["x"]), int(p["y"])
            color = dict(upper=COLORS[0],forearm=COLORS[1],hand=COLORS[2],palm=COLORS[3])[p["role"]]
            draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        empty = np.zeros_like(threshold["A_v01"][f,2])
        probe_panels.append(tile(img,empty,empty,None,f"M{f:02} / S{timeline[f]['processed_frame']} probes"))
    sheet([probe_panels[k:k+5] for k in range(0,len(probe_panels),5)], HERE/"overlays/audit/probes_rgb.png")


def plot_baselines(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
    for col, kind in enumerate(MASK_TYPES):
        for version in WORK:
            data = [r for r in rows if r["version"] == version and r["mask_type"] == kind]
            for ax, (field, ylabel) in zip(axes[:,col], (
                ("upper_area_px","Upper arm area (px)"), ("forearm_area_px","Forearm area (px)"),
                ("intersection_px","Two-mask intersection (px)"),
            )):
                if version == "A_v01" and field != "upper_area_px":
                    continue
                key = "whole_arm_area_px" if version == "A_v01" else field
                ax.plot([r["mocap"] for r in data],[r[key] for r in data],label=version)
                ax.set_ylabel(ylabel if field != "upper_area_px" else "Upper / A whole arm (px)")
                ax.axvspan(21,37,color="0.9",zorder=0)
                ax.axvline(40,color="0.3",linestyle=":",linewidth=0.6)
                ax.grid(alpha=.15)
        axes[0,col].set_title(kind.replace("_"," "))
        axes[-1,col].set_xlabel("MoCap sample")
    axes[0,0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(AUDIT/"baseline_comparison.png",dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--attempt", default="full")
    parser.add_argument("--geometry-only", action="store_true", help="Refresh Pi3 metrics and point exports from existing masks")
    args = parser.parse_args()
    timeline = mapping()
    visibility = label_visibility(timeline)
    probes = read_csv(HERE/"config/identity_probes.csv")
    threshold = {tag: load_old(work, [0,1,2] if tag == "A_v01" else [0,1,2,3]) for tag,work in WORK.items()}
    if not args.baseline_only:
        threshold.update({tag: load_new(tag,args.attempt) for tag in NEW})
    cc = {tag: cc_series(masks) for tag,masks in threshold.items()}
    if args.geometry_only:
        if args.baseline_only:
            parser.error("--geometry-only requires all three r02 outputs")
        write_csv(AUDIT/"geometry.csv",geometry(cc,args.attempt,timeline))
        write_csv(AUDIT/"polygon_checks.csv",polygon_checks(dict(zip(MASK_TYPES,(threshold,cc))),timeline))
        point_geometry_preview(AUDIT/"geometry_b_v03b.png",args.attempt)
        return
    rows, probe_rows, probe_results = [], [], []
    for version in threshold:
        print(f"Assess {version}", flush=True)
        for kind, sets in zip(MASK_TYPES,(threshold,cc)):
            rows.extend(frame_rows(version,kind,sets[version],sets["A_v01"][:,2],cc[version],visibility))
            if version != "A_v01":
                p, outcomes = build_probe_rows(version,kind,sets[version],probes,visibility)
                probe_rows.extend(p)
                probe_results.extend(outcomes)
        if version in NEW:
            output = HERE/f"outputs/{version}/{args.attempt}"
            np.savez_compressed(output/"largest_cc_masks.npz", mocap=np.arange(68), ids=np.arange(4), masks=cc[version])
    base_rows = [r for r in rows if r["version"] in WORK]
    write_csv(AUDIT/"visibility_annotations.csv",visibility)
    write_csv(AUDIT/"baseline_metrics.csv",base_rows)
    write_csv(AUDIT/"failure_intervals.csv",failure_intervals(rows,timeline))
    write_csv(AUDIT/"keyframe_probe_pixels.csv",probe_rows)
    write_csv(AUDIT/"keyframe_checks.csv",probe_results)
    write_csv(AUDIT/"polygon_checks.csv",polygon_checks(dict(zip(MASK_TYPES,(threshold,cc))),timeline))
    write_json(AUDIT/"summary.json",summarize(rows,probe_results))
    plot_baselines(base_rows)
    draw_overlays(threshold,cc,timeline,probes,args.baseline_only)
    if not args.baseline_only:
        write_csv(AUDIT/"frame_metrics.csv",[r for r in rows if r["version"] != "A_v01"])
        write_csv(AUDIT/"geometry.csv",geometry(cc,args.attempt,timeline))
        point_geometry_preview(AUDIT/"geometry_b_v03b.png",args.attempt)
        anchor_control = np.load(HERE/f"outputs/B_v03a/{args.attempt}/anchor_before.npz")
        assert np.array_equal(threshold["B_v03b"][:40],threshold["B_v01"][:40])
        assert np.array_equal(threshold["B_v03c"][:53],threshold["B_v03b"][:53])
        write_json(AUDIT/"ablation_controls.json",{
            "b_c_prefix_identical_0_52": True, "b_c_historical_prefix_identical_0_39": True,
            "a_vs_historical_prefix_xor_px_by_object": np.count_nonzero(
                threshold["B_v03a"][:40] ^ threshold["B_v01"][:40],axis=(0,2,3)).tolist(),
            "a_pre_correction_vs_historical_m40_xor_px_by_object": [
                int(np.count_nonzero(anchor_control[str(o)][0] ^ threshold["B_v01"][40,o])) for o in range(4)],
            "a_vs_b_anchor_xor_px_by_object": np.count_nonzero(
                threshold["B_v03a"][40] ^ threshold["B_v03b"][40],axis=(1,2)).tolist(),
        })
    write_json(AUDIT/"historical_point_check.json",verify_historical(cc))
    print("Audit complete", flush=True)


if __name__ == "__main__":
    main()