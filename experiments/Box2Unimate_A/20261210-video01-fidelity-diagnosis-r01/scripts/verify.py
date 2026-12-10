"""Validate local deliveries and build a hash-addressed index of history inputs."""
import json
import struct
import subprocess

import numpy as np

from common import (ADAPTER, BOX, KEYS, MOCAP, MOGEN, OLD, ROOT, RUN, SOURCE, STARTS, STITCH, VIDEO,
                    csv_read, history_paths, nload, norm, read_json, save_csv, save_json, sha)
from source_audit import project


DELIVERY = ("source_audit/keyframe_comparison.mp4", "input_quality/arm_chain_visualization.mp4",
            "comparison/fidelity_overview.mp4", "artifacts/IK/motion.mp4", "artifacts/Linear/motion.mp4")


def ref(path):
    return {"path": str(path.relative_to(ROOT).as_posix()), "bytes": path.stat().st_size, "sha256": sha(path)}


def verify_video(name):
    p = RUN/name
    result = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames,pix_fmt",
                        "-of", "json", str(p)]))["streams"][0]
    assert result["nb_read_frames"] == "371" and result["avg_frame_rate"] == "30/1"
    assert result["codec_name"] == "h264" and result["pix_fmt"] == "yuv420p"
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(p), "-map", "0:v:0", "-f", "null", "-"],
                   check=True)
    return {"path": name, **result, "full_decode": "PASS", "sha256": sha(p)}


def glb_verify(path):
    with path.open("rb") as stream:
        magic, version, size, chunk, label = struct.unpack("<4sIII4s", stream.read(20))
        assert (magic, version, size, label) == (b"glTF", 2, path.stat().st_size, b"JSON")
        doc = json.loads(stream.read(chunk))
    arms = [node["name"] for node in doc["nodes"] if "name" in node]
    assert "mixamorig:LeftHand" in arms and "mixamorig:RightHand" in arms
    times = [doc["accessors"][i["input"]] for a in doc["animations"] for i in a["samplers"]]
    assert any(t["count"] == 371 and abs((t["max"][0]-t["min"][0])-370/30) < 1e-5 for t in times)
    return {"glb_skin_count": len(doc["skins"]), "glb_joint_count": len(doc["skins"][0]["joints"]),
            "glb_tracks_with_371_keys": sum(t["count"] == 371 for t in times), "glb_first_key_s": min(t["min"][0] for t in times), "glb_last_key_s": max(t["max"][0] for t in times)}


def main():
    save_json("comparison/video_readback.json", {"videos": [verify_video(p) for p in DELIVERY]})
    assets = {}
    for method, path in history_paths():
        files = {ext: ref(path/f"motion.{ext}") for ext in ("glb","fbx","npz")}
        readback = {}
        z = nload(path/"motion.npz")
        scale_to_BU = float(z["scale_to_frozen"])
        original = z["global_positions"] * scale_to_BU
        for fmt in ("glb","fbx"):
            filename = path/f"readback_{fmt}.npz"
            a = nload(filename)
            p = a["global_positions"]
            assert p.shape == (371,52,3) and np.isfinite(p).all()
            canonical = p[..., [0, 2, 1]] * [1, 1, -1]
            maximum = float(norm(canonical-original).max())
            assert maximum < .001, (method, fmt, maximum)
            wrist = a["joint_names"].tolist().index("mixamorig:LeftHand")
            d = norm((p[:, wrist] - a["wrist_proxy"])[a["valid_wrist"]])
            readback[fmt] = {"file": ref(filename), "max_fk_position_delta_BU": maximum,
                             "valid_wrist_proxy_RMS_BU": float(np.sqrt(np.mean(d*d)))}
        asset = {"motion": files, "historical_blender_readback": readback, **glb_verify(path/"motion.glb")}
        if method in ("fixed_ik","linear_fixed_ik"):
            local = "artifacts/IK" if method=="fixed_ik" else "artifacts/Linear"
            asset["verified_identical_delivery"] = [ref(RUN/local/f"motion.{ext}") for ext in ("glb","fbx","mp4")]
            for ext in ("glb","fbx"):
                assert asset["motion"][ext]["sha256"] == sha(RUN/local/f"motion.{ext}")
        assets[method] = asset
    save_json("outputs/animation_assets.json", assets)
    for method, local in (("fixed_ik","full_frame_ik"),("linear_fixed_ik","sparse_linear_ik")):
        save_json(f"baselines/{local}/asset_verification.json", assets[method])

    tracked_inputs = [VIDEO, SOURCE/"VID_20261203_183137.mp4", SOURCE/"metadata.json",
                      MOCAP/"manifest.json", MOGEN/"manifest.json", STITCH/"manifest.json",
                      KEYS, MOGEN/"inputs/frame_mapping.csv", MOCAP/"inputs/provenance/frame_mapping.csv",
                      *(MOCAP/"bbox"/f for f in ("bboxs_raw.npy","bboxs_clean.npy","bbox_validity.csv")),
                      MOCAP/"masks/corrected.npz", MOCAP/"audit/identity_gate.json",
                      MOCAP/"inputs/provenance/legacy_ground_alignment.json",
                      ADAPTER/"prepare.py", ADAPTER/"delivery_reviewed/xbot_ik_condition.npz",
                      ADAPTER/"native_delivery_reviewed/xbot_motion_features.npz",
                      ADAPTER/"delivery_reviewed/source_mapping_30fps.csv",
                      OLD/"intermediate/m1/T_world_to_target.npz", OLD/"intermediate/m1/clean_flags.json",
                      OLD/"intermediate/m2/ik_motion.npz", BOX/"rig52/cond.npy", BOX/"input_contract.json",
                      BOX/"comparison_proxy.npz", STITCH/"inputs/frozen_tensor.npz",
                      BOX/"sample_52.py", STITCH/"scripts/window_stitch.py"]
    tracked_inputs.extend(MOCAP/f"inputs/working_pi3/point_maps/{m:05d}.npy" for m in range(186))
    for group in ("dense_42","dense_43","sparse_42","sparse_43"):
        tracked_inputs.extend(BOX/group/f"window_{i:03d}.npz" for i in STARTS)
        tracked_inputs.extend(STITCH/"conditioned_sliding"/group/f"window_{i:03d}.npz" for i in STARTS[1:])
        tracked_inputs.append(STITCH/"conditioned_sliding"/group/"motion.npz")
        tracked_inputs.append(STITCH/"overlap_blend"/group/"motion.npz")
    save_json("inputs/frozen_files.json", [ref(p) for p in tracked_inputs])
    source = read_json(RUN/"source_audit/transform_matrices.json")
    p = np.asarray(source["camera_fits"][0]["bbox_basis_to_source_pixels"])
    reg = np.asarray(source["bbox_to_adapter_display_registration_only"])
    camera = p @ np.linalg.inv(reg)
    b = nload(ADAPTER/"delivery_reviewed/xbot_ik_condition.npz")
    names = b["joint_names"].tolist()
    rest = b["global_positions"][0]
    L,R = [names.index("mixamorig:"+n) for n in ("LeftArm","RightArm")]
    label = csv_read(KEYS)[0]
    raw0 = np.load(MOCAP/"bbox/bboxs_raw.npy")[0]
    mask = nload(MOCAP/"masks/corrected.npz")["masks"][0]
    median_mask = [[float(np.median(np.where(x)[i])) for i in (1,0)] for x in mask]
    pts = project(p,raw0.mean(1))
    source_links = {"S": 0, "mask_median_xy_504_by_object": median_mask,
                    "projected_raw_bbox_centers_source_px": pts.tolist(),
                    "projected_XBot_left_right_shoulder_source_px_registered": project(camera,rest[[L,R]]).tolist(),
                    "source_review_left_wrist_px": [int(label["wrist_x_px"]),int(label["wrist_y_px"])],
                    "camera_grid_heldout_p95_worst_px": max(c["pointmap_heldout_p95_model_px"] for c in source["camera_fits"])}
    old = nload(OLD/"intermediate/m2/ik_motion.npz")
    sparse = nload(BOX/"linear_fixed_ik/motion.npz")
    f = nload(BOX/"fixed_ik/motion.npz")
    wrist = sparse["joint_names"].tolist().index("mixamorig:LeftHand")
    g = np.linalg.norm(sparse["global_positions"][:,wrist]-f["wrist_proxy"],axis=1)*float(sparse["scale_to_frozen"])
    source_links["historical_20261204_REPLAY"] = {"clamped":int(old["unreachable"].sum()),"max_reach_error_BU":float(old["reach_error"].max()),
                                                 "input_scale":float(old["scale"]),"joint_count":len(old["parents"])}
    source_links["sparse_IK_anchors"] = sparse["anchor_frames"].tolist()
    source_links["sparse_IK_anchor_max_error_BU"] = float(g[sparse["anchor_frames"]].max())
    save_json("source_audit/source_identity_checks.json", source_links)
    template = []
    label_keys = {int(row["S"]): row for row in csv_read(KEYS)}
    terms = {"shoulder":"shoulder","elbow":"elbow","wrist":"wrist",
             "right_shoulder":None,"right_elbow":None,"right_wrist":None,
             "torso_top":None,"torso_bottom":None}
    for s in sorted(set(label_keys) | {50,78,120,180,240,270,300,369}):
        for joint, source_joint in terms.items():
            old_estimate = label_keys.get(s,{})
            template.append({"S":s,"camera":"source_1080x1920","landmark":joint,
                             "existing_status":old_estimate.get(f"{source_joint}_status",""),
                             "existing_x_px":old_estimate.get(f"{source_joint}_x_px",""),
                             "existing_y_px":old_estimate.get(f"{source_joint}_y_px",""),
                             "review_x_px":"","review_y_px":"","visibility":"","reviewer":"","reviewed_at":"","notes":""})
    save_csv("baselines/manual_keyframe_correction/annotation_template.csv", template)
    print("Verification PASS",len(DELIVERY),"full-decode videos;",len(assets),"X-Bot asset groups;",
          len(tracked_inputs),"source hashes; sparse anchors",len(sparse["anchor_frames"]))


if __name__ == "__main__":
    main()
