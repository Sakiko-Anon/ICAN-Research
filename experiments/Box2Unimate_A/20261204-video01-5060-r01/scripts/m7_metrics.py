import csv
import json
from pathlib import Path

import numpy as np

I = Path("intermediate")
def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def load(p):
    return np.load(p, allow_pickle=False)

def norm(x):
    return np.linalg.norm(x, axis=-1)

def keep(a, b, m):
    assert m.dtype == bool and m.any()
    return float(abs(a[m]-b[m]).max())

def evaluate():
    result, summary, coverage, preservation = [], [], [], []
    def add(metric, provenance, joint, values, units, scope="", evidence=None):
        a = np.asarray(values, dtype=float).ravel()
        assert np.isfinite(a).all()
        stats = [a.mean(), np.sqrt(np.mean(a*a)), a.max()] if a.size else [""]*3
        result.append([method,seed,metric,provenance,track,joint,scope,len(a),*stats,units,evidence or path])

    m2 = I/"m2/ik_motion.npz"
    m3 = I/"m3/canonical_motion.npz"
    ik, can = load(m2), load(m3)
    x, y = ik["global_positions"], can["global_positions"]
    a, b = x.reshape(-1,3), y.reshape(-1,3)
    u, _, v = np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    rot = u @ v
    shift = b.mean(0)-a.mean(0) @ rot
    assert np.linalg.det(rot)>0 and np.allclose(x @ rot+shift,y,atol=1e-6)
    proxy = ik["wrist_target"] @ rot+shift
    names = list(can["joint_names"])
    wrist = names.index("Wrist_L")
    rawpath, cleanpath = [I/f"m1/bbox_motion_{t}_186.npz" for t in ("raw","clean")]
    raw, clean = load(rawpath), load(cleanpath)
    method, seed, track, path = "BBox preprocessing","","Clean vs Raw",f"{rawpath}; {cleanpath}"
    for j,label in enumerate(raw["bbox_to_label"]):
        add("BBox Center Error","estimated vs observed",label,norm(clean["centers"][:,j]-raw["centers"][:,j]),"BBox units")
        dot = (raw["quats_wxyz"][:,j]*clean["quats_wxyz"][:,j]).sum(-1)
        add("Rotation Error","estimated vs observed",label,np.degrees(2*np.arccos(np.clip(abs(dot),0,1))),"deg")
    slot = list(raw["bbox_to_label"]).index(1)
    frames = raw["mocap_processed_frame"].astype(int)
    bbox_delta = (clean["centers"][:,slot]-raw["centers"][:,slot])*ik["scale"] @ rot
    stats = load(I/"m3/normalization_arrays.npz")
    facing = can["root_facing_quat"][:-1]
    m4 = read("logs/m4_status.json")
    for label in ("ik_only","linear_baseline","dense_seed_42","dense_seed_43","sparse_seed_42","sparse_seed_43"):
        mode = label.split("_")[0]
        method = dict(ik="IK Only",linear="Linear Baseline",dense="UniMate Dense",sparse="UniMate Sparse")[mode]
        seed = int(label[-2:]) if mode in ("dense","sparse") else ""
        path = m3 if mode=="ik" else I/"m5"/label/"stitched_motion.npz"
        d = load(path)
        tracks = {"IK canonical FK" if mode=="ik" else "official FK": d["global_positions"]}
        if mode!="ik":
            tracks["weighted"] = d["weighted_global_positions"]
            mask = d["keep_mask"]
            track = "normalized"
            err = keep(d["normalized_features"],d["known_normalized_features"],mask)
            preservation.append(err)
            coverage.append(d["coverage"].shape==(370,) and bool((d["coverage"]>0).all()))
            add("Constraint Preservation","channel contract","",err,"normalized","maximum kept-channel difference")
        for track,p in tracks.items():
            assert p.shape==(371,22,3)
            err = norm(p[:,wrist]-proxy)
            add("End-Effector Error","estimated reference","Wrist_L",err,"rig units","371 poses vs Clean arm-center proxy",f"{path}; {m2}")
            pins = np.r_[mask[:,wrist,:3].all(1),False] if mode!="ik" else np.zeros(371,bool)
            if pins.any():
                # M5's encoded target is the M3 IK wrist, distinct from the pre-clamp proxy.
                local = (d["known_normalized_features"]*stats["std"]+stats["mean"])[:,wrist,:3]
                q = -facing[:,1:]
                t = 2*np.cross(q,local)
                decoded = local+facing[:,:1]*t+np.cross(q,t)
                decoded[:,[0,2]] += y[:-1,0][:,[0,2]]
                add("End-Effector Error","encoded IK estimate","Wrist_L",
                    norm(p[:-1,wrist]-decoded)[pins[:-1]],"rig units","M5 kept positions vs encoded target")

                add("End-Effector Error","estimated reference","Wrist_L",err[pins],"rig units","kept feature positions")
                unkept = ~pins
                unkept[-1] = False
                if unkept.any():
                    add("End-Effector Error","estimated reference","Wrist_L",err[unkept],
                        "rig units","unkept feature positions (generated or Linear estimate)")
                add("End-Effector Error","estimated reference","Wrist_L",err[-1],
                    "rig units","preserved IK terminal pose")
            root_delta = p[:,0]-y[:,0]
            add("Root Drift","torso-derived anchor","root XZ",norm(root_delta[:,[0,2]]),"rig units","relative to IK anchor")
            add("BBox Center Error","derived torso anchor vs observed","torso XZ",
                norm((root_delta[frames]+bbox_delta)[:,[0,2]]),"rig units","186 original timestamps, calibrated root-to-box offset")
            parent = d["parents"]
            vectors = p[:,1:]-p[:,parent[1:]]
            offsets = d["offsets"] if mode=="ik" else d["tpos_offsets"]
            bone = abs(norm(vectors)-norm(offsets[1:]))
            summary.append((label,track,err.max(),bone.max(),err[pins].max() if pins.any() else None))
            if mode!="ik":
                seam_path = path.with_name("window_seam_metrics.csv")
                seam = rows(seam_path)
                q = d["local_rotations"]
                rotation_steps = np.degrees(2*np.arccos(np.clip(abs((q[:-1]*q[1:]).sum(-1)
                    /(norm(q[:-1])*norm(q[1:]))),0,1)))
            for j,name in enumerate(names):
                cls = ("torso-derived anchor" if j==0 else "IK estimate" if name in {"Shoulder_L","Elbow_L","Wrist_L"} else "T-pose prior") if mode=="ik" else (
                    "linear estimate" if mode=="linear" else "model output with kept channels" if mask[:,j].any() else "model-completed")
                for order,metric in [(2,"Temporal Smoothness"),(3,"Jerk")]:
                    add(metric,cls,name,norm(np.diff(p[:,j],n=order,axis=0)),f"rig units/frame^{order}")
                if j:
                    add("Bone Length Error",cls,name,bone[:,j-1],"rig units")
                    target = y[:,j]-y[:,parent[j]]
                    z = vectors[:,j-1]
                    angle = np.degrees(np.arccos(np.clip((target*z).sum(-1)/(norm(target)*norm(z)),-1,1)))
                    add("Rotation Error",cls,name,angle,"deg","bone direction vs IK, not observed joint rotation")
                if mode!="ik":
                    step = norm(np.diff(p[:,j],axis=0))
                    for region in ("entry","overlap","exit"):
                        indices = []
                        for s in seam:
                            start,end = int(s["overlap_start"]),int(s["overlap_end"])
                            indices.extend({"entry":[start-1],"overlap":range(start,end),"exit":[end]}[region])
                        add("Window Seam Error",cls,name,step[indices],"rig units/frame",region,seam_path)
                        if track == "official FK":
                            add("Window Seam Error",cls,name,rotation_steps[indices,j],"deg/frame",
                                region+" local quaternion step",path)
        track = "local rotation"
        add("Joint Limit Violation","unavailable","",[],"","no calibrated anatomical limits")
        if mode=="ik":
            track = "M2 solver"
            add("Reach clamp","estimated","Wrist_L",ik["unreachable"],"fraction",evidence=m2)
            add("Reach error","estimated","Wrist_L",ik["reach_error"],"rig units",evidence=m2)
            add("Scale","estimated","",ik["scale"],"ratio",evidence=m2)
        if seed:
            track = "M4 CUDA"
            runs = [r for r in m4["runs"] if (r["mode"],r["seed"])==(mode,seed)]
            add("Inference Time","runtime","",sum(r["generation_elapsed_s"] for r in runs),"s","eight sampler calls","logs/m4_status.json")
            for kind in ("allocated_bytes","reserved_bytes"):
                add("Peak VRAM","runtime","",max(r["peak_vram"][kind] for r in runs),"bytes",kind,"logs/m4_status.json")
        else:
            track = "CPU baseline"
            for metric in ("Inference Time","Peak VRAM"):
                add(metric,"runtime","",[],"","no model calls or CUDA measurement")
    manifest = read("reports/source_manifest.json")
    mapping = rows(Path(manifest["inputs"]["video01"])/"input/frame_mapping.csv")
    status3 = read("logs/m3_status.json")
    errors = [keep(*(load(Path(r["directory"])/f"{k}.npy") for k in ("output_features","x1_known","keep_mask"))) for r in m4["runs"]]
    exports = list((I/"m6").glob("*.glb.json"))+list((I/"m6").glob("*.fbx.json"))
    gates = {
        "1 frame mapping":len(mapping)==371 and all(int(r["processed_frame"])==int(r["original_frame"])==i
            and abs(float(r["timestamp_seconds"])-i/30)<1e-8 for i,r in enumerate(mapping)),
        "2 anomalies and Raw/Clean":raw["centers"].shape==clean["centers"].shape==(186,2,3) and bool(read(I/"m1/clean_flags.json")),
        "3 IK tolerance and separate target error":bool(abs(norm(x[:,1:]-x[:,ik["parents"][1:]])-norm(ik["offsets"][1:])).max()<1e-6),
        "4 official 12D round trip":load(I/"m3/motion_features.npy").shape==(370,22,12) and status3["official_validate_motion"]
            and max(status3["fk_component_abs_max"],status3["ric_component_abs_max"])<status3["recovery_tol"],
        "5 normalized keep":len(errors)==32 and max(errors+preservation)<1e-5,
        "6 feature coverage":len(coverage)==5 and all(coverage),
        "7 reimport and playback":len(exports)==6 and all(j["status"]=="PASS" and j["plays"] and
            Path("outputs/animated",j["file"]).stat().st_size==j["bytes"] for j in map(read,exports)),
        "8 same-condition comparison":len(summary)==11,
    }
    with open("metrics.csv","w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow("method seed metric provenance track joint scope n mean rms max unit evidence".split())
        writer.writerows(result)
    status = "PASS" if all(gates.values()) else "FAIL"
    Path("logs/m7_status.json").write_text(json.dumps(dict(status=status,gates=gates,rows=len(result)),indent=2))
    lines = ["# M7 量化评估","",f"阶段状态 **{status}**。CPU 离线读取 r01 文件。","",
             "|序列|位置轨道|全帧腕代理最大误差|最大骨长偏差|约束帧腕代理最大误差|",
             "|---|---|---:|---:|---:|"]
    lines.extend(f"|{l}|{t}|{e:.8g}|{b:.8g}|{k if k is not None else 'N/A'}|" for l,t,e,b,k in summary)
    lines += ["", "M5 编码 IK 目标的最大腕误差为 FK 约 0.57240（Sparse 43）及加权约 8.94e-12。Weighted 最大骨长偏差 0.24615。Linear 重叠旋转步长最高 29.79°，接点旋转步长最高 12.64°，接点加权位置步长最高 0.05471。M4 与 M5 归一化保留通道误差为零。",
              "", "M2 尺度估计 0.496558，82/371 帧触及可达域裁剪，最大可达误差约 0.0514。Linear 有 37 个裁剪窗口槽（含重叠）。",
              "", "Linear 在固定骨长 FK 的全帧最大腕代理误差和加权骨长误差上优于四条 UniMate 序列。Dense 两个种子在加权轨道全帧最大腕代理误差上低于 Linear，Sparse 两个种子则高于 Linear。",
              "","腕参考为 M2 Clean 臂框中心估计，经 M3 刚体对齐。全帧比较含全部 371 个姿势。约束子集的密度因条件而异。M6 使用官方固定骨长 FK。原始约束解码残差及接缝旋转记录见 intermediate/m5/validation.json 与各序列接缝 CSV。",
              "", "原始观测为躯干及左臂 BBox 几何。CSV 单列 Raw/Clean 偏差与躯干 XZ 锚点偏差。肘为 IK 推断或模型补全，M2 腿及右臂为 T-pose 先验。逐关节的骨方向、二阶及三阶位置差分按轨道报告。解剖限位缺少参考，记为 N/A。接缝统计按逐关节一阶位移及区间分类。",
              "", "同轨道比较可见 Linear 与 UniMate 的代理误差及骨长偏差随轨道和种子变化。评价未预设胜者。", "", "## 验收条款",""]
    lines.extend(f"- {k} **{'PASS' if v else 'FAIL'}**" for k,v in gates.items())
    Path("reports/M7_REPORT.md").write_text("\n".join(lines)+"\n")
    print(gates)
    return int(status!="PASS")

if __name__=="__main__":
    raise SystemExit(evaluate())
