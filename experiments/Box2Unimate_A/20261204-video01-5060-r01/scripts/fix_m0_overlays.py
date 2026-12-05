#!/usr/bin/env python3
"""Fix M0 2D overlays: tracks live in 504x504 stretched annotation space."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

ANN = 504.0  # annotation_base and CoTracker / SAM2 working resolution (stretched)
BBOX_EDGES = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),(0,4),(1,5),(2,6),(3,7)]

def load_npy(p):
    d=np.load(p, allow_pickle=True)
    if isinstance(d, np.ndarray) and d.shape==() and d.dtype==object:
        return d.item()
    return d

def mocap_for_proc(pf, mocap_rows):
    m={pf_:mf for mf,pf_,_ in mocap_rows}
    if pf in m: return m[pf]
    prev=[mf for mf,p,_ in mocap_rows if p<=pf]
    return prev[-1] if prev else 0

def main():
    exp=Path(sys.argv[1])
    video01=Path("/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01")
    out_vis=exp/"visualizations"
    out_rep=exp/"reports"
    log=exp/"logs"/"m0_overlay_fix.log"
    def L(m):
        print(m, flush=True)
        with open(log,"a",encoding="utf-8") as f: f.write(m+"\n")

    tracks=load_npy(video01/"mocap"/"tracks.npy")
    pred=tracks.get("pred_tracks")
    vis=tracks.get("pred_visibility")
    obj=tracks["obj_id_nums"]
    pred=np.asarray(pred); vis=np.asarray(vis)
    L(f"pred {pred.shape} vis {vis.shape} range {pred.min():.3f} {pred.max():.3f} obj={dict(obj)}")

    segs=load_npy(video01/"mocap"/"video_segments.npy")
    L(f"segs type={type(segs)} "+(f"shape={getattr(segs,'shape',None)} dtype={getattr(segs,'dtype',None)}" if not isinstance(segs,dict) else f"keys={list(segs.keys())}"))

    import csv
    with open(video01/"mocap"/"mocap_frame_mapping.csv", newline="", encoding="utf-8") as f:
        mocap_rows=[(int(r["mocap_frame"]), int(r["processed_frame"]), float(r["timestamp_seconds"])) for r in csv.DictReader(f)]
    bboxs=np.load(video01/"mocap"/"bboxs.npy")
    geo=np.load(exp/"intermediate"/"m0"/"bbox_geometry_raw.npz")
    valid=geo["valid"]; Rdesk=geo["R_desk_from_tracks"]
    tpoints=load_npy(video01/"mocap"/"tracked_points.npy")
    tpoints={int(k):np.asarray(v) for k,v in tpoints.items()}

    # slice tracks
    vis_by={}; pred_by={}; acc=0
    for k in obj.keys():
        n=int(obj[k]); lab=int(k)
        vis_by[lab]=vis[0,:,acc:acc+n] if vis.ndim==3 else vis[:,acc:acc+n]
        pred_by[lab]=pred[0,:,acc:acc+n,:] if pred.ndim==4 else pred[:,acc:acc+n,:]
        acc+=n

    processed=video01/"input"/"processed_h264.mp4"
    reader=imageio.get_reader(str(processed), format="FFMPEG")
    frame0=reader.get_data(0)
    H,W=frame0.shape[0], frame0.shape[1]
    reader.close()
    sx,sy=W/ANN, H/ANN
    L(f"video HxW={H}x{W} scale sx={sx} sy={sy}")

    # refit pinhole in video pixel space using labels 1 and 2 only (counts match)
    Xs,UVs=[],[]
    n_mocap=bboxs.shape[0]
    use=list(range(0,n_mocap,max(1,n_mocap//12)))
    for lab in (1,2):
        if lab not in tpoints or lab not in pred_by: continue
        n=min(tpoints[lab].shape[1], pred_by[lab].shape[1])
        L(f"label {lab} tpoints {tpoints[lab].shape} tracks {pred_by[lab].shape} pair_n={n}")
        for t in use:
            X=tpoints[lab][t,:n]
            uv=pred_by[lab][t,:n].copy()
            uv[:,0]*=sx; uv[:,1]*=sy
            Xs.append(X); UVs.append(uv)
    cam=None
    if Xs:
        X=np.concatenate(Xs,0); uv=np.concatenate(UVs,0)
        z=X[:,2]; ok=np.isfinite(X).all(1)&np.isfinite(uv).all(1)&(np.abs(z)>1e-6)
        if ok.sum()>=16:
            xz,yz=X[ok,0]/z[ok], X[ok,1]/z[ok]
            u,v=uv[ok,0],uv[ok,1]
            fx,cx=np.linalg.lstsq(np.c_[xz,np.ones_like(xz)],u,rcond=None)[0]
            fy,cy=np.linalg.lstsq(np.c_[yz,np.ones_like(yz)],v,rcond=None)[0]
            err=np.sqrt((fx*xz+cx-u)**2+(fy*yz+cy-v)**2)
            cam={"fx":float(fx),"fy":float(fy),"cx":float(cx),"cy":float(cy),"n":int(ok.sum()),
                 "reproj_median_px":float(np.median(err)),"reproj_mean_px":float(err.mean()),
                 "reproj_p95_px":float(np.percentile(err,95))}
    L(f"pinhole labels1+2 scaled: {cam}")

    # try also after applying Rdesk to 3D (bbox frame) 
    cam_rot=None
    if Xs:
        X=np.concatenate(Xs,0) @ Rdesk.T; uv=np.concatenate(UVs,0)
        z=X[:,2]; ok=np.isfinite(X).all(1)&np.isfinite(uv).all(1)&(np.abs(z)>1e-6)
        if ok.sum()>=16:
            xz,yz=X[ok,0]/z[ok], X[ok,1]/z[ok]
            u,v=uv[ok,0],uv[ok,1]
            fx,cx=np.linalg.lstsq(np.c_[xz,np.ones_like(xz)],u,rcond=None)[0]
            fy,cy=np.linalg.lstsq(np.c_[yz,np.ones_like(yz)],v,rcond=None)[0]
            err=np.sqrt((fx*xz+cx-u)**2+(fy*yz+cy-v)**2)
            cam_rot={"fx":float(fx),"fy":float(fy),"cx":float(cx),"cy":float(cy),"n":int(ok.sum()),
                     "reproj_median_px":float(np.median(err)),"reproj_p95_px":float(np.percentile(err,95))}
    L(f"pinhole rotated 3D: {cam_rot}")

    def project(X, cam_):
        z=X[:,2]; z=np.where(np.abs(z)<1e-8,np.nan,z)
        return np.stack([cam_["fx"]*X[:,0]/z+cam_["cx"], cam_["fy"]*X[:,1]/z+cam_["cy"]],1)

    use_cam=None; use_mode=None
    for name,c in (("raw",cam),("rot",cam_rot)):
        if c and c.get("reproj_median_px",1e9)<40:
            use_cam,use_mode=c,name; break
    L(f"using camera {use_mode} {use_cam}")

    # inspect segs for mask resize
    seg_arr=segs if isinstance(segs,np.ndarray) else None
    if isinstance(segs, dict):
        L("segs dict keys sample types")
        for k,v in list(segs.items())[:8]:
            L(f"  {k}: {type(v)} {getattr(v,'shape',None)}")

    label_colors={0:(80,80,200),1:(255,140,0),2:(50,205,50)}
    part_colors={0:(255,64,64),1:(64,200,64)}
    bbox_to_label={0:1,1:2}

    # ---- overlay 30fps ----
    reader=imageio.get_reader(str(processed), format="FFMPEG")
    fps=float(reader.get_meta_data().get("fps") or 30.0)
    outp=out_vis/"bbox_overlay.mp4"
    writer=imageio.get_writer(str(outp), format="FFMPEG", fps=fps, codec="libx264",
                              pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf","18"])
    proc_to={pf:mf for mf,pf,_ in mocap_rows}
    jump={147,173}
    idx=0
    for frame in reader:
        img=np.asarray(frame)
        if img.ndim==2: img=np.stack([img]*3,-1)
        img=img[...,:3]
        pil=Image.fromarray(img.astype(np.uint8))
        draw=ImageDraw.Draw(pil,"RGBA")
        mf=mocap_for_proc(idx, mocap_rows)
        for lab,uv_all in pred_by.items():
            if mf>=uv_all.shape[0]: continue
            uv=uv_all[mf].copy(); uv[:,0]*=sx; uv[:,1]*=sy
            vis_t=vis_by[lab][mf]
            col=label_colors.get(lab,(255,255,0))
            step=max(1,len(uv)//250)
            for j in range(0,len(uv),step):
                if not bool(vis_t[j]): continue
                u,v=uv[j]
                if np.isfinite([u,v]).all():
                    draw.ellipse((u-2,v-2,u+2,v+2), fill=col+(200,))
        if 0<=mf<n_mocap and use_cam is not None:
            for p in range(bboxs.shape[1]):
                if not valid[mf,p]: continue
                c8=bboxs[mf,p].astype(np.float64)
                X = c8 @ Rdesk if use_mode=="raw" else c8  # raw 3D = bbox @ R (inverse of @R.T)
                # wait: X_bbox = X_cam @ R.T  => X_cam = X_bbox @ R
                if use_mode=="raw":
                    X=c8 @ Rdesk
                else:
                    X=c8
                uv=project(X, use_cam)
                if np.isfinite(uv).all():
                    col=part_colors.get(p,(255,255,0))
                    for a,b in BBOX_EDGES:
                        draw.line((uv[a,0],uv[a,1],uv[b,0],uv[b,1]), fill=col+(255,), width=3)
                    cx,cy=uv.mean(0)
                    draw.text((cx+4,cy+4), f"B{p}/L{bbox_to_label[p]}", fill=col+(255,))
        hud=f"proc {idx} mocap {mf} t={idx/fps:.3f}s  tracks scaled 504->{W}x{H}"
        if mf in jump: hud+="  [JUMP]"
        draw.rectangle((8,8,min(W-8,8+8*len(hud)),36), fill=(0,0,0,140))
        draw.text((12,12), hud, fill=(255,255,255,255))
        writer.append_data(np.asarray(pil.convert("RGB")))
        idx+=1
    writer.close(); reader.close()
    L(f"wrote {outp} frames={idx}")

    # ---- mask+track at mocap rate ----
    reader=imageio.get_reader(str(processed), format="FFMPEG")
    outp2=out_vis/"mask_track_overlay.mp4"
    writer=imageio.get_writer(str(outp2), format="FFMPEG", fps=15.0, codec="libx264",
                              pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf","18"])
    needed={pf:mf for mf,pf,_ in mocap_rows}; maxn=max(needed)
    idx=0
    # Try to interpret segs
    def mask_overlay(base, mf, idx_proc):
        if not isinstance(seg_arr, np.ndarray):
            return base
        H,W=base.shape[:2]
        try:
            if seg_arr.ndim==3 and seg_arr.shape[0] in (n_mocap, None):
                m=seg_arr[mf]
                m_img=Image.fromarray(m.astype(np.int32), mode="I").resize((W,H), Image.Resampling.NEAREST)
                m_np=np.array(m_img); color=np.zeros_like(base)
                for lab,col in {1:(255,140,0),2:(50,205,50)}.items():
                    color[m_np==lab]=col
                alpha=(m_np>0)[...,None]*0.35
                return base*(1-alpha)+color*alpha
            if seg_arr.ndim==4:
                m=seg_arr[mf] if seg_arr.shape[0]==n_mocap else seg_arr[idx_proc]
                # channels-last small C or last two spatial
                if m.shape[-1]<=8:
                    alpha_acc=np.zeros((H,W,1),np.float32); color=np.zeros_like(base)
                    palette=[(80,80,200),(255,140,0),(50,205,50)]
                    for c in range(m.shape[-1]):
                        ch=m[...,c]
                        ch_img=Image.fromarray((ch>0.5).astype(np.uint8)*255).resize((W,H), Image.Resampling.NEAREST)
                        sel=np.array(ch_img)>127
                        color[sel]=palette[c%len(palette)]; alpha_acc[sel]=0.35
                    return base*(1-alpha_acc)+color*alpha_acc
        except Exception as e:
            L(f"mask fail mf={mf}: {type(e).__name__}: {e}")
        return base

    for frame in reader:
        if idx in needed:
            mf=needed[idx]
            img=np.asarray(frame).astype(np.float32)
            if img.ndim==2: img=np.stack([img]*3,-1)
            img=img[...,:3]
            overlay=mask_overlay(img, mf, idx)
            pil=Image.fromarray(np.clip(overlay,0,255).astype(np.uint8))
            draw=ImageDraw.Draw(pil)
            for lab,uv_all in pred_by.items():
                uv=uv_all[mf].copy(); uv[:,0]*=sx; uv[:,1]*=sy
                vis_t=vis_by[lab][mf]; col=label_colors.get(lab,(255,255,0))
                step=max(1,len(uv)//250)
                for j in range(0,len(uv),step):
                    if not bool(vis_t[j]): continue
                    u,v=uv[j]
                    if np.isfinite([u,v]).all():
                        draw.ellipse((u-2,v-2,u+2,v+2), fill=col)
            draw.text((12,12), f"mocap {mf} proc {idx} scaled tracks", fill=(255,255,255))
            writer.append_data(np.asarray(pil))
        idx+=1
        if idx>maxn: break
    writer.close(); reader.close()
    L(f"wrote {outp2}")

    note={
        "track_space": "pred_tracks are in 504x504, the same stretched space as annotation_base.png (first_frame 1080x1920 stretched to square, MAE~1.87).",
        "scale": {"ann":504, "video_WH":[W,H], "sx":sx, "sy":sy},
        "obj_id_nums": {str(k):int(v) for k,v in obj.items()},
        "tracked_points_counts": {str(k):int(v.shape[1]) for k,v in tpoints.items()},
        "label0_count_mismatch": {"obj_id_nums": int(obj[0] if 0 in obj else obj["0"]), "tracked_points": int(tpoints[0].shape[1])},
        "pinhole_scaled_labels_1_2_raw3d": cam,
        "pinhole_scaled_labels_1_2_rotated3d": cam_rot,
        "used_camera_for_bbox_projection": use_mode,
        "first_overlay": "The first bbox_overlay.mp4 / mask_track_overlay.mp4 plotted tracks in 504-space on 1080x1920 frames, so points clustered in the upper-left. This rerun overwrites those two videos with scaled coordinates. 3D preview was already in 3D and was not regenerated.",
        "segs_type": str(type(segs)),
        "segs_shape": None if not hasattr(segs,"shape") else list(segs.shape),
    }
    (exp/"intermediate"/"m0"/"overlay_fix_notes.json").write_text(json.dumps(note, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    L("done")
    return 0

if __name__=="__main__":
    sys.exit(main())
