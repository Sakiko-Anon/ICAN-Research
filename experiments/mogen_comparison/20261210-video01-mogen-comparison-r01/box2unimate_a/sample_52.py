from pathlib import Path
import csv,sys,hashlib,json,time,os
import numpy as np
D=Path(__file__).resolve().parent
W=D.parents[3]
P=W/"experiments/dancingbox/20261210-video01-mocap-full-r01/downstream/box2unimate_a"
U=W/"unimate/UniMate_Local/UniMate"
E=U/"outputs/unimate_uniml3d_f60_v3"
sys.path.insert(0,str(U))
RIG="XBot52"
PROMPT="a person raises their left arm and then lowers it"
def inputs():
    native=np.load(P/"native_delivery_reviewed/xbot_motion_features.npz")
    body=np.load(P/"delivery_reviewed/xbot_ik_condition.npz")
    cond=np.load(D/"rig52/cond.npy",allow_pickle=True).item()[RIG]
    names=cond["joint_names"];old=body["joint_names"].tolist();idx=[old.index(x) for x in names]
    parents=cond["parents"]
    pp=[-1 if body["parents"][i]<0 else idx.index(int(body["parents"][i])) for i in idx]
    assert pp==list(parents) and len(names)==52
    lens0=np.linalg.norm(body["tpos_offsets"][idx][1:],axis=-1)
    lens1=np.linalg.norm(cond["tpos_offsets"][1:],axis=-1)
    scale=float(np.median(lens1/lens0))
    assert np.max(abs(lens1-lens0*scale))<1e-5,(scale,np.max(abs(lens1-lens0*scale)))
    f=native["features"].copy()[:,idx]
    assert f.shape==(370,52,12)
    f[:,:,[0,1,2,9,10,11]]*=scale
    stats=np.load(E/"dataset_stats.npy",allow_pickle=True).item()["mixamo"]
    means=np.tile(stats["mean_local"],(52,1));means[0]=stats["mean_root"]
    std=np.tile(stats["std_local"],(52,1));std[0]=stats["std_root"]
    rows=list(csv.DictReader((P/"delivery_reviewed/source_mapping_30fps.csv").open(encoding="utf8")))
    valid=np.array([x["left_status"]==x["right_status"]=="OBSERVED" and x["raw_valid"].lower()=="true" for x in rows if x["object"]=="1"])
    assert len(valid)==371
    return f,means,std,cond,valid,scale
def go(mode,seed):
    os.chdir(U)
    import torch
    from accelerate.utils import set_seed
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import generate_samples
    from unimate.inference.sample import _build_diffusion,_encode_prompt,_load_checkpoint,_make_text_encoder,_release_gpu
    from unimate.models.factory import create_model
    from unimate.utils.motion_utils import recover_unimate_anim_from_rot
    from Animation import positions_global
    c=MainConfig.from_json(E/"config.json")
    ck=E/"checkpoints/checkpoint_step_150000.pt"
    h=hashlib.sha256()
    with ck.open("rb") as file:
        for x in iter(lambda:file.read(2**24),b""):h.update(x)
    assert h.hexdigest()=="f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6",h.hexdigest()
    f,mean,std,rig,valid,scale=inputs(); n=(f-mean)/std
    dev=torch.device("cuda:0")
    assert c.dataset.max_motion_length==60 and c.sampling.cfg_scale==3 and c.dataset.max_joints>=52
    set_seed(seed)
    ds=create_skeleton_dataset(c.dataset,c.model,str(E/"dataset_stats.npy"))
    assert ds.motion_dataset.add_cond_object(RIG,rig,"mixamo")=="mixamo"
    enc=_make_text_encoder(c,dev)
    cap=_encode_prompt(enc,PROMPT)
    del enc;_release_gpu()
    ref,cond=create_sample_condition(c,ds,test_case_captions=[(RIG,PROMPT,cap)])
    cond={k:(v.to(dev) if torch.is_tensor(v) else v) for k,v in cond.items()}
    assert int(cond["n_joints"].item())==52
    dif,sampler=_build_diffusion(c)
    model=create_model(c.dataset,c.model);_load_checkpoint(model,str(ck),c);model.to(dev).eval()
    names=rig["joint_names"]
    wrist=names.index("mixamorig:LeftHand");root=names.index("mixamorig:Hips")
    out=D/f"{mode}_{seed}";out.mkdir(exist_ok=False)
    parts=[];masks=[];start_list=[0] if mode=="smoke" else [0,45,90,135,180,225,270,315]
    sparse_union=set(np.flatnonzero(valid[:370] & (np.arange(370)%8==0)))
    for l in start_list:
        v=np.flatnonzero(valid[l:min(370,l+60)])+l
        if len(v):sparse_union.update((v[0],v[-1]))
    meta=[]
    for lo in start_list:
        end=min(lo+60,370); count=end-lo
        x=np.zeros(tuple(ref.shape),np.float32);mask=np.zeros_like(x,dtype=bool)
        x[0,:52,:,:count]=n[lo:end].transpose(1,2,0)
        if count<60:x[0,:52,:,count:]=x[0,:52,:,count-1,None]
        mask[0,root,[1,3,4,5,6,7,8],:count]=True
        elig=np.flatnonzero(valid[lo:end])
        chosen=elig
        if mode=="sparse":chosen=np.asarray([e for e in elig if e+lo in sparse_union],dtype=int)
        if len(chosen):mask[0,wrist,:3,chosen]=True
        if count<60:mask[0,:52,:,count:]=True
        with torch.inference_mode():
            g=generate_samples(model,cond,tuple(ref.shape),c.training.diff_model,dif,gen_diffusion=sampler,device=dev,cfg_scale=3,x1_known=torch.from_numpy(x).to(dev),keep_mask=torch.from_numpy(mask).to(dev)).cpu().numpy()
        assert np.isfinite(g).all()
        k=float(np.max(abs(g[mask]-x[mask])));assert k<1e-5,k
        feature=g[0,:52,:,:count].transpose(2,0,1)*std+mean
        parts.append(feature);masks.append(mask)
        meta.append(dict(start=lo,end=end,anchors=(chosen+lo).tolist(),kept_error=k))
        np.savez_compressed(out/f"window_{lo:03d}.npz",features=feature,known=x,mask=mask)
    stitched=parts[0].copy()
    for w in parts[1:]:
        # Omit first 15 overlap frames of each later window; never interpolate 6D rotations.
        stitched=np.concatenate([stitched,w[15:]])
    assert len(stitched)==(60 if mode=="smoke" else 370)
    if mode!="smoke":
        # Advance root XZ from last velocity and hold last joint rotations and height.
        stitched=np.concatenate([stitched,stitched[-1:]],axis=0)
    anim=recover_unimate_anim_from_rot(stitched,rig["parents"],rig["tpos_offsets"])
    pos=positions_global(anim)
    assert np.isfinite(pos).all()
    np.savez(out/"motion.npz",global_positions=pos,local_rotations=anim.rotations.qs,joint_names=names,parents=rig["parents"],scale_to_frozen=1/scale,fps=30,source_indices=np.arange(len(pos)))
    (out/"status.json").write_text(json.dumps(dict(windows=meta,prompt=PROMPT,seed=seed,mode=mode,checkpoint_sha256=h.hexdigest(),official_asset="rig52/XBot52.glb",shape=list(pos.shape),stats="mixamo",scale=scale,stitch="new-windows' 15 overlap outputs dropped",peak_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_note="see logs"),indent=2))
    print("SAMPLE PASS",mode,seed,pos.shape,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="inspect":
        f,mean,std,rig,v,scale=inputs()
        print(f.shape,len(rig["parents"]),int(v.sum()),scale,flush=True)
    else:go(sys.argv[1],int(sys.argv[2]))


