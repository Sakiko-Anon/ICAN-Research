from sample_52 import *
f,m,s,c,valid,scale=inputs()
files=[P/"native_delivery_reviewed/xbot_motion_features.npz",P/"delivery_reviewed/source_mapping_30fps.csv",P/"delivery_reviewed/xbot_ik_condition.npz",P.parents[1]/"bbox/bboxs_clean.npy",P.parents[1]/"bbox/bbox_validity.csv",W/"provided_models/X-Bot/X Bot.fbx",D/"XBot52.fbx",D/"rig52/cond.npy",D/"rig52/XBot52.glb"]
x=dict(frozen_input_shape=list(f.shape),condition_joints=len(c["joint_names"]),selected_wrist="mixamorig:LeftHand",root="mixamorig:Hips",frozen_to_model_scale=scale,sampler_window=60,mask_stats="mixamo",graph={k:list(np.shape(c[k])) for k in ("joint_graph_dists","joint_depths","edge_indexs","spectral_feats")},assets={str(p.relative_to(W)):{"present":p.exists(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None} for p in files})
(D/"input_contract.json").write_text(json.dumps(x,indent=2));print(x)
