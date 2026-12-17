from pathlib import Path
p=Path(__file__).with_name('compare.py')
s=p.read_text(encoding='utf-8-sig')
s=s.replace("'B':[45,90,135,180,225,270,315]", "'B':[60,105,150,195,240,285,330]")
s=s.replace("return p,idx,par,q","return p,idx,par,q")
s=s.replace("common=np.asarray([idx[j] for j in COMMON])","common=np.asarray([idx[j] for j in COMMON])\n geometry={'world_forearm_BU':float(norm(wr[0]-el[0])),'raw_initial_root_world_BU':root[0].tolist(),'raw_initial_left_arm_elev_deg':float(atang(el[0]-sh[0]))}\n raw_root=root.copy()")
s=s.replace("pe=norm(wr-proxy['wrist']); root_res=norm(root-proxy['root']); rh=np.abs(root[:,2]-proxy['root'][:,2])","""# Common rig alignment once at frame 0. No time shift, no trajectory-dependent fitting.
  scale=proxy['forearm']/geometry['world_forearm_BU']; shift=proxy['root'][0]-scale*root[0]
  pe=norm(scale*wr+shift-proxy['wrist'])
  root_res=norm(scale*root+shift-proxy['root']); rh=np.abs((scale*root+shift)[:,2]-proxy['root'][:,2])
  geometry.update(scale_to_common_proxy=scale,translation_to_common_proxy=shift.tolist(),reference_forearm_BU=proxy['forearm'])
  root_rot=None
  if spec['route'] in ('B','IK') and q is not None and proxy['root_quat'] is not None:
   root_rot=deg(q[:,idx['Hips']],proxy['root_quat'])
   root_rot=2*np.minimum(root_rot,180-root_rot)
""")
s=s.replace("for tag in ('wrist','root'):", "if root_rot is not None: geometry['root_orientation_residual_p95_deg']=float(np.percentile(root_rot,95))\n  for tag in ('wrist','root'):")
s=s.replace("name=spec['name'],route=spec['route']", "name=spec['name'],route=spec['route'],**geometry")
s=s.replace("""proxy={'wrist':f[config.get('proxy_field','wrist_proxy_world')],'root':b[:,bi['Hips']],'shoulder_axis':b[:,bi['LeftArm']]-b[:,bi['RightArm']]}""","""proxy={'wrist':f[config.get('proxy_field','wrist_proxy_world')],'root':b[:,bi['Hips']],'shoulder_axis':b[:,bi['LeftArm']]-b[:,bi['RightArm']],'forearm':float(norm(b[0,bi['LeftHand']]-b[0,bi['LeftForeArm']])),'root_quat':base[3][:,bi['Hips']] if base[3] is not None else None}""")
p.write_text(s,encoding='utf-8')

