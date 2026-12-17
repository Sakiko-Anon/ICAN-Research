from pathlib import Path
import csv,hashlib,json
d=Path(__file__).resolve().parent
root=d.parents[3]
clean=root/'experiments/dancingbox/20261210-video01-mocap-full-r01/bbox/bboxs_clean.npy'
grid=d/'source_mapping_20hz.csv'
with grid.open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['frame_20hz','seconds','source_frame_30_float','mocap_15_left','mocap_15_right','right_interp_weight','source_provenance','window0_local','window1_local','window1_overlap_weight'])
    for k in range(248):
        t=k/20;r=min(185,k*.75); l=int(r); h=min(185,l+1)
        wr.writerow([k,f'{t:.8f}',min(370,k*1.5),l,h,r-l,'end_hold' if k*.75>185 else ('on_guide_sample' if r==l else 'on_interpolated_guide'),k if k<196 else '', k-166 if k>=166 else '', (k-166)/29 if 166<=k<196 else ''])
paths=[clean,root/'provided_models/X-Bot/X Bot.fbx', d/'sample_route_a.py', d/'stitch.py', d/'stitch_all.py',grid]+[d/f'w{k}'/v for k in range(2) for v in ['settings.json','denormalized_humanml263.npy','official/results.npy','global_normalized_20hz.npy']]+list((d/'stitched').rglob('*'))+list((d/'paired').glob('*/xbot/xbot_canonical.npz'))
rows=[]
for p in sorted(set(paths)):
    if p.is_file():rows.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(d/'evidence_manifest.json').write_text(json.dumps(rows,indent=2))
print(len(rows))
