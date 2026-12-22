import json, subprocess as sp, random, hashlib, shutil, sys
from pathlib import Path
from PIL import Image
import numpy as np

videos = sorted(Path('../../../Input_Videos/Simple_Test').glob('*.mp4'))
assert len(videos)==6
base = Path('../../mogen_comparison/20261220-simple-motion-comparison-r01')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def grab(v,frames,dest,scale=''):
    sp.run(['ffmpeg','-loglevel','error','-i',v,'-vf','select='+'+'.join(f'eq(n\\,{i})' for i in frames)+scale,'-fps_mode','passthrough','-map_metadata','-1','-y',dest],check=True)
if sys.argv[1]=='preview':
    sheet=Image.new('RGB',(8*176,6*99))
    for row,v in enumerate(videos):
        n=int(sp.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=nb_frames','-of','csv=p=0',v]))
        frames=[round(i*(n-1)/7) for i in range(8)]
        print(frames)
        grab(v,frames,'private/p%d.png',',scale=176:99')
        for i in range(8):
            sheet.paste(Image.open(f'private/p{i+1}.png'),(176*i,99*row))
    sheet.save('private/sheet.jpg',quality=95)
    sys.exit()

import csv
if sys.argv[1]!='build':
    sys.exit('preview or build')
pairs=[[88,184],[24,126],[16,96],[0,78],[35,110],[0,160]]
rng=random.Random(20261222)
images={}
inventory={}
for v,pair in zip(videos,pairs):
    name=v.stem
    root=base/'mocap'/name
    probe=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,time_base,nb_frames:stream_side_data=rotation:frame=pts','-of','json',v]))
    s=probe['streams'][0]
    n=int(s['nb_frames'])
    assert (s['width'],s['height'],s['avg_frame_rate'],s['time_base'])==(1920,1080,'30/1','1/90000')
    assert [f['pts'] for f in probe['frames']]==list(range(0,n*3000,3000))
    mapping=json.loads((root/'pi3_work/frame_mapping.json').read_text())
    idx=mapping['source_indices']
    assert mapping['video']==v.name and mapping['total_source_frames']==n and idx==list(range(0,n,mapping['interval']))
    box=root/'bbox_split'
    labels=json.loads((box/'mocap_summary.json').read_text())['labels']
    validity=list(csv.DictReader((box/'validity.csv').open()))
    assert {(int(r['M']),int(r['S']),r['part']) for r in validity}=={(i,f,l) for i,f in enumerate(idx) for l in labels}
    arrays={p.name:list(np.load(p,mmap_mode='r').shape) for p in box.glob('*.npy')}
    bvh,=(root/'mav2_raw').rglob('*.bvh')
    motion=bvh.read_text().split('MOTION')[-1].strip().splitlines()
    assert int(motion[0].split(':')[1])==len(motion)-2==n and abs(float(motion[1].split(':')[1])-1/30)<1e-6
    hashes={}
    for p in [v,bvh,root/'pi3_work/frame_mapping.json',box/'validity.csv',box/'bboxs_raw.npy']:
        hashes[str(p)]=digest(p)
    for method in ['M1_dancingbox_full_s42','M1_dancingbox_full_s43','M4_mocapanything_v2']:
        p=base/'animations'/name/method/'motion.npz'
        a=np.load(p)
        assert a['global_positions'].shape==(n,52,3) and a['fps']==30 and np.array_equal(a['source_indices'],np.arange(n))
        names=list(a['joint_names'].astype(str))
        assert [names.index('mixamorig:'+side+j) for side in ('Left','Right') for j in ('Arm','ForeArm','Hand','UpLeg','Leg','Foot')]==[15,18,20,3,6,9,16,19,21,2,5,8]
        hashes[str(p)]=digest(p)
    inventory[name]=dict(stream=s,step=mapping['interval'],count=len(idx),parts=labels,arrays=arrays,bvh=motion[:2],sha256=hashes)
    print(name,labels,arrays['bboxs_raw.npy'],flush=True)
    grab(v,pair,'private/f%d.png')
    for i,f in enumerate(pair,1):
        alias=f'{rng.getrandbits(48):012x}'
        p=Path('private')/(alias+'.png')
        Image.open(f'private/f{i}.png').convert('RGB').save(p,compress_level=2)
        assert Image.open(p).size==(1920,1080)
        images[alias]=dict(video=name,S=f,M=idx.index(f),pts=f*3000,t=f/30,sha256=digest(p),bytes=p.stat().st_size)
for key,data in [('inventory',inventory),('private/key',images)]:
    Path(key+'.json').write_text(json.dumps(data,indent=2))
for role in 'AB':
    folder=Path('packs')/role
    folder.mkdir(parents=True,exist_ok=True)
    order=list(images)
    rng.shuffle(order)
    (folder/'task.json').write_text(json.dumps(dict(role=role,order=order)))
    for alias in order:
        shutil.copyfile('private/'+alias+'.png',folder/(alias+'.png'))

