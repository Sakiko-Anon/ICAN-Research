"""Render evaluated Blender skins with fixed orthographic projection and shared world floor."""
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
run=Path(__file__).resolve().parents[1]
geom=run/'outputs/geometry'
media=run/'outputs/review'
media.mkdir(exist_ok=True)
W,H=480,370
cam=np.array([3.,-1.3,1.0]);cam/=np.linalg.norm(cam)
right=np.cross([0,0,1],cam);right/=np.linalg.norm(right)
up=np.cross(cam,right)
light=np.array([2.,-3.,5.]);light/=np.linalg.norm(light)
basis=np.stack([right,up],axis=1)
def font(size):
    for f in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(f).is_file(): return ImageFont.truetype(f,size)
    return ImageFont.load_default()
def draw_panel(c,i,label,view):
    scale,center=view
    def project(v):
        xy=(v@basis-center)*scale
        return np.stack([W/2+xy[...,0],H/2+18-xy[...,1]],axis=-1)
    im=Image.new('RGB',(W,H),(236,240,242));d=ImageDraw.Draw(im)
    for val in np.arange(-4,4.1,0.25):
        for line in [[[val,-4,0],[val,4,0]],[[-4,val,0],[4,val,0]]]:
            d.line([tuple(x) for x in project(np.array(line))],fill=(210,218,220))
    v=c['vertices'][i]; tri=c['triangles']
    pts=v[tri]
    normals=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
    lam=np.abs(normals@light)
    colors=np.clip(((c['colors']*0.88+0.012)*(0.42+0.58*lam[:,None]))**(1/2.2)*255,0,255).astype(np.uint8)
    flat=project(v).round().astype(int).tolist()
    order=np.argsort(pts.mean(1)@cam)
    for f in order:
        d.polygon([tuple(flat[j]) for j in tri[f]], fill=tuple(colors[f].tolist()))
    d.rectangle((0,0,W,37),fill=(32,47,57))
    d.text((12,5),label,font=font(19),fill='white')
    d.text((12,H-24),f'{i:02d} / 59      {i/30:.2f} s',font=font(15),fill=(41,60,68))
    return im
def compare(filename,rows):
    if (media/(filename+'.mp4')).exists(): return
    if not all((geom/(tag+'.npz')).is_file() for tag,title in rows): return
    sets=[]
    for tag,title in rows:
        with np.load(geom/(tag+'.npz')) as data: sets.append({k:data[k] for k in ['vertices','triangles','colors']})
    for (tag,_),c in zip(rows,sets):
        with np.load(run/'outputs/surfaces'/(tag+'.npz')) as surface: c['colors']=surface['colors']
    mins=[];maxs=[]
    for c in sets:
        proj=c['vertices']@basis
        mins.append(proj.min(axis=(0,1)));maxs.append(proj.max(axis=(0,1)))
    lo=np.min(mins,axis=0);hi=np.max(maxs,axis=0)
    view=(min((W-42)/(hi[0]-lo[0]),(H-98)/(hi[1]-lo[1])),(hi+lo)/2)
    def frame(i):
        im=Image.new('RGB',(W*len(rows),H))
        for k,(_,label) in enumerate(rows):
            im.paste(draw_panel(sets[k],i,label,view),(W*k,0))
        return im
    out=media/(filename+'.mp4')
    ff=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W*len(rows)}x{H}','-framerate','30','-i','pipe:0','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    times=[0,15,29,44,59]
    sheet=Image.new('RGB',(W*len(rows),H*len(times)))
    for i in range(60):
        im=frame(i)
        ff.stdin.write(im.tobytes())
        if i in times: sheet.paste(im,(0,times.index(i)*H))
    ff.stdin.close()
    if ff.wait(): raise RuntimeError(out)
    sheet.save(media/(filename+'_keyframes.jpg'),quality=92)
for seed in (42,43):
    compare('Cow_walk_'+str(seed),[(f'Cow_walk_forward_base_{seed}',f'Cow | original FK | {seed}'),(f'Cow_walk_forward_chain_{seed}',f'Cow | foot chain | {seed}')])
    old='old' if seed==42 else 'base'
    compare('Pig_turn_'+str(seed),[(f'Pig_turn_around_{old}_{seed}',f'Pig | original text | {seed}'),(f'Pig_turn_around_prompt_{seed}',f'Pig | half-turn text | {seed}')])
compare('Sheep_text_42',[('Sheep_jump_up_old_42','Sheep | original text | 42'),('Sheep_jump_up_prompt_42','Sheep | landing text | 42')])
for seed in (42,43):
    old='old' if seed==42 else 'base'
    compare('Sheep_guided_'+str(seed),[(f'Sheep_jump_up_{old}_{seed}',f'Sheep | text only | {seed}'),(f'Sheep_jump_up_guided_{seed}',f'Sheep | 7 guided poses | {seed}')])
for seed in (42,43):
    old='old' if seed==42 else 'base'
    compare('Sheep_root_track_'+str(seed),[(f'Sheep_jump_up_{old}_{seed}',f'Sheep | text only | {seed}'),(f'Sheep_jump_up_roottrack_{seed}',f'Sheep | guided root track | {seed}')])
for seed in (42,43):
    old='old' if seed==42 else 'base'
    compare('Sheep_final_'+str(seed),[(f'Sheep_jump_up_{old}_{seed}',f'Sheep | original, text only | {seed}'),(f'Sheep_jump_up_chaintrack_{seed}',f'Sheep | foot chain + root track | {seed}')])
    compare('Sheep_factorial_'+str(seed),[(f'Sheep_jump_up_{old}_{seed}','Original / free'),(f'Sheep_jump_up_chain_{seed}','Chain / free'),(f'Sheep_jump_up_roottrack_{seed}','Original / root track'),(f'Sheep_jump_up_chaintrack_{seed}','Chain / root track')])
