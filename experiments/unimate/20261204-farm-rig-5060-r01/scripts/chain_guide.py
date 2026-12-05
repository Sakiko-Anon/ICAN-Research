from pathlib import Path
import json
import numpy as np
run=Path(__file__).resolve().parents[1]
dest=run/'inputs/SheepChain'
a=np.load(dest/'cond.npy',allow_pickle=True).item()['Sheep']
g=np.load(run/'inputs/Sheep/motions/Sheep-anchor.npz')
root=g['global_positions'][:,0:1]
p=a['tpos_first_frame']
pos=root+p[None]-p[None,0:1]
assert abs(pos[:,:,1].min()-g['global_positions'][:,:,1].min())<1e-7
assert np.allclose(pos[:,0],root[:,0])
(dest/'motions').mkdir()
np.savez(dest/'motions/Sheep-anchor.npz',global_positions=pos,local_rotations=np.tile(a['tpos_local_rotations'][None],(len(root),1,1)),root_facing_quat=g['root_facing_quat'],fps=30)
(run/'inputs/chain_cases.json').write_text(json.dumps([dict(asset=str(dest),id='jump_up',clip='anchor',prompt='A sheep jumps up.')]))