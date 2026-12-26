# SPDX-License-Identifier: GPL-3.0-or-later
"""Slower integration benchmark: build the repository's actual skirt and sew it on CPU."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import bpy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import zhilan
from zhilan import dress

def main():
    zhilan.register()
    with tempfile.TemporaryDirectory(prefix='zhilan_cpu_skirt_') as temp:
        path=Path(temp)/'skirt.blend'
        shutil.copyfile(ROOT/'examples/弧线半裙.blend',path)
        bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
        p=bpy.context.scene.zhilan
        p.nedo_backend='CPU';p.nedo_mode='QUICK';p.live_gravity=False;p.nedo_paper_rest=True
        info,_=dress.prepare(bpy.context,h=20.,live=True)
        job=Path(info['dir']);stage=job/'s1'
        cfg=json.loads((stage/'config.json').read_text())
        assert cfg['nedo_backend']=='CPU' and info['settings']['nedo_backend']=='CPU'
        cylinder=os.getenv('ZHILAN_CPU_CYLINDER')=='1'
        steps=90 if cylinder else 60
        if cylinder:
            n=48;theta=np.arange(n)*2*np.pi/n
            v=np.array([[.105*np.cos(t),.064*np.sin(t),z] for z in [.48,1.18] for t in theta])
            v=np.vstack([v,[0,0,.48],[0,0,1.18]])
            triangles=[]
            for i in range(n):
                j=(i+1)%n
                triangles.extend([(i,j,j+n),(i,j+n,i+n),(2*n,j,i),(2*n+1,i+n,j+n)])
            np.savez(job/'avatar.npz',body_co=v,body_tri=np.asarray(triangles,np.int32))
        code=('import sys; from nedo_live import run; '
              'run(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],max_steps=int(sys.argv[5]))')
        env=dict(os.environ,PYTHONPATH=str(ROOT/'zhilan/solver'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        env.pop('ZHILAN_FRAME_BUFFER',None)
        subprocess.run([sys.executable,'-c',code,str(job/'scene.idx.npz'),str(job/'avatar.npz'),
                        str(stage/'config.json'),str(stage),str(steps)],env=env,check=True,timeout=180)
        scene=np.load(job/'scene.idx.npz');frames=np.load(stage/'frames.npy')
        log=json.loads((stage/'run_log.json').read_text())
        e=scene['E_st'];f=scene['F'];x=frames[-1]*1000
        gap=np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)
        initial=np.linalg.norm(scene['Xinit'][e[:,0]]-scene['Xinit'][e[:,1]],axis=1)
        def area(v):
            return np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()
        ratio=float(area(x)/area(scene['Xinit']))
        assert np.isfinite(x).all() and gap.max()<1.5 and .85<ratio<1.15,(gap.max(),ratio)
        if cylinder:
            radial=np.sqrt((x[:,0]/105.)**2+(x[:,1]/64.)**2)
            assert radial.min()>=.997,radial.min()
            print('STATIC CYLINDER',int((radial<.997).sum()),'inside vertices',round(float(radial.min()),5),'min radial ratio')
        print('CPU SKIRT PASS',len(x),'verts',len(f),'triangles',len(e),'seams',
              'initial/final max gap mm',float(initial.max()),round(float(gap.max()),4),
              'area ratio',round(ratio,5),'mean ms/step',round(1000*np.mean(log['frame_s']),2))
    zhilan.unregister()
if __name__=='__main__':main()
