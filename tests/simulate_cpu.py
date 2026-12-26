# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender -b --factory-startup --python-exit-code 1 --python tests/simulate_cpu.py.

Exercise the same pattern builder, indexed input, standalone worker, stop request,
and recorded frames used by the real Start Simulation button.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import bpy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tests'))
from simulate import build_sample
import zhilan

def main():
    zhilan.register()
    props=bpy.context.scene.zhilan
    props.nedo_backend='CPU'
    assert props.nedo_backend=='CPU'
    mesh=build_sample()
    with tempfile.TemporaryDirectory() as folder:
        job=Path(folder);stage=job/'s1';stage.mkdir()
        np.savez(job/'scene.idx.npz',Xinit=mesh.initial,F=mesh.triangles,offs=mesh.offsets,
                 E_st=mesh.stitches,flat=mesh.flat)
        np.savez(job/'avatar.npz',body_co=np.empty((0,3)),body_tri=np.empty((0,3),dtype=np.int32))
        cfg=dict(live=True,nedo_mode='BALANCED',nedo_backend=props.nedo_backend,fps=60,
                 nedo_names=mesh.names,nedo_paper_rest=True,gravity_z=0,
                 frozen_pieces=[mesh.names[0]],live_keep=dict(all=True))
        (stage/'config.json').write_text(json.dumps(cfg),encoding='utf8')
        cmd=[sys.executable,str(ROOT/'zhilan/solver/run_stages.py'),str(job/'scene.idx.npz'),str(job/'avatar.npz'),str(stage)]
        t0=time.monotonic()
        env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        env.pop('ZHILAN_FRAME_BUFFER',None)
        proc=subprocess.Popen(cmd,env=env)
        try:
            while time.monotonic()-t0<60:
                if proc.poll() is not None:raise RuntimeError((stage/'stdout.txt').read_text())
                try:
                    k=int((stage/'progress.txt').read_text().split()[0])
                except (OSError,ValueError,IndexError):k=0
                if k>=40:break
                time.sleep(.1)
            else:raise RuntimeError('CPU worker timeout')
            (stage/'stop').touch()
            assert proc.wait(timeout=20)==0,(stage/'stdout.txt').read_text()
            assert (stage/'stop_seen').is_file()
            log=json.loads((stage/'run_log.json').read_text())
            frames=np.load(stage/'frames.npy',allow_pickle=False)
            assert log['backend']=='CPU' and not log['nedo']['gpu_only'] and log['transport']=='file'
            assert frames.shape[1:]==mesh.initial.shape and len(frames)>=41
            np.testing.assert_allclose(frames[0]*1000,mesh.initial,atol=1e-4)
            np.testing.assert_allclose(frames[-1,:mesh.offsets[1]]*1000,mesh.initial[:mesh.offsets[1]],atol=1e-4)
            a,b=mesh.stitches.T
            gap=float(np.linalg.norm(frames[-1,a]-frames[-1,b],axis=1).max()*1000)
            assert gap<1.,gap
            print('CPU BLENDER WORKER PASS',len(mesh.initial),'verts',len(mesh.triangles),'tris',
                  len(a),'stitches','gap_mm',round(gap,4),'frames',len(frames),
                  'ms/frame',round(1000*np.mean(log['frame_s']),2))
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=10)
    zhilan.unregister()

if __name__=='__main__':main()
