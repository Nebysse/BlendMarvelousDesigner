# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU worker contract: no Blender, OpenCL, or compiled binaries required."""
import unittest
import numpy as np
from zhilan.solver.cpu_preview import CPUPreview

def scene_two():
    # Two 40 x 60 mm panels with 10 mm spacing between points and 20 mm seam gap.
    def panel(x0):
        p=np.array([[x0+i*10,j*10,0] for j in range(7) for i in range(5)],float)
        f=[]
        for j in range(6):
            for i in range(4):
                k=j*5+i
                f.extend(((k,k+1,k+6),(k,k+6,k+5)))
        return p,np.asarray(f,np.int32)
    a,fa=panel(-50); b,fb=panel(10)
    p=np.concatenate((a,b))
    return dict(Xinit=p,F=np.concatenate((fa,fb+len(a))),offs=np.array([0,len(a)]),
                E_st=np.array([[j*5+4,len(a)+j*5] for j in range(7)]),flat=p[:,:2])

def config(**kw):
    return dict(dict(live=True,nedo_mode='BALANCED',nedo_names=['left','right'],
                     nedo_backend='CPU',fps=60,gravity_z=0,nedo_paper_rest=True,
                     frozen_pieces=['left']),**kw)

EMPTY=dict(body_co=np.empty((0,3)),body_tri=np.empty((0,3),np.int32))

class TestCPUPreview(unittest.TestCase):
    def test_sew_fixed_panel(self):
        scene=scene_two()
        with CPUPreview(scene,EMPTY,config()) as s:
            self.assertEqual(s.diagnostics['backend'],'CPU')
            a,b=scene['E_st'].T
            for i in range(60):
                out=s.step()*1000
                self.assertTrue(np.isfinite(out).all())
                np.testing.assert_allclose(out[:35],scene['Xinit'][:35],atol=1e-4)
            self.assertLess(np.linalg.norm(out[a]-out[b],axis=1).max(),1.)
            t=out[scene['F']]
            area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
            self.assertGreater(area.min(),1.)
            self.assertTrue(.8 < area.sum()/4800 < 1.2)
    def test_gravity_and_floor(self):
        sc=scene_two()
        sc['Xinit'][:,2]=35
        sc['E_st']=np.empty((0,2),int)
        floor=dict(body_co=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float),
                   body_tri=np.array([[0,1,2],[0,2,3]]))
        with CPUPreview(sc,floor,config(gravity_z=-9.81,frozen_pieces=[],body_gap=.002)) as s:
            for _ in range(60): out=s.step()
            self.assertLess(out[:,2].max(),.015)
            self.assertGreaterEqual(out[:,2].min(),.0018)
    def test_layers_activation(self):
        sc=scene_two()
        with CPUPreview(sc,EMPTY,config(nedo_sequential=True,layers={'left':0,'right':1},
            nedo_layer_delay=3,nedo_wait_fit=False,nedo_freeze_done=True,frozen_pieces=[])) as s:
            for _ in range(3): out=s.step()
            np.testing.assert_allclose(out[35:],s.start[35:],atol=1e-7)
            s.prepare_step();self.assertEqual([r['level'] for r in s.transitions],[0,1])
            held=out[:35].copy()
            for _ in range(20): out=s.step()
            np.testing.assert_allclose(out[:35],held,atol=1e-7)
            self.assertLess(np.linalg.norm(out[sc['E_st'][:,0]]-out[sc['E_st'][:,1]],axis=1).max(),.003)
    def test_self_collision_two_layers(self):
        sc=scene_two()
        sc['Xinit'][35:]=sc['Xinit'][:35]+[0,0,15]
        sc['flat'][35:]=sc['flat'][:35]
        sc['E_st']=np.empty((0,2),int)
        with CPUPreview(sc,EMPTY,config(gravity_z=-9.81)) as s:
            for _ in range(30): out=s.step()
            self.assertGreaterEqual(out[35:,2].min(),.00038)
            self.assertLess(out[35:,2].max(),.002)
            np.testing.assert_allclose(out[:35],s.start[:35],atol=1e-7)
    def test_grab_live_freeze(self):
        sc=scene_two();sc['E_st']=np.empty((0,2),int)
        with CPUPreview(sc,EMPTY,config()) as s:
            idx=40
            start=s.start[idx].copy()
            s.grab(dict(verts=[idx],target=(start+[0,0,.025]).tolist(),origin=start.tolist(),id=1))
            for _ in range(8): out=s.step()
            self.assertGreater(out[idx,2],.005)
            s.grab(None);s.params(dict(frozen=['left','right']))
            held=out.copy()
            for _ in range(5):out=s.step()
            np.testing.assert_allclose(out,held,atol=1e-7)
    def test_elastic_ratio(self):
        sc=scene_two();sc['E_st']=np.empty((0,2),int)
        with CPUPreview(sc,EMPTY,config(elastic=[dict(piece='right',ratio=.8)])) as s:
            for _ in range(60):out=s.step()
            width=np.linalg.norm(out[39]-out[35])
            self.assertLess(width,.035)
            self.assertGreater(width,.029)
    def test_wrong_config(self):
        with self.assertRaises(ValueError):
            CPUPreview(scene_two(),EMPTY,config(nedo_tack=True))
