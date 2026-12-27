# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU worker contract: no Blender, OpenCL, or compiled binaries required."""
import unittest
import numpy as np
from zhilan.solver.cpu_preview import CPUPreview, closest_pair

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
    @staticmethod
    def layers():
        p=np.array([[-100,-100,0],[100,-100,0],[100,100,0],[-100,100,0],
                    [-10,-7,5],[10,-7,5],[0,12,5]],float)
        return dict(Xinit=p,flat=p[:,:2],offs=np.array([0,4]),E_st=[],
                    F=np.array([[0,1,2],[0,2,3],[4,5,6]]))

    def test_drag_against_frozen_panel(self):
        for mode in ('QUICK','BALANCED'):
            with self.subTest(mode=mode), CPUPreview(self.layers(),EMPTY,config(nedo_mode=mode)) as s:
                for i in range(1,21):
                    s.grab(dict(verts=[4,5,6],origin=[0,0,.005],target=[0,0,.005-.001*i],id=1))
                    out=s.step()
                    self.assertGreaterEqual(out[4:,2].min(),.00039)
                s.grab(None)
                np.testing.assert_allclose(s.step()[:4],s.start[:4])

    def test_release_no_throw_or_pin(self):
        positions=[]
        for mode in ('QUICK','BALANCED'):
            sc=self.layers()
            sc['Xinit'][:4,2]=-500
            with CPUPreview(sc,EMPTY,config(nedo_mode=mode)) as s:
                s.grab(dict(verts=[4,5,6],origin=[0,0,.005],target=[0,0,-.015],id=1))
                z=s.step()[4:,2].mean()
                self.assertLess(z,0.)
                positions.append(z)
                s.grab(None)
                self.assertLess(np.abs(s.step()[4:,2]-z).max(),.0001)
                s.params(dict(gravity=True))
                self.assertLess(s.step()[4:,2].max(),z-.0005)
        self.assertAlmostEqual(*positions,delta=.0001)

    def test_fast_crossing_and_oblique_miss(self):
        with CPUPreview(self.layers(),EMPTY,config(nedo_mode='QUICK')) as s:
            s.v[4:,2]=-4.
            self.assertGreaterEqual(s.step()[4:,2].min(),.00039)
        sc=self.layers()
        sc['Xinit'][4:,0]+=200.
        with CPUPreview(sc,EMPTY,config(nedo_mode='QUICK')) as s:
            s.v[4:,2]=-4.
            self.assertLess(s.step()[4:,2].max(),-.02)

    def test_crossed_edges_without_vertex_contact(self):
        # Two narrow perpendicular strips. All six vertices miss the other face.
        p=np.array([[-60,-2,0],[60,-2,0],[60,2,0],
                    [-2,-60,5],[-2,60,5],[2,60,5]],float)
        sc=dict(Xinit=p,flat=p[:,:2],offs=np.array([0,3]),E_st=[],
                F=np.array([[0,1,2],[3,4,5]]))
        with CPUPreview(sc,EMPTY,config(nedo_mode='QUICK')) as s:
            s.v[3:,2]=-4.
            self.assertGreater(s.step()[3:,2].mean(),0.)

    def test_body_sweep_beyond_finite_face(self):
        # The trajectory crosses the floor. The final point is off its edge.
        sc=self.layers()
        floor=dict(body_co=np.array([[-.1,-.1,0],[.02,-.1,0],[.02,.1,0],[-.1,.1,0]]),
                   body_tri=np.array([[0,1,2],[0,2,3]]))
        sc['Xinit'][:4,2]=-500
        with CPUPreview(sc,floor,config(nedo_mode='QUICK')) as s:
            s.v[4:]=[6.,0.,-4.]
            out=s.step()
            self.assertGreaterEqual(out[4,2],.00199)
            self.assertGreater(out[4,0],.02)

    def test_contact_next_to_hard_pin_is_bounded(self):
        # A frozen vertex hits the pinned edge. The free opposite vertex has
        # almost zero leverage and must not be pushed metres away in one step.
        p=np.array([[0,.001,.1],[0,-20,.1],[10,-20,.1],
                    [-20,0,0],[20,0,0],[0,20,0]],float)
        sc=dict(Xinit=p,flat=p[:,:2],offs=np.array([0,3]),E_st=[],
                F=np.array([[0,1,2],[3,4,5]]))
        with CPUPreview(sc,EMPTY,config(pins=[dict(verts=[3,4])])) as s:
            self.assertLess(np.linalg.norm(s.step()[5]-s.start[5]),.005)

    def test_body_contact_preserves_unopposed_sliding(self):
        sc=self.layers()
        sc['Xinit'][:4,2]=-500
        sc['Xinit'][4:,2]=2
        floor=dict(body_co=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float),
                   body_tri=np.array([[0,1,2],[0,2,3]]))
        with CPUPreview(sc,floor,config(nedo_mode='QUICK',gravity_z=-9.81)) as s:
            s.v[4:,0]=1.
            s.step()
            self.assertGreater(s.v[4:,0].min(),.75)
            self.assertLess(np.abs(s.v[4:,2]).max(),1e-5)

    def test_scale_independent_projection(self):
        for scale in (.0009,.009,9.):
            tri=scale*np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
            center=tri.mean(axis=0)
            q,bary,d2=closest_pair(center,tri)
            self.assertLess(d2,1e-24)
            np.testing.assert_allclose(bary,1/3)
            np.testing.assert_allclose(q,center)

    def test_density_and_distant_frozen_piece(self):
        def unfold(rho,extra):
            x=np.array([[0,0,0],[20,0,0],[0,20,0],[0,-20,0]],float)
            f=np.array([[0,1,2],[1,0,3]])
            if extra:
                x=np.vstack((x,x+[500,0,0]))
                f=np.vstack((f,f+4))
            flat=x[:,:2].copy()
            x[3]=[0,0,20]
            sc=dict(Xinit=x,flat=flat,offs=np.array([0,4] if extra else [0]),F=f,E_st=[])
            cfg=config(nedo_names=['a','b'] if extra else ['a'],pins=[dict(verts=[0,1,2])],
                       frozen_pieces=['b'] if extra else [],density=rho,fabric_pieces={'b':dict(rho=.35)})
            with CPUPreview(sc,EMPTY,cfg) as s:
                return s.step()[3]
        light=unfold(.05,False)
        np.testing.assert_allclose(light,unfold(.05,True),atol=1e-8)
        self.assertGreater(np.linalg.norm(light-unfold(.2,False)),.0001)

    def test_directional_elastic_can_return_from_neutral(self):
        cfg=config(elastic=[dict(piece='right',ratio=.75,dir=[1,0])])
        with CPUPreview(scene_two(),EMPTY,cfg) as s:
            expected=s.elastic_target.copy()
            s.params(dict(elastic={'right':1.}))
            np.testing.assert_allclose(s.elastic_target,s.base_lengths)
            s.params(dict(elastic={'right':.75}))
            np.testing.assert_allclose(s.elastic_target,expected)

    def test_material_and_support_are_local(self):
        sc=scene_two()
        sc['E_st']=[]
        cfg=config(frozen_pieces=[],gravity_z=-9.81,nedo_piece_support={'right':1.},
                   nedo_tension={'right':2.})
        with CPUPreview(sc,EMPTY,cfg) as s:
            for _ in range(5):out=s.step()
            self.assertGreater(out[35:,2].mean(),out[:35,2].mean()+.0005)
            left=s.part[s.edges.pairs[:,0]]==0
            np.testing.assert_allclose(s.edges.compliance[left],2*s.edges.compliance[~left])

    def test_signed_hinge_rest_preserves_fold_direction(self):
        x=np.array([[0,0,0],[20,0,0],[0,20,0],[0,-18,8]],float)
        sc=dict(Xinit=x,flat=x[:,:2],F=np.array([[0,1,2],[1,0,3]]),offs=np.array([0]),E_st=[])
        cfg=config(nedo_names=['a'],frozen_pieces=[],pins=[dict(verts=[0,1,2])],nedo_paper_rest=False)
        with CPUPreview(sc,EMPTY,cfg) as s:
            s.x[3,2]*=-1
            z=s.x[3,2]
            for _ in range(3):s.step()
            self.assertGreater(s.x[3,2],z+.0001)

    def test_shared_seam_junction_is_solved_together(self):
        panels=[np.array([[x,0,0],[x+8,0,0],[x,8,0]],float) for x in (0,12,25)]
        x=np.vstack(panels)
        sc=dict(Xinit=x,flat=x[:,:2],offs=np.array([0,3,6]),F=np.arange(9).reshape(3,3),
                E_st=np.array([[0,3],[3,6]]))
        cfg=config(nedo_names=['a','b','c'],frozen_pieces=['a'],nedo_mode='QUICK')
        with CPUPreview(sc,EMPTY,cfg) as s:
            out=s.step()
            np.testing.assert_allclose(out[[3,6]],0.,atol=1.e-6)
            np.testing.assert_array_equal(out[:3],s.start[:3])

    def test_body_friction_does_not_split_free_stitches(self):
        sc=scene_two()
        sc['Xinit'][:,2]=1
        floor=dict(body_co=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float),
                   body_tri=np.array([[0,1,2],[0,2,3]]))
        with CPUPreview(sc,floor,config(gravity_z=-9.81,frozen_pieces=[])) as s:
            out=s.step()
            a,b=s.seams.T
            self.assertLess(np.linalg.norm(out[a]-out[b],axis=1).max(),1.e-6)
            self.assertGreaterEqual(out[:,2].min(),.00199)

    def test_pinned_strip_rejects_large_impulse(self):
        x=np.array([[i*10,j*10,0] for i in range(36) for j in range(2)],float)
        f=np.array([[i,i+1,i+2] for i in range(len(x)-2)])
        sc=dict(Xinit=x,flat=x[:,:2],offs=np.array([0]),F=f,E_st=[])
        cfg=config(nedo_names=['a'],frozen_pieces=[],pins=[dict(verts=[0,1])],nedo_mode='QUICK')
        with CPUPreview(sc,EMPTY,cfg) as s:
            s.v[2:,0]=5.
            out=s.step()
            self.assertLess(out[10,0],.06)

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
