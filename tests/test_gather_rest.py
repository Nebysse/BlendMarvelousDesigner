# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from types import SimpleNamespace
import numpy as np
from zhilan.core import gather, spec as S, precision
from zhilan.solver.cpu_preview import CPUPreview, radial_surface_limit
from test_cpu_preview import scene_two, config, EMPTY

class GatherTest(unittest.TestCase):
    def test_only_authored_long_edge(self):
        s=S.new_spec("gather")
        a=precision.add_shape(s,"RECT",(0,0),10,10,name="base")
        b=precision.add_shape(s,"RECT",(30,0),20,10,name="flounce")
        s["seams"]=[{"id":"s","a":{"piece":a,"from":["E1",0],"to":["E1",1],"dir":1},
                     "b":{"piece":b,"from":["E1",0],"to":["E1",1],"dir":1}}]
        with self.assertRaises(ValueError):gather.set_side(s,"s","a")
        gather.set_side(s,"s","b")
        flat=np.array([[0,0],[10,0],[0,10],[20,0],[40,0],[20,10]])
        arrays=SimpleNamespace(names=[a,b],offsets=[0,3],flat=flat,
                     triangles=np.array([[0,1,2],[3,4,5]]),stitches=np.array([[0,3],[1,4]]))
        pat={"stitch_seam":np.array(["s","s"])}
        self.assertEqual(gather.edges(s,pat,arrays),[[3,4,10.]])
        gather.set_side(s,"s","none")
        self.assertEqual(gather.edges(s,pat,arrays),[])

    def test_cpu_rest_only_authored_top_edges(self):
        sc=scene_two()
        with CPUPreview(sc,EMPTY,config(gather_rest_edges=[[35,40,6.0]])) as s:
            i=next(i for i,e in enumerate(s.edges.pairs) if tuple(e)==(35,40))
            self.assertAlmostEqual(s.edges.rest[i],.006)
            self.assertEqual(s.diagnostics["gathered_seam_edges"],1)
        with self.assertRaises(ValueError):
            CPUPreview(sc,EMPTY,config(gather_rest_edges=[[35,36,6.0]]))

    def test_radial_no_hit_and_outward_surface(self):
        tri=np.array([[[.1,-.03,0],[.1,.03,0],[.1,.03,1]],[[.1,-.03,0],[.1,.03,1],[.1,-.03,1]]])
        x=np.array([[.05,0,.5],[-.05,0,.5],[.05,0,1.5]])
        ds=radial_surface_limit(x,tri,[0,0])
        self.assertAlmostEqual(ds[0],.1)
        self.assertTrue(np.isneginf(ds[1:]).all())

if __name__=="__main__":unittest.main()
