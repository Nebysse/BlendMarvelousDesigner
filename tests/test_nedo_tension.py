# SPDX-License-Identifier: GPL-3.0-or-later
"""Material weights are independent of paper dimensions and solver masses."""
import unittest
from types import SimpleNamespace

import numpy as np

from zhilan.solver.nedo.elastic import Elasticity, support_scales, tension_scales


def material(**options):
    flat = np.array([[0., 0.], [20., 0.], [0., 10.]] * 2)
    # Interleave face order to ensure weights come from the chart's owner.
    faces = np.array([[3, 4, 5], [0, 1, 2]])
    model = SimpleNamespace(
        dm_inverse=np.array([[[50., 0.], [0., 100.]]] * 2, dtype='f'),
        face_area=np.array([1., 2.], 'f'), vertex_area=np.ones(6, 'f'))
    cfg = dict(nedo_names=['sleeve', 'cuff'], **options)
    return Elasticity(cfg, {'flat': flat}, faces, np.repeat([0, 1], 3), model)


class TensionTest(unittest.TestCase):
    def test_default_and_invalid_materials(self):
        self.assertIsNone(tension_scales(['x'], {}))
        self.assertIsNone(tension_scales(['x'], {'x': 1.}))
        for bad in (None, [], {'unknown': 2}, *({'x': n} for n in
                    (True, -1, .99, 6.01, float('nan'), float('inf'), '6'))):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                tension_scales(['x'], bad)

    def test_support_uses_stronger_setting(self):
        names = ['sleeve', 'cuff', 'skirt']
        self.assertIsNone(support_scales(names, {}, 0.))
        self.assertIsNone(support_scales(names, {'sleeve': .3}, .5))
        support = support_scales(names, {'sleeve': 1., 'cuff': 0.}, .25)
        np.testing.assert_array_equal(support, [1., .25, .25])
        for bad in (None, [], {'unknown': .2}, *({'cuff': n} for n in
                    (True, -.1, 1.01, float('nan'), float('inf'), '0'))):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                support_scales(names, bad, 0.)

    def test_membrane_only(self):
        old = material()
        new = material(nedo_tension={'cuff': 6})
        np.testing.assert_array_equal(new.model.face_area, [6., 2.])
        np.testing.assert_array_equal(old.model.dm_inverse, new.model.dm_inverse)
        np.testing.assert_array_equal(old.model.vertex_area, new.model.vertex_area)
        self.assertFalse(new.counts)
        self.assertFalse(new._upload_grip)

    def test_recompile_and_layer_transfer(self):
        cfg = dict(nedo_tension={'cuff': 4.},
                   elastic=[dict(piece='cuff', ratio=.8, ke_scale=.6)])
        old = material(**cfg)
        # End of the ramp is capped even with a second, overlapping elastic.
        np.testing.assert_array_equal(old._ramps[0][2][1], [6.])
        old.model.face_area[0] = 6.
        new = material(**cfg)
        new.inherit(old, np.arange(2))
        np.testing.assert_array_equal(new.model.face_area, [6., 2.])
        new.params({})
        np.testing.assert_array_equal(new._ramps[0][2][1], [4.])
        np.testing.assert_array_equal(new._ramps[0][2][0], new.base[:1])
        new.params({'sleeve': .8})
        np.testing.assert_array_equal(new._ramps[0][2][1], [4., 2.])


if __name__ == '__main__':
    unittest.main()
