# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import unittest
from zhilan.core import spec as S, precision, mesh_budget as M, pattern_build as P


class MeshBudget(unittest.TestCase):
    def setUp(self):
        self.spec = S.new_spec("mesh-budget")
        self.a = precision.add_shape(self.spec, "RECT", (-150, 0), 200, 100, name="A")
        self.b = precision.add_shape(self.spec, "RECT", (150, 0), 200, 100, name="B")

    def test_independent_sizes_and_area_change(self):
        s = M.plan(self.spec, [{"piece":self.a,"mesh":{"mode":"faces","faces":500}},
                               {"piece":self.b,"mesh":{"mode":"distance","mm":20}}])
        rows = M.summary(s, 6)
        self.assertAlmostEqual(rows[0]["estimated_faces"], 500, delta=2)
        self.assertEqual(rows[1]["effective_mm"], 20)
        self.assertNotIn("mesh_target_faces", self.spec["pieces"][0])
        actual, _ = P.build(s, 6)
        self.assertAlmostEqual(actual["h_by_piece"][0], rows[0]["effective_mm"])
        self.assertEqual(actual["h_by_piece"][1], 20)
        p = s["pieces"][0]
        old = M.distance_for(p, 6)
        for e in p["edges"]:
            e["pts"] = [[2*x, 2*y] for x,y in e["pts"]]
        self.assertGreater(M.distance_for(p, 6), old)

    def test_batch_is_atomic_and_validates_bool_duplicates(self):
        before = copy.deepcopy(self.spec)
        for updates in ([{"piece":self.a,"mesh":{"mode":"faces","faces":100}},
                         {"piece":"missing","mesh":{"mode":"inherit"}}],
                         [{"piece":self.a,"mesh":{"mode":"distance","mm":float("nan")}}],
                         [{"piece":self.a,"mesh":{"mode":"faces","faces":True}}],
                         [{"piece":self.a,"mesh":{"mode":"inherit"}}]*2):
            with self.assertRaises(ValueError):
                M.plan(self.spec, updates)
            self.assertEqual(self.spec, before)

    def test_reset_and_legacy(self):
        p = self.spec["pieces"][0]
        p["mesh_mm"] = 8.5
        self.assertEqual(M.distance_for(p, 6), 8.5)
        M.apply_setting(p, {"mode":"faces","faces":50})
        self.assertNotIn("mesh_mm", p)
        q = S.loads(S.dumps(self.spec))["pieces"][0]
        self.assertEqual(q["mesh_target_faces"],50)
        M.apply_setting(q, {"mode":"inherit"})
        self.assertEqual(M.distance_for(q, 6),6)

    def test_mixed_density_seam_keeps_stitches(self):
        self.spec["seams"].append({"id":"s", "a":{"piece":self.a,"from":["E2",0],"to":["E2",1],"dir":1},
                                    "b":{"piece":self.b,"from":["E4",1],"to":["E4",0],"dir":-1}})
        s = M.plan(self.spec, [{"piece":self.a,"mesh":{"mode":"distance","mm":4}},
                               {"piece":self.b,"mesh":{"mode":"distance","mm":20}}])
        data=M.summary(s,6)
        self.assertEqual(data[1]["finer_sewn_neighbors"],[self.a])
        pat, _ = P.build(s,6)
        self.assertEqual(len(pat["stitch"]),26)
        self.assertEqual(list(pat["h_by_piece"]),[4,20])
        self.assertEqual(len(set(pat["stitch"][:,1])),26)
        self.assertEqual(len(set(pat["stitch"][:,3])),26)

    def test_mirror_uses_finer(self):
        from zhilan.core import draft
        twin = draft.mirror_copy(self.spec, self.a)
        # mirror_copy returns the new piece name
        self.assertIn((self.a,twin),S.twins(self.spec))
        s = M.plan(self.spec, [{"piece":self.a,"mesh":{"mode":"distance","mm":4}},
                               {"piece":twin,"mesh":{"mode":"distance","mm":20}}])
        data={r["piece"]:r for r in M.summary(s,6)}
        self.assertEqual(data[twin]["effective_mm"],4)
        self.assertTrue(data[twin]["mirror_limited"])
        pat,_=P.build(s,6)
        by=dict(zip(pat["names"],pat["h_by_piece"]))
        self.assertEqual(by[twin],4)

if __name__ == "__main__":
    unittest.main()
