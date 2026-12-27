# SPDX-License-Identifier: GPL-3.0-or-later
import json
import unittest

import numpy as np

from zhilan.solver.seam_conflicts import blocked_seams


class SeamConflicts(unittest.TestCase):
    def setUp(self):
        self.x = (
            np.array(
                [
                    [0, 0, -1],
                    [0, 0, 3],
                    [-5, -5, 0],
                    [5, -5, 0],
                    [5, 5, 0],
                    [-5, 5, 0],
                    [-5, -5, 2],
                    [0, 5, 2],
                    [5, -5, 2],
                ],
                float,
            )
            * 0.001
        )
        self.faces = [[2, 3, 4], [2, 4, 5], [6, 7, 8]]
        self.names = ["上衣", "袖子", "领片", "衬里"]

    def check(self, pairs, **kw):
        return blocked_seams(self.x, self.faces, pairs, [0, 1, 2, 6], self.names, **kw)

    def test_both_windings_shared_edge_and_original_indices(self):
        results = self.check([[0, 0], [0, 1], [1, 0]])
        self.assertEqual(json.loads(json.dumps(results)), results)
        self.assertEqual([r["blocker"] for r in results], ["领片", "衬里"] * 2)
        self.assertEqual([r["seam"] for r in results], [1, 1, 2, 2])
        self.assertEqual([r["face"] for r in results], [0, 2, 0, 2])
        self.assertEqual([r["gap_mm"] for r in results], [4.0] * 4)
        self.assertEqual((results[0]["piece_a"], results[0]["piece_b"]), ("上衣", "袖子"))
        np.testing.assert_allclose([r["fraction"] for r in results], [0.25, 0.75, 0.75, 0.25])

    def test_short_stitches_and_contacts_at_endpoints(self):
        self.x[:2, 2] = [-0.0002, 0.0002]
        self.assertEqual(self.check([[0, 1]]), [])
        self.assertEqual(len(self.check([[0, 1]], tolerance=0.00025)), 1)
        self.x[:2, 2] = [0.0, 0.002]
        self.assertEqual(self.check([[0, 1]], tolerance=0.00025), [])

    def test_domain_and_singular_faces(self):
        self.assertEqual(self.check([]), [])
        self.assertEqual(blocked_seams(self.x, self.faces, [[0, 1]], [0, 1], ["上衣", "袖子"]), [])
        self.faces = [[2, 2, 3], [2, 3, 7]]
        self.assertEqual(self.check([[0, 1]]), [])
        with self.assertRaises(ValueError):
            self.check([[0, -1]])


if __name__ == "__main__":
    unittest.main()
