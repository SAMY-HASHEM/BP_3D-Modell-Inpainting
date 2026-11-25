"""Node 2.5b's change_check: a change inside the mask is seen, a model that stayed is "same", a change outside "spilled".

    cd pipeline/2_inpainting/2.5b_inversion/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import change_check  # noqa: E402


def block(extents, at=(0, 0, 0)):
    import trimesh
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(at)
    return np.asarray(m.subdivide_to_size(0.01).vertices)


class ChangeCheck(unittest.TestCase):
    def setUp(self):
        self.body = block((0.4, 1.0, 0.4), (0, 0.5, 0))
        g = np.stack(np.meshgrid(*[np.linspace(-0.3, 0.3, 80)] * 2, np.linspace(0.9, 1.2, 40), indexing="ij"), -1)
        self.mask = g.reshape(-1, 3)[:, [0, 2, 1]]  # a box over the top: x, y (up), z; dense, as cube_area makes it

    def test_a_hat_on_top(self):
        hat = np.concatenate([self.body, block((0.5, 0.15, 0.5), (0, 1.05, 0))])
        r = change_check.check(self.body, hat, self.mask)
        self.assertEqual(r["verdict"], "ok", r)
        self.assertLess(r["outside"], 0.05)

    def test_nothing_changed(self):
        r = change_check.check(self.body, self.body.copy(), self.mask)
        self.assertEqual(r["verdict"], "same", r)

    def test_the_rest_changed_too(self):
        wider = block((0.6, 1.0, 0.6), (0, 0.5, 0))
        r = change_check.check(self.body, wider, self.mask)
        self.assertEqual(r["verdict"], "spilled", r)


if __name__ == "__main__":
    unittest.main()
