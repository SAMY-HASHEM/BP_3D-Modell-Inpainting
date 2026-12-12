"""The masking environment's own steps: what is put on the head keeps the face out of the mask.

    cd pipeline/3_masking/tests && python -m unittest discover -s .
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import make_mask  # noqa: E402


class TopOfHead(unittest.TestCase):
    def test_only_the_top_of_the_head_stays(self):  # Furia's bowler hat smeared the face (Nov 29)
        folder = tempfile.mkdtemp()
        head = np.random.default_rng(0).random((1000, 3)) * [1, 2, 1] + [0, 1, 0]  # y from 1 to 3
        np.save(os.path.join(folder, "part_points.npy"), head)
        np.save(os.path.join(folder, "part_piece.npy"), np.zeros(1000, int))
        make_mask.top_of_head(folder, lambda *a: None)
        kept = np.load(os.path.join(folder, "part_points.npy"))
        self.assertGreater(kept[:, 1].min(), 3 - make_mask.TOP * 2 - 0.01)
        self.assertEqual(len(np.load(os.path.join(folder, "part_piece.npy"))), len(kept))


if __name__ == "__main__":
    unittest.main()
