"""The judge after inpainting: kept is measured on every side with an expected photo, the lowest counts (from behind
alone Furia's cape passed with its front smeared, Nov 30). The renders and measures stand in, so no GPU is needed.

    cd pipeline/2_inpainting/2.3b_inversion/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import result_judge  # noqa: E402


class NoFinder:
    def find(self, *a):
        return None, None


def edit_folder():
    folder = tempfile.mkdtemp()
    json.dump({"model": "original.glb", "part": "back", "change": "a cape"}, open(os.path.join(folder, "request.json"), "w"))
    json.dump({"views": [{"view": [180, 0], "before": "before.png", "after": "after.png"},
                         {"view": [270, 0], "before": "before_side.png", "after": "after_side.png"}]},
              open(os.path.join(folder, "photos.json"), "w"))
    for name in ("after.png", "after_side.png"):
        Image.new("RGB", (64, 64), (128, 128, 128)).save(os.path.join(folder, name))
    np.save(os.path.join(folder, "mask_points.npy"), np.zeros((4, 3)))
    return folder


def render(model, view, size, frame=None):
    return Image.new("RGBA", (size, size)), (lambda p: np.zeros((len(p), 3)))


class EverySide(unittest.TestCase):
    def run_judge(self, kept_by_view):
        calls = iter(kept_by_view)
        with mock.patch.object(result_judge, "rgba", render), \
                mock.patch("edit_judge.measure_side", lambda *a, **k: {"kept": next(calls), "part": 70, "like": 70, "psnr": 30}):
            return result_judge.judge(edit_folder(), "made.glb", finder=NoFinder())

    def test_the_side_photo_can_fail_it(self):
        r = self.run_judge([100, 60])  # fine from behind, the front smeared on the side photo
        self.assertEqual((r["verdict"], r["kept"], r["kept_sides"]), ("redo", 60, [100, 60]))

    def test_both_sides_kept_passes(self):
        self.assertEqual(self.run_judge([98, 95])["verdict"], "pass")


if __name__ == "__main__":
    unittest.main()
