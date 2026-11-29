"""The expected photo's colour hint for metal (unlit steel came out the grey of the body, Nov 29).

    cd pipeline/2_inpainting/2.2c_picture_swap/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import expected_photo as ep  # noqa: E402


class Metal(unittest.TestCase):
    def test_steel_gets_its_own_colour(self):
        self.assertIn("blue-grey steel", ep.metal_colour("round steel shoulder armour plates"))
        self.assertIn("gold", ep.metal_colour("golden armour plates"))

    def test_other_things_stay_as_they_were(self):
        for change in ("short red boots", "a brown leather belt with a round golden buckle", "a straw hat"):
            self.assertEqual(ep.metal_colour(change), "")


if __name__ == "__main__":
    unittest.main()
