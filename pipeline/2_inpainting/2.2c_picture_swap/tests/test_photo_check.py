"""The expected photo's check: where the figure's own left or right part must be on the photo.

    cd pipeline/2_inpainting/2.2c_picture_swap/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import photo_check as pc  # noqa: E402


class Side(unittest.TestCase):
    def test_from_the_front_her_right_is_on_the_left(self):
        self.assertEqual(pc.picture_side("right hand", (0, 0)), "left")
        self.assertEqual(pc.picture_side("the left boot", (0, 0)), "right")

    def test_from_behind_as_she_sees_it(self):
        self.assertEqual(pc.picture_side("right hand", (180, 0)), "right")

    def test_from_the_side_or_no_side_word_nothing_to_check(self):
        self.assertIsNone(pc.picture_side("right hand", (90, 0)))
        self.assertIsNone(pc.picture_side("feet", (0, 0)))
        self.assertIsNone(pc.picture_side("bright hat", (0, 0)))


if __name__ == "__main__":
    unittest.main()


class MeasuredSide(unittest.TestCase):  # the AI said "left" for a knife on the picture's right (the robot, Dec 2)
    def figure(self):
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (200, 200), (128, 128, 128))
        ImageDraw.Draw(im).rectangle([70, 20, 130, 190], fill=(90, 40, 60))
        return im

    def test_a_change_on_the_right(self):
        from PIL import ImageDraw
        before, after = self.figure(), self.figure()
        ImageDraw.Draw(after).rectangle([128, 100, 160, 150], fill=(220, 200, 150))
        self.assertEqual(pc.measured_side(before, after), "right")

    def test_a_change_on_the_left(self):
        from PIL import ImageDraw
        before, after = self.figure(), self.figure()
        ImageDraw.Draw(after).rectangle([40, 100, 72, 150], fill=(220, 200, 150))
        self.assertEqual(pc.measured_side(before, after), "left")

    def test_too_little_to_say(self):
        before = self.figure()
        self.assertIsNone(pc.measured_side(before, before.copy()))
