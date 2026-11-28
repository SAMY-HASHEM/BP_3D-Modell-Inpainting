"""Which vision model is loaded, and how compressed: the 30B-A3B in 8-bit on the A40, in 4-bit on an RTX 3090.

    cd pipeline/1_model_generation/1.1_views/tests && python -m unittest discover -s .
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import organise_pictures as op  # noqa: E402


def card(gb):
    return mock.patch.object(op.torch.cuda, "get_device_properties", return_value=mock.Mock(total_memory=gb * 1e9))


class Bits(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("VISION_BITS", None)

    def tearDown(self):
        self.env.stop()

    def test_the_30b_on_each_card(self):
        with card(44.4):  # the uni server's A40
            self.assertEqual(op.bits_for(op.BIG, cpu=False), 8)
        with card(24):  # an RTX 3090
            self.assertEqual(op.bits_for(op.BIG, cpu=False), 4)

    def test_the_8b_stays_as_it_is(self):
        with card(24):
            self.assertEqual(op.bits_for("Qwen/Qwen3-VL-8B-Instruct", cpu=False), 16)

    def test_a_setting_wins(self):
        os.environ["VISION_BITS"] = "4"
        with card(44.4):
            self.assertEqual(op.bits_for(op.BIG, cpu=False), 4)


if __name__ == "__main__":
    unittest.main()
