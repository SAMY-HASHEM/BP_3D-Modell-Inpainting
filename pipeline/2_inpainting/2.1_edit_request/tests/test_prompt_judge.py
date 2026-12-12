"""Node 2.1's prompt judge without the vision AI: pairs are two objects; worn onto the body is an addition.

    cd pipeline/2_inpainting/2.1_edit_request/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import prompt_judge as pj  # noqa: E402


class Words(unittest.TestCase):
    def judged(self, part, change):
        folder = tempfile.mkdtemp()
        with open(os.path.join(folder, "request.json"), "w") as f:
            json.dump({"part": part, "change": change, "model": "x.glb"}, f)
        return pj.judge(folder, ai=False, report=lambda *_: None)

    def test_counts(self):
        self.assertEqual(self.judged("feet", "short red boots")["objects"], 2)
        self.assertEqual(self.judged("hands", "black leather gloves")["boxes"], 2)
        self.assertEqual(self.judged("head", "a straw hat")["points"], 1)
        self.assertEqual(self.judged("right hand", "a hand holding a knife")["objects"], 1)

    def test_worn_onto_the_body_is_added(self):
        self.assertEqual(self.judged("head", "a straw hat")["kind"], "add")
        self.assertEqual(self.judged("feet", "boots")["kind"], "add")
        self.assertEqual(self.judged("boots", "red sneakers")["kind"], "change")  # a thing becomes another thing


if __name__ == "__main__":
    unittest.main()
