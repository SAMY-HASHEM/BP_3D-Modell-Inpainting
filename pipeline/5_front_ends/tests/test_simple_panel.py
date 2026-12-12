"""The simple panel (Dec 7): a draft edit to paint on, Make with one prompt (the whole chain, run.json auto), the
loop (the next draft from a result) and the history (a draft from any earlier step).

    cd pipeline/5_front_ends/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import inpainting_page as page  # noqa: E402


class SimplePanel(unittest.TestCase):
    def setUp(self):
        import trimesh
        self.old = page.ROOT
        page.ROOT = tempfile.mkdtemp()
        self.name = "robot"
        project = os.path.join(page.ROOT, self.name)
        os.makedirs(os.path.join(project, "base_3d"))
        with open(os.path.join(project, "inpainting.json"), "w") as f:
            json.dump({"name": self.name, "start": "model", "sources": [], "parts": []}, f)
        self.base = os.path.join(project, "base_3d", "shape.glb")
        trimesh.creation.icosphere().export(self.base)

    def tearDown(self):
        page.ROOT = self.old

    def paint(self, edit):
        page.edit_paint(self.name, edit, [{"colour": "red", "radius": 0.2, "points": [[0.0, 1.0, 0.0]]}])

    def test_draft_make_and_loop(self):
        edit = page.edit_draft(self.name)
        state = page.edits_state(self.name)[-1]
        self.assertTrue(state["draft"])
        self.assertEqual(state["stage"], "placed")  # paintable at once; the worker leaves a draft alone
        self.assertFalse(os.path.isfile(os.path.join(page.edit_folder(self.name, edit), "run.json")))
        with self.assertRaises(ValueError):  # nothing painted yet
            page.edit_start(self.name, edit, "a knight helmet")
        self.paint(edit)
        with self.assertRaises(ValueError):  # no prompt
            page.edit_start(self.name, edit, "  ")
        page.edit_start(self.name, edit, "a knight helmet", kind="add")
        folder = page.edit_folder(self.name, edit)
        request = json.load(open(os.path.join(folder, "request.json")))
        self.assertEqual((request["change"], request["kind"], request["draft"], request["simple"]), ("a knight helmet", "add", False, True))
        self.assertEqual(json.load(open(os.path.join(folder, "run.json")))["auto"], True)  # the whole chain, no stop
        with self.assertRaises(ValueError):  # the paint stays while it is made
            self.paint(edit)
        with self.assertRaises(ValueError):  # no new draft while one is made
            page.edit_draft(self.name)
        # made and taken over: the next draft starts from its result (the loop)
        os.remove(os.path.join(folder, "run.json"))
        result = os.path.join(folder, "edited.glb")
        open(result, "wb").write(open(self.base, "rb").read())
        json.dump({"accepted": True, "model": result}, open(os.path.join(folder, "result.json"), "w"))
        second = page.edit_draft(self.name)
        self.assertNotEqual(second, edit)
        self.assertEqual(json.load(open(os.path.join(page.edit_folder(self.name, second), "request.json")))["model"], result)
        # the history: a draft from the model as uploaded; the unused draft before it goes to the trash
        third = page.edit_draft(self.name, "base")
        self.assertEqual(len(os.listdir(os.path.join(page.ROOT, self.name, "trash"))), 1)  # the unused draft, kept there
        req = json.load(open(os.path.join(page.edit_folder(self.name, third), "request.json")))
        self.assertEqual((req["model"], req["from"]), (self.base, "base"))
        self.assertEqual([e["id"] for e in page.edits_state(self.name)], [edit, third])

    def test_you_decide(self):
        """A simple-panel result waits for the user (Dec 12): the judges only advise; Keep it makes it the model the
        next draft starts from, Try again (not kept) goes back to the model before, even when the judges passed it."""
        edit = page.edit_draft(self.name)
        self.paint(edit)
        page.edit_start(self.name, edit, "a knight helmet")
        folder = page.edit_folder(self.name, edit)
        os.remove(os.path.join(folder, "run.json"))
        made = os.path.join(folder, "edited.glb")
        open(made, "wb").write(open(self.base, "rb").read())
        json.dump({"accepted": True, "await_user": True, "model": made}, open(os.path.join(folder, "result.json"), "w"))
        draft = page.edit_draft(self.name)  # not decided yet: not the model to go on from, though the judges passed it
        self.assertEqual(json.load(open(os.path.join(page.edit_folder(self.name, draft), "request.json")))["model"], self.base)
        page.edit_decide(self.name, edit, False)  # Try again
        self.assertFalse(json.load(open(os.path.join(folder, "result.json")))["kept"])
        draft = page.edit_draft(self.name)
        self.assertEqual(json.load(open(os.path.join(page.edit_folder(self.name, draft), "request.json")))["model"], self.base)
        page.edit_decide(self.name, edit, True)  # Keep it (a judged-down result can be kept the same way)
        draft = page.edit_draft(self.name)
        self.assertEqual(json.load(open(os.path.join(page.edit_folder(self.name, draft), "request.json")))["model"], made)
        self.assertTrue(os.path.isfile(os.path.join(page.ROOT, self.name, "parts", "02_character", "model.glb")))
        with self.assertRaises(ValueError):  # a draft has no result to keep
            page.edit_decide(self.name, draft, True)


if __name__ == "__main__":
    unittest.main()
