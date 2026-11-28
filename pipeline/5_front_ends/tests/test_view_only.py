"""The guest's page (--view-only): it shows the projects but refuses every change, and hides its controls.

    cd pipeline/5_front_ends/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import inpainting_page as page  # noqa: E402


class ViewOnly(unittest.TestCase):
    def setUp(self):
        self.old = page.ROOT, page.VIEW_ONLY
        page.ROOT, page.VIEW_ONLY = tempfile.mkdtemp(), True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), page.Page)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        page.ROOT, page.VIEW_ONLY = self.old

    def test_it_shows_but_changes_nothing(self):
        html = urllib.request.urlopen(self.url + "/").read().decode()
        self.assertIn("View only", html)
        self.assertIn("#new, #del, #composer, #editpanel", html)
        self.assertEqual(json.loads(urllib.request.urlopen(self.url + "/api/projects").read()), [])
        for path, body in (("/api/new", {"name": "x", "files": []}), ("/api/delete", {"project": "x"}),
                           ("/api/say", {"project": "x", "text": "hi"}), ("/api/edit", {"project": "x"})):
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                                              {"Content-Type": "application/json"}))
            self.assertEqual(e.exception.code, 403)
        self.assertEqual(os.listdir(page.ROOT), [])  # nothing was made

    def test_the_full_page_has_no_banner(self):
        page.VIEW_ONLY = False
        self.assertNotIn("View only", urllib.request.urlopen(self.url + "/").read().decode())


if __name__ == "__main__":
    unittest.main()
