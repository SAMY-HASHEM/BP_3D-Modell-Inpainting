"""The Inpainting page with --accounts: nothing without a login (the browser's own login box), a right login once.

    cd pipeline/5_front_ends/tests && python -m unittest discover -s .
"""
import base64
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import accounts  # noqa: E402
import inpainting_page as page  # noqa: E402


class Login(unittest.TestCase):
    def setUp(self):
        self.file = mock.patch.object(accounts, "FILE", os.path.join(tempfile.mkdtemp(), "accounts.json"))
        self.file.start()
        self.password = accounts.add("tester")
        mock.patch.object(page, "ACCOUNTS", True).start()
        page.LOGGED_IN.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), page.Page)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/projects"

    def tearDown(self):
        self.server.shutdown()
        mock.patch.stopall()

    def get(self, name=None, password=None):
        request = urllib.request.Request(self.url)
        if name:
            request.add_header("Authorization", "Basic " + base64.b64encode(f"{name}:{password}".encode()).decode())
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return r.status, r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.headers

    def test_nothing_without_a_login(self):
        code, headers = self.get()
        self.assertEqual(code, 401)
        self.assertIn("Basic", headers.get("WWW-Authenticate", ""))

    def test_a_wrong_password(self):
        self.assertEqual(self.get("tester", "wrong")[0], 401)

    def test_the_right_password(self):
        self.assertNotEqual(self.get("tester", self.password)[0], 401)
        self.assertNotEqual(self.get("tester", self.password)[0], 401)  # remembered: the second needs no PBKDF2

    def test_a_removed_account_is_out(self):
        self.get("tester", self.password)
        accounts.remove("tester")
        self.assertEqual(self.get("tester", self.password)[0], 401)



class Studio(unittest.TestCase):  # the one-window interface (ui_ux/) at /studio/
    def setUp(self):
        mock.patch.object(page, "ACCOUNTS", False).start()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), page.Page)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        mock.patch.stopall()

    def code(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    def test_the_studio_is_served(self):
        code, body = self.code("/studio/")
        self.assertEqual(code, 200)
        self.assertIn(b"Inpainting Studio", body)
        self.assertEqual(self.code("/studio")[0], 200)  # redirected to /studio/
        self.assertEqual(self.code("/studio/studio.js")[0], 200)

    def test_the_root_opens_the_studio_the_old_page_at_old(self):  # Samy, Dec 2: the address opened the old page
        code, body = self.code("/")
        self.assertEqual(code, 200)
        self.assertIn(b"Inpainting Studio", body)
        self.assertIn(b'<base href="./">', body)  # its addresses from the root
        code, body = self.code("/old/")
        self.assertEqual(code, 200)
        self.assertIn(b'<base href="../">', body)
        self.assertNotIn(b"Inpainting Studio", body)

    def test_nothing_outside_its_folder(self):
        for path in ("/studio/..%2Fscripts%2Faccounts.py", "/studio/../scripts/accounts.py", "/studio/.hidden"):
            self.assertIn(self.code(path)[0], (400, 404))


if __name__ == "__main__":
    unittest.main()
