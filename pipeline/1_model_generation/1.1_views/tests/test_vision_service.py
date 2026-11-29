"""The vision service's client (organise_pictures.Remote, VISION_MODEL=qwen3.8): a stand-in service answers in place
of Qwen3.8-27B, so this runs in seconds and without a GPU.

    cd pipeline/1_model_generation/1.1_views/tests && python -m unittest discover -s .
"""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
import organise_pictures as op  # noqa: E402
from PIL import Image  # noqa: E402

SEEN = []


class StandIn(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.answer({"loaded": False})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        SEEN.append((self.path, data))
        if self.path == "/ask":
            self.answer({"text": f'Here: ```json\n{{"pictures": {len(data["images"])}, "objects": 2,}}\n```', "seconds": 0.1})
        else:
            self.answer({"freed": True})


class Remote(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = mock.patch.object(op, "SERVICE_URL", f"http://127.0.0.1:{self.server.server_port}")
        self.url.start()
        self.env = mock.patch.dict(os.environ, {"VISION_MODEL": "qwen3.8"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.url.stop()
        self.server.shutdown()

    def test_a_question_goes_to_the_service(self):
        model, processor = op.load(op.MODELS[0], cpu=False)  # the default name: VISION_MODEL takes its place
        self.assertIsInstance(model, op.Remote)
        data, text = op.ask(model, processor, [Image.new("RGB", (64, 64)), Image.new("RGB", (32, 32))], "how many?")
        self.assertEqual(data, {"pictures": 2, "objects": 2})  # parsed out of the fence, trailing comma and all
        path, sent = SEEN[0]
        self.assertEqual((path, sent["question"], len(sent["images"])), ("/ask", "how many?", 2))

    def test_letting_go_frees_the_gpu(self):
        model, processor = op.load(op.MODELS[0], cpu=False)
        del model, processor
        import gc
        gc.collect()
        self.assertIn("/free", [p for p, _ in SEEN])

    def test_another_name_is_not_the_service(self):
        with mock.patch.object(op, "Remote") as remote, mock.patch("transformers.AutoModelForImageTextToText.from_pretrained"), \
                mock.patch("transformers.AutoProcessor.from_pretrained"):
            op.load("Qwen/Qwen3-VL-2B-Instruct", cpu=True)
            remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
