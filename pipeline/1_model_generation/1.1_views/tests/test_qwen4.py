"""The vision AI's client (organise_pictures.Qwen4, the project's one vision AI since Dec 7): a stand-in llama-server
answers in place of Qwen4, so this runs in seconds and without a GPU.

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
        self.answer({"status": "ok"})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        SEEN.append((self.path, data))
        pictures = sum(c["type"] == "image_url" for c in data["messages"][0]["content"])
        self.answer({"choices": [{"message": {"reasoning_content": "thinking...",
                                              "content": f'Here: ```json\n{{"pictures": {pictures}, "objects": 2,}}\n```'}}]})


class Qwen4(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = mock.patch.object(op, "QWEN4_URL", f"http://127.0.0.1:{self.server.server_port}")
        self.url.start()

    def tearDown(self):
        self.url.stop()
        self.server.shutdown()

    def test_every_name_is_qwen4(self):  # an older caller asking for a deleted model gets Qwen4
        for name in (op.MODELS[0], "Qwen/Qwen3-VL-8B-Instruct", None):
            model, processor = op.load(name, cpu=False)
            self.assertIsInstance(model, op.Qwen4)
            self.assertIs(model, processor)

    def test_a_question_with_pictures(self):
        model, processor = op.load(op.MODELS[0], cpu=False)
        data, text = op.ask(model, processor, [Image.new("RGB", (64, 64)), Image.new("RGB", (32, 32))], "how many?", 300)
        self.assertEqual(data, {"pictures": 2, "objects": 2})  # parsed out of the fence, trailing comma and all
        path, sent = SEEN[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(sent["messages"][0]["content"][-1], {"type": "text", "text": "how many?"})
        self.assertEqual(sent["max_tokens"], 300 + op.THINKING)  # room to think before the answer

    def test_started_when_not_running(self):
        with mock.patch.object(op, "QWEN4_URL", "http://127.0.0.1:9"), mock.patch.object(op.Qwen4, "start") as start:
            op.Qwen4()
            start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
