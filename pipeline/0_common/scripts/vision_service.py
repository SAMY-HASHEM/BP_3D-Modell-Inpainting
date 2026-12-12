"""The vision AI as a small local service: Qwen3.8-27B answers questions about pictures for the whole pipeline (the
page's chat and its instructions for the picture model, the part plan, the prompt and mask judges, ...).

Qwen3.8 needs a newer transformers than the project's environment has (TRELLIS.2 holds that one back), so it runs in
its own environment, conda/envs/judge, and the pipeline asks it over HTTP (organise_pictures.load / ask with
VISION_MODEL=qwen3.8; they start this service when it isn't running). On the same questions it told the figure's own
right hand and counted boots as two things added, where Qwen3-VL-8B did not (Nov 29).

    conda/envs/judge/bin/python pipeline/0_common/scripts/vision_service.py      # 127.0.0.1:8199

    GET  /health                      {"loaded": bool, "model": ..., "bits": ...}
    POST /ask   {"images": [png base64, ...], "question": "...", "max_tokens": 1200}  ->  {"text": ..., "seconds": ...}
    POST /free                        the GPU given back: the service ends (the next question starts it again)

The model is loaded on the first question: 8-bit on a card with 40 GB or more (the uni server's A40, about 30 GB in use),
4-bit on a smaller one (an RTX 3090). One question at a time; after QUIET seconds without one it lets the GPU go by
itself, as the page's worker does with its models.
"""
import base64
import gc
import io
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
MODEL = os.environ.get("VISION_MODEL_PATH", os.path.join(PROJECT, "pipeline", "0_common", "model", "qwen38_27b"))
PORT = int(os.environ.get("VISION_SERVICE_PORT", "8199"))
QUIET = 600  # seconds without a question: the model leaves the GPU

LOCK = threading.Lock()
STATE = {"model": None, "processor": None, "bits": None, "last": time.time()}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bits():
    import torch
    if os.environ.get("VISION_BITS"):
        return int(os.environ["VISION_BITS"])
    return 8 if torch.cuda.get_device_properties(0).total_memory >= 40e9 else 4


def load():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    if STATE["model"] is not None:
        return
    b = bits()
    quant = (BitsAndBytesConfig(load_in_8bit=True) if b == 8 else
             BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                bnb_4bit_use_double_quant=True))
    t = time.time()
    STATE["model"] = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, quantization_config=quant,
                                                                 device_map={"": 0}).eval()
    STATE["processor"] = AutoProcessor.from_pretrained(MODEL)
    STATE["bits"] = b
    log(f"loaded {os.path.basename(MODEL)} ({b}-bit) in {time.time() - t:.0f} s, "
        f"{torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU")


def free():
    """The GPU given back by ending this process: with the 8-bit model, dropping it and emptying the cache still left
    its 29 GB on the GPU (Nov 29), which would block the picture model and TRELLIS.2. The next question starts the
    service again (organise_pictures.Remote, about 3 s, then the model loads)."""
    loaded = STATE["model"] is not None
    log("let the GPU go: the service ends")
    threading.Timer(0.5, lambda: os._exit(0)).start()  # after the answer has gone out
    return loaded


def ask(images, question, max_tokens=1200):
    import torch
    from PIL import Image
    load()
    model, processor = STATE["model"], STATE["processor"]
    pictures = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in images]
    content = [{"type": "image", "image": p} for p in pictures] + [{"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    try:  # the answer at once, without a thinking part first
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt", enable_thinking=False)
    except TypeError:
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt")
    inputs = inputs.to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
    text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.answer({"loaded": STATE["model"] is not None, "model": os.path.basename(MODEL), "bits": STATE["bits"]})
        return self.answer({"error": "no such page"}, 404)

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/free":
                with LOCK:
                    return self.answer({"freed": free()})
            if self.path == "/ask":
                with LOCK:
                    t = time.time()
                    text = ask(data.get("images") or [], data.get("question", ""), data.get("max_tokens", 1200))
                    STATE["last"] = time.time()
                    log(f"answered in {time.time() - t:.1f} s")
                    return self.answer({"text": text, "seconds": round(time.time() - t, 1)})
            return self.answer({"error": "no such page"}, 404)
        except Exception as e:  # noqa: BLE001 (one bad question never stops the service)
            log("ERROR", repr(e))
            return self.answer({"error": f"{type(e).__name__}: {e}"[:500]}, 500)


def quiet_watch():
    while True:
        time.sleep(30)
        if STATE["model"] is not None and time.time() - STATE["last"] > QUIET:
            with LOCK:
                free()
                return


def main():
    threading.Thread(target=quiet_watch, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    log(f"the vision service: http://127.0.0.1:{PORT} ({os.path.basename(MODEL)}, loaded on the first question)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
