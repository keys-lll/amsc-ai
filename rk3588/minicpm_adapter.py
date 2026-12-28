"""Ollama-compatible HTTP adapter for MiniCPM5-15B-A2.5B NPU engine on RK3588."""
import argparse
import json
import os
import resource
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/userdata/qwen35_4b_w4a8")
from run_video_vlm import QwenBPE  # noqa: E402

MODEL_DIR = "/userdata/minicpm5_15b"
PACK_DIR = os.path.join(MODEL_DIR, "packed_rkp4")
BIN_PATH = os.path.join(MODEL_DIR, "minicpm5_15b_npu")
EOS_IDS = {1, 130073}


def _raise_nofile():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(65536, hard) if hard != resource.RLIM_INFINITY else 65536
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


class MiniCPMEngine:
    def __init__(self, mode: str = "dspark-tree"):
        self.tok = QwenBPE(os.path.join(MODEL_DIR, "tokenizer.json"))
        self.lock = threading.Lock()
        self.mode = mode
        self.proc = None
        self._start_proc()

    def _start_proc(self):
        flag_map = {
            "dspark-tree": ["--dspark-tree"],
            "dspark": ["--dspark"],
            "draft": ["--draft"],
            "base": [],
        }
        args = [BIN_PATH, PACK_DIR] + flag_map.get(self.mode, ["--dspark-tree"])
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=_raise_nofile,
        )
        for line in self.proc.stdout:
            if line.startswith("[READY]"):
                print(f"[minicpm_adapter] {line.strip()}", flush=True)
                self._warmup()
                return
        raise RuntimeError("minicpm5_15b_npu exited before [READY]")

    def _reset(self):
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.startswith("[OK]"):
                return

    def _warmup(self):
        """Run a 1-token prefill+decode warmup so NPU/KV pages are resident."""
        ids = [0] + self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self._reset()
        self.proc.stdin.write(f"RUN {len(ids)} 1 " + " ".join(map(str, ids)) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            s = line.strip()
            if s.startswith("[METRICS]") or s.startswith("[DONE]"):
                break
        print("[minicpm_adapter] warmup complete", flush=True)

    def _ensure_proc(self):
        if self.proc is None or self.proc.poll() is not None:
            self._start_proc()

    def generate_stream(self, prompt: str, max_gen: int = 256, thinking: bool = False):
        think_prefix = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
        chatml = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{think_prefix}"
        )
        ids = [0] + self.tok.encode(chatml)
        with self.lock:
            self._ensure_proc()
            self._reset()
            cmd = f"RUN {len(ids)} {max_gen} " + " ".join(map(str, ids)) + "\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            out_ids = []
            emitted = ""
            for line in self.proc.stdout:
                s = line.strip()
                if s.startswith("[TOK]"):
                    tid = int(s.split()[1])
                    if tid in EOS_IDS:
                        continue
                    out_ids.append(tid)
                    decoded = self.tok.decode(out_ids)
                    # Wait if trailing replacement char indicates incomplete UTF-8 sequence
                    if decoded.endswith("\ufffd"):
                        continue
                    delta = decoded[len(emitted):]
                    if delta:
                        emitted = decoded
                        yield delta
                elif s.startswith("[METRICS]") or s.startswith("[DONE]"):
                    break
            if out_ids:
                decoded = self.tok.decode(out_ids)
                delta = decoded[len(emitted):]
                if delta:
                    yield delta


def make_handler(engine: MiniCPMEngine, model_name: str, default_max_tokens: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def reply(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok"})
            if self.path == "/api/tags":
                return self.reply(200, {"models": [{"name": model_name}]})
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/generate":
                return self.reply(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            req_model = data.get("model") or model_name
            prompt = data.get("prompt", "")
            stream = bool(data.get("stream", False))
            opts = data.get("options") or {}
            max_tokens = int(opts.get("num_predict") or default_max_tokens)
            if not prompt:
                return self.reply(200, {"model": req_model, "response": "", "done": True})

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for delta in engine.generate_stream(prompt, max_gen=max_tokens):
                        chunk = (
                            json.dumps(
                                {"model": req_model, "response": delta, "done": False},
                                ensure_ascii=False,
                            )
                            + "\n"
                        ).encode("utf-8")
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    end_chunk = (
                        json.dumps({"model": req_model, "response": "", "done": True}) + "\n"
                    ).encode("utf-8")
                    self.wfile.write(f"{len(end_chunk):x}\r\n".encode("ascii") + end_chunk + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except Exception as exc:
                    print(f"[minicpm_adapter] stream error: {exc}", flush=True)
            else:
                text = "".join(engine.generate_stream(prompt, max_gen=max_tokens))
                return self.reply(200, {"model": req_model, "response": text, "done": True})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--model-name", default="minicpm5-15b")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--mode", choices=["dspark-tree", "dspark", "draft", "base"], default="dspark-tree")
    args = parser.parse_args()

    engine = MiniCPMEngine(mode=args.mode)
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(engine, args.model_name, args.max_tokens),
    )
    print(f"minicpm_adapter listening on {args.host}:{args.port} (model={args.model_name}, mode={args.mode})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
