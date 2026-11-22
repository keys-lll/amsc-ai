"""Text-only HTTP adapter for the bundled Qengineering Qwen3.5-2B native RK3588 worker."""
import argparse
import codecs
import json
import os
import queue
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _ThinkStripper:
    """Strip <think>...</think> blocks incrementally from a token stream."""

    def __init__(self):
        self.buf = ''
        self.in_think = False

    def feed(self, chunk: str, final: bool = False) -> str:
        self.buf += chunk
        out = []
        while self.buf:
            if self.in_think:
                end = self.buf.find('</think>')
                if end != -1:
                    self.buf = self.buf[end + len('</think>'):]
                    self.in_think = False
                else:
                    self.buf = '' if final else self.buf[-len('</think>'):]
                    break
            else:
                start = self.buf.find('<think>')
                if start != -1:
                    if start > 0:
                        out.append(self.buf[:start])
                    self.buf = self.buf[start + len('<think>'):]
                    self.in_think = True
                else:
                    if final:
                        out.append(self.buf)
                        self.buf = ''
                    else:
                        keep = min(len(self.buf), len('<think>') - 1)
                        lt = self.buf.rfind('<', max(0, len(self.buf) - keep))
                        if lt != -1:
                            if lt > 0:
                                out.append(self.buf[:lt])
                            self.buf = self.buf[lt:]
                        else:
                            out.append(self.buf)
                            self.buf = ''
                    break
        return ''.join(out)


class Worker:
    def __init__(self, command, timeout=180):
        self.timeout = timeout
        self.lock = threading.Lock()
        self.lines = queue.Queue()
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding='utf-8', bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        try:
            if self.lines.get(timeout=180) != 'READY':
                raise RuntimeError('Native model initialization failed')
        except Exception:
            self.close()
            raise

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.rstrip('\n'))
        self.lines.put('ERROR')

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()

    def ready(self):
        return self.process.poll() is None

    def ask(self, prompt):
        # Never queue up inference behind another request on the same model.
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('NPU busy')
        try:
            if not self.ready():
                raise RuntimeError('Native worker stopped; restart the service')
            self.process.stdin.write(prompt.encode('utf-8').hex() + '\n')
            self.process.stdin.flush()
            try:
                result = self.lines.get(timeout=self.timeout)
            except queue.Empty:
                self.close()  # Do not consume a stale answer as the next request's result.
                raise RuntimeError('Inference timed out; restart the service')
            if not result.startswith('OK '):
                raise RuntimeError('Native inference failed')
            answer = bytes.fromhex(result[3:]).decode('utf-8').strip()
            if not answer:
                raise RuntimeError('Model returned an empty answer')
            return answer
        finally:
            self.lock.release()

    def ask_stream(self, prompt):
        """Stream decoded UTF-8 text chunks as tokens arrive from the native worker."""
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('NPU busy')
        try:
            if not self.ready():
                raise RuntimeError('Native worker stopped; restart the service')
            self.process.stdin.write('STREAM ' + prompt.encode('utf-8').hex() + '\n')
            self.process.stdin.flush()
            decoder = codecs.getincrementaldecoder('utf-8')('replace')
            stripper = _ThinkStripper()
            emitted = False
            while True:
                try:
                    result = self.lines.get(timeout=self.timeout)
                except queue.Empty:
                    self.close()
                    raise RuntimeError('Inference timed out; restart the service')
                if result.startswith('TOK '):
                    raw_chunk = decoder.decode(bytes.fromhex(result[4:]), final=False)
                    chunk = stripper.feed(raw_chunk, final=False) if raw_chunk else ''
                    if chunk:
                        emitted = True
                        yield chunk
                elif result == 'DONE':
                    tail = decoder.decode(b'', final=True)
                    chunk = stripper.feed(tail, final=True)
                    if chunk:
                        emitted = True
                        yield chunk
                    if not emitted:
                        raise RuntimeError('Model returned an empty answer')
                    return
                elif result.startswith('OK '):
                    # Backwards compatibility with an older non-streaming worker binary.
                    answer = bytes.fromhex(result[3:]).decode('utf-8').strip()
                    if not answer:
                        raise RuntimeError('Model returned an empty answer')
                    yield answer
                    return
                else:
                    raise RuntimeError('Native inference failed')
        finally:
            self.lock.release()


def handler_for(worker):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            body = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path not in ('/api/tags', '/health'):
                return self.reply(404, {'error': 'Not found'})
            self.reply(200 if worker.ready() else 503,
                       {'models': [{'name': 'qwen3.5-2b'}]} if worker.ready() else {'error': 'Worker stopped'})

        def do_POST(self):
            if self.path != '/api/generate':
                return self.reply(404, {'error': 'Not found'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 131072:
                    return self.reply(400, {'error': 'Invalid body size'})
                data = json.loads(self.rfile.read(length))
                prompt = data.get('prompt')
                if data.get('model', 'qwen3.5-2b') != 'qwen3.5-2b':
                    return self.reply(400, {'error': 'Expected model qwen3.5-2b'})
                if prompt is not None and not isinstance(prompt, str):
                    return self.reply(400, {'error': 'Prompt must be text'})
                if prompt and ('<image>' in prompt or '<video>' in prompt or '\x00' in prompt):
                    return self.reply(400, {'error': 'Only plain text input is supported'})
                if not worker.ready():
                    return self.reply(503, {'error': 'Worker stopped'})
                # Native worker stays resident; keep_alive requests need no generation.
                if bool(data.get('stream', False)) and prompt:
                    gen = worker.ask_stream(prompt)
                    try:
                        first_chunk = next(gen)
                    except StopIteration:
                        return self.reply(503, {'error': 'Model returned an empty answer'})
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    try:
                        def _emit(chunk, done=False):
                            line = json.dumps(
                                {'model': 'qwen3.5-2b', 'response': chunk, 'done': done},
                                ensure_ascii=False,
                            ) + '\n'
                            self.wfile.write(line.encode('utf-8'))
                            self.wfile.flush()

                        _emit(first_chunk, done=False)
                        for chunk in gen:
                            _emit(chunk, done=False)
                        _emit('', done=True)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        gen.close()
                    return
                text = worker.ask(prompt) if prompt else ''
                text = re.sub(r'<think\b[^>]*>.*?</think>', '', text, flags=re.S)
                text = re.sub(r'</?think\b[^>]*>', '', text).strip()
                self.reply(200, {'model': 'qwen3.5-2b', 'response': text, 'done': True})
            except (ValueError, TypeError, AttributeError):
                self.reply(400, {'error': 'Invalid JSON request'})
            except Exception as exc:
                self.reply(503, {'error': str(exc)})
    return Handler


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8088)
    parser.add_argument('--worker', default=str(root / 'build-qwen35/cabin_qwen'))
    parser.add_argument('--vision-model', default=str(root / 'Qwen3.5-2B-NPU/models/qwen3.5-2b_vision_rk3588.rknn'))
    parser.add_argument('--llm-model', default=str(root / 'Qwen3.5-2B-NPU/models/qwen3.5-2b_w8a8_rk3588.rkllm'))
    parser.add_argument('--max-new-tokens', type=int, default=768)
    parser.add_argument('--context', type=int, default=2048)
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.context <= args.max_new_tokens:
        parser.error('context must exceed positive max-new-tokens')
    for path in (args.worker, args.vision_model, args.llm_model):
        if not os.path.isfile(path):
            parser.error('Missing file: ' + path)
    worker = Worker([args.worker, args.vision_model, args.llm_model,
                     str(args.max_new_tokens), str(args.context)])
    server = ThreadingHTTPServer((args.host, args.port), handler_for(worker))
    try:
        print(f'Qwen RK3588 ready at http://{args.host}:{args.port}', flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        worker.close()


if __name__ == '__main__':
    main()
