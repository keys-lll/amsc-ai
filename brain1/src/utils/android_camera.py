"""Receive latest Android JPEG frames without a disk spool or stale-frame replay."""
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np


class AndroidCamera:
    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.consumed = 0
        self.received = 0.0
        self.closed = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != '/camera/frame':
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 2_000_000:
                        self.send_error(413)
                        return
                    frame = cv2.imdecode(np.frombuffer(self.rfile.read(length), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or max(frame.shape[:2]) > 1920:
                        self.send_error(400)
                        return
                    with owner.condition:
                        owner.frame = frame
                        owner.sequence += 1
                        owner.received = time.monotonic()
                        owner.condition.notify_all()
                    self.send_response(204)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                except (ValueError, OSError):
                    self.send_error(400)

            def log_message(self, *args):
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(3)

        self.server = ThreadingHTTPServer((os.environ.get('ANDROID_CAMERA_HOST', '0.0.0.0'),
                                          int(os.environ.get('ANDROID_CAMERA_PORT', '5002'))), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence > self.consumed, timeout=0.5)
            if self.closed or self.sequence == self.consumed or time.monotonic() - self.received > 1:
                return False, None
            self.consumed = self.sequence
            return True, self.frame.copy()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
