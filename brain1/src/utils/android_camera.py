"""Receive latest Android JPEG frames over low-latency chunked UDP (primary) or HTTP/1.1 (fallback)."""
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np

UDP_MAGIC = b"AMSC"
UDP_HEADER = struct.Struct("!4sIHH")  # magic(4), frame_id(4), chunk_idx(2), total_chunks(2)


class AndroidCamera:
    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.consumed = 0
        self.received = 0.0
        self.closed = False
        owner = self

        def _publish_jpeg(raw_bytes: bytes) -> bool:
            if not 0 < len(raw_bytes) <= 2_000_000:
                return False
            frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or max(frame.shape[:2]) > 1920:
                return False
            with owner.condition:
                owner.frame = frame
                owner.sequence += 1
                owner.received = time.monotonic()
                owner.condition.notify_all()
            return True

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                if self.path != '/camera/frame':
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 2_000_000:
                        self.send_error(413)
                        return
                    if not _publish_jpeg(self.rfile.read(length)):
                        self.send_error(400)
                        return
                    self.send_response(204)
                    self.send_header('Content-Length', '0')
                    self.send_header('Connection', 'keep-alive')
                    self.end_headers()
                except (ValueError, OSError):
                    self.send_error(400)

            def log_message(self, *args):
                pass

            def setup(self):
                super().setup()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                self.connection.settimeout(5)

        host = os.environ.get('ANDROID_CAMERA_HOST', '0.0.0.0')
        port = int(os.environ.get('ANDROID_CAMERA_PORT', '5002'))

        self.server = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

        # Primary low-latency transport: MTU-safe chunked UDP on the same port (zero TCP head-of-line blocking)
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
        except OSError:
            pass
        self._udp_sock.bind((host, port))
        self._udp_sock.settimeout(0.5)

        def _udp_loop():
            pending = {}  # frame_id -> (total_chunks, {chunk_idx: bytes})
            latest_done_id = 0
            while not owner.closed:
                try:
                    packet, _ = owner._udp_sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if len(packet) <= UDP_HEADER.size:
                    continue
                magic, frame_id, chunk_idx, total_chunks = UDP_HEADER.unpack_from(packet, 0)
                if magic != UDP_MAGIC or total_chunks == 0 or total_chunks > 128 or chunk_idx >= total_chunks:
                    continue
                if frame_id <= latest_done_id and (latest_done_id - frame_id) < 30 and (time.monotonic() - owner.received) < 1.5:
                    continue
                if frame_id < latest_done_id and ((latest_done_id - frame_id) >= 30 or (time.monotonic() - owner.received) >= 1.5):
                    latest_done_id = 0
                    pending.clear()
                payload = packet[UDP_HEADER.size:]
                if total_chunks == 1:
                    latest_done_id = frame_id
                    _publish_jpeg(payload)
                    continue
                entry = pending.get(frame_id)
                if entry is None or entry[0] != total_chunks:
                    entry = (total_chunks, {})
                    pending[frame_id] = entry
                    if len(pending) > 4:
                        for old_id in sorted(pending.keys())[:-4]:
                            pending.pop(old_id, None)
                entry[1][chunk_idx] = payload
                if len(entry[1]) == total_chunks:
                    chunks = entry[1]
                    pending.pop(frame_id, None)
                    latest_done_id = frame_id
                    # Drop older incomplete frames
                    for old_id in [k for k in pending if k < frame_id]:
                        pending.pop(old_id, None)
                    jpeg = b"".join(chunks[i] for i in range(total_chunks))
                    _publish_jpeg(jpeg)

        threading.Thread(target=_udp_loop, daemon=True).start()

    def read(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence > self.consumed, timeout=0.5)
            if self.closed or self.sequence == self.consumed or time.monotonic() - self.received > 2.5:
                return False, None
            self.consumed = self.sequence
            return True, self.frame.copy()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        try:
            self._udp_sock.close()
        except OSError:
            pass
        self.server.shutdown()
        self.server.server_close()
