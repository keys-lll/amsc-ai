"""Standalone RK3588 SenseVoiceSmall ASR HTTP server (POST /asr, GET /health).

Supports CPU (ONNX Runtime int8) and NPU (RKNNLite) backends.
Accepts 16kHz 16-bit mono WAV bytes and returns {"text": "...", "elapsed_ms": ...}.
"""
import argparse
import io
import json
import re
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import sentencepiece as spm

RKNN_INPUT_LEN = 171
MAX_SPEECH_FRAMES = RKNN_INPUT_LEN - 4  # 4 query tokens (lang + event + emo + itn)
TAG_RE = re.compile(r"<\|[^|]+\|>")


class WavFrontend:
    def __init__(self, cmvn_file: Path, fs: int = 16000, n_mels: int = 80, lfr_m: int = 7, lfr_n: int = 6):
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = fs
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = "hamming"
        opts.frame_opts.frame_shift_ms = 10.0
        opts.frame_opts.frame_length_ms = 25.0
        opts.mel_opts.num_bins = n_mels
        opts.energy_floor = 0.0
        opts.frame_opts.snip_edges = True
        opts.mel_opts.debug_mel = False
        self.opts = opts
        self.lfr_m = lfr_m
        self.lfr_n = lfr_n
        self.cmvn = self._load_cmvn(cmvn_file)

    @staticmethod
    def _load_cmvn(cmvn_file: Path) -> np.ndarray:
        lines = cmvn_file.read_text(encoding="utf-8").splitlines()
        means, inv_stds = [], []
        for i, line in enumerate(lines):
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "<AddShift>" and i + 1 < len(lines):
                p2 = lines[i + 1].split()
                if p2 and p2[0] == "<LearnRateCoef>":
                    means = [float(x) for x in p2[3:-1]]
            elif parts[0] == "<Rescale>" and i + 1 < len(lines):
                p2 = lines[i + 1].split()
                if p2 and p2[0] == "<LearnRateCoef>":
                    inv_stds = [float(x) for x in p2[3:-1]]
        return np.asarray([means, inv_stds], dtype=np.float32)

    def extract(self, waveform_f32: np.ndarray) -> np.ndarray:
        scaled = waveform_f32 * 32768.0
        fb = knf.OnlineFbank(self.opts)
        fb.accept_waveform(self.opts.frame_opts.samp_freq, scaled.tolist())
        n = fb.num_frames_ready
        if n == 0:
            return np.zeros((0, self.cmvn.shape[1]), dtype=np.float32)
        mat = np.empty((n, self.opts.mel_opts.num_bins), dtype=np.float32)
        for i in range(n):
            mat[i, :] = fb.get_frame(i)

        t = mat.shape[0]
        t_lfr = int(np.ceil(t / self.lfr_n))
        left_pad = np.tile(mat[0], ((self.lfr_m - 1) // 2, 1))
        mat = np.vstack((left_pad, mat))
        t_total = mat.shape[0]
        lfr_rows = []
        for i in range(t_lfr):
            start = i * self.lfr_n
            if self.lfr_m <= t_total - start:
                lfr_rows.append(mat[start:start + self.lfr_m].reshape(-1))
            else:
                chunk = mat[start:].reshape(-1)
                pad_count = self.lfr_m - (t_total - start)
                lfr_rows.append(np.hstack([chunk] + [mat[-1]] * pad_count))
        feats = np.vstack(lfr_rows).astype(np.float32)

        dim = feats.shape[1]
        return (feats + self.cmvn[0:1, :dim]) * self.cmvn[1:2, :dim]


def _decode_wav_bytes(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch)[:, 0]
    if sr != 16000 and len(pcm) > 0:
        new_len = int(round(len(pcm) * 16000.0 / sr))
        pcm = np.interp(
            np.linspace(0, len(pcm) - 1, new_len),
            np.arange(len(pcm)),
            pcm,
        ).astype(np.float32)
    return pcm


def _ctc_decode(sp: spm.SentencePieceProcessor, ids: np.ndarray) -> str:
    if len(ids) == 0:
        return ""
    mask = np.append([True], ids[1:] != ids[:-1])
    dedup = ids[mask]
    tokens = dedup[dedup != 0].tolist()
    raw_text = sp.DecodeIds(tokens)
    return TAG_RE.sub("", raw_text).strip()


class SenseVoiceCpu:
    def __init__(self, model_dir: Path, language_id: int = 3, num_threads: int = 4):
        import onnxruntime as ort

        self.lock = threading.Lock()
        self.language_id = language_id
        self.frontend = WavFrontend(model_dir / "am.mvn")
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        onnx_path = str(model_dir / "model.int8.onnx")
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        pcm = _decode_wav_bytes(wav_bytes)
        feats = self.frontend.extract(pcm)
        if feats.shape[0] == 0:
            return ""
        x = feats[np.newaxis, :, :].astype(np.float32)
        x_len = np.array([feats.shape[0]], dtype=np.int32)
        lang = np.array([self.language_id], dtype=np.int32)
        text_norm = np.array([14], dtype=np.int32)
        with self.lock:
            logits = self.sess.run(
                ["logits"],
                {"x": x, "x_length": x_len, "language": lang, "text_norm": text_norm},
            )[0]
        ids = logits[0].argmax(axis=-1)
        return _ctc_decode(self.sp, ids)


class SenseVoiceNpu:
    def __init__(self, model_dir: Path, language_id: int = 3):
        from rknnlite.api import RKNNLite

        self.lock = threading.Lock()
        self.language_id = language_id
        self.frontend = WavFrontend(model_dir / "am.mvn")
        self.embedding = np.load(str(model_dir / "embedding.npy"))
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

        self.encoder = RKNNLite(verbose=False)
        rknn_path = str(model_dir / "sense-voice-encoder.rknn")
        if self.encoder.load_rknn(rknn_path) != 0:
            raise RuntimeError(f"Failed to load {rknn_path}")
        if self.encoder.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) != 0:
            raise RuntimeError("Failed to init RKNNLite runtime for SenseVoice")

    def _infer_window(self, feats: np.ndarray) -> str:
        speech = feats[np.newaxis, :, :]
        lang_q = self.embedding[[[self.language_id]]]
        emo_q = self.embedding[[[1, 2]]]
        itn_q = self.embedding[[[14]]]
        inp = np.concatenate([lang_q, emo_q, itn_q, speech], axis=1).astype(np.float32)
        pad_len = RKNN_INPUT_LEN - inp.shape[1]
        if pad_len > 0:
            inp = np.pad(inp, ((0, 0), (0, pad_len), (0, 0)))
        else:
            inp = inp[:, :RKNN_INPUT_LEN, :]

        with self.lock:
            out = self.encoder.inference(inputs=[inp])[0]
        return _ctc_decode(self.sp, out[0].argmax(axis=0))

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> str:
        pcm = _decode_wav_bytes(wav_bytes)
        feats = self.frontend.extract(pcm)
        if feats.shape[0] == 0:
            return ""
        parts = []
        for offset in range(0, feats.shape[0], MAX_SPEECH_FRAMES):
            seg = feats[offset:offset + MAX_SPEECH_FRAMES]
            if seg.shape[0] == 0:
                continue
            txt = self._infer_window(seg)
            if txt:
                parts.append(txt)
        return "".join(parts).strip()


def make_handler(asr):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code: int, data: dict):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok"})
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/asr":
                return self.reply(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", 0))
            if n <= 44:
                return self.reply(400, {"error": "empty audio"})
            wav_bytes = self.rfile.read(n)
            t0 = time.monotonic()
            try:
                text = asr.transcribe_wav_bytes(wav_bytes)
                elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
                return self.reply(200, {"text": text, "elapsed_ms": elapsed_ms})
            except Exception as exc:
                return self.reply(500, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--model-dir", default="/userdata/amsc-ai/rk3588/sensevoice")
    parser.add_argument("--lang", type=int, default=3, help="0=auto, 3=zh")
    parser.add_argument("--backend", choices=["cpu", "npu"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if args.backend == "cpu":
        asr = SenseVoiceCpu(model_dir, language_id=args.lang, num_threads=args.threads)
    else:
        asr = SenseVoiceNpu(model_dir, language_id=args.lang)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(asr))
    print(f"asr_server ({args.backend}) listening on {args.host}:{args.port} (lang={args.lang})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
