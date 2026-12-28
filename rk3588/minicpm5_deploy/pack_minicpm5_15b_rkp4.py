#!/usr/bin/env python3
"""Offline Q4_K_M GGUF -> QuaRot (H2048) + 2M-W4A8 (RKP4 + RME4) Packer for MiniCPM5-15B-A2.5B on RK3588.

Streams MiniCPM5-15B-A2.5B-Q4_K_M.gguf (peak RAM < 1.5 GB) and produces in out_dir/:
  1. emb_quarot_f16.bin       (RKE1: 130560 x 2048 FP16 rotated by Q)
  2. minicpm5_router.bin      (RMR1: 27 layers x [gate_inp_rot(160x2048 F32), exp_probs_b(160 F32)])
  3. minicpm5_dense_rkp4.bin  (RKP4: 28x(QKVGate+O) + L0(gate,up,d0,d1) + 27x(shexp_gu,shexp_d) + 10x lm_head = 124 ops)
  4. minicpm5_experts_q4.bin  (RME4: 27 layers x 160 experts x [gate_up(1024x2048) + down(2048x512)] in INT4 + per-row FP32 scales)

Usage:
  python3 pack_minicpm5_15b_rkp4.py /userdata/minicpm5_15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf /userdata/minicpm5_15b/packed_rkp4
"""

import argparse
import math
import os
import struct
import time
import numpy as np

HIDDEN = 2048
DENSE_INTER = 8192
MOE_INTER = 512
N_LAYERS = 28
N_EXPERTS = 160
VOCAB = 130560
LM_CHUNKS = 10
LM_CHUNK = 13056  # 10 * 13056 = 130560, 13056 % 384 == 0

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_K = 12
GGML_Q6_K = 14


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_val(f, vt):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vt in sz:
        f.seek(sz[vt], 1)
    elif vt == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in sz:
            f.seek(cnt * sz[et], 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vt}")


def parse_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    for _ in range(nkv):
        _ = read_str(f)
        skip_val(f, struct.unpack("<I", f.read(4))[0])
    tensors = {}
    for _ in range(nt):
        nm = read_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        tensors[nm] = (ne, tt, off)
    pos = f.tell()
    data_off = ((pos + 31) // 32) * 32
    return f, data_off, tensors


def dequant_q4_k(raw, n_elems):
    """Vectorized GGML Q4_K dequantization (144 bytes per 256 elements)."""
    nb = n_elems // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)       # [nb, 1]
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)    # [nb, 1]
    sc_bytes = b[:, 4:16]                                          # [nb, 12]
    qs = b[:, 16:144]                                              # [nb, 128]

    # Unpack 8 x 6-bit scales & 8 x 6-bit mins
    sc = np.empty((nb, 8), dtype=np.uint8)
    mn = np.empty((nb, 8), dtype=np.uint8)
    sc[:, 0:4] = sc_bytes[:, 0:4] & 63
    mn[:, 0:4] = sc_bytes[:, 4:8] & 63
    sc[:, 4:8] = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)

    d_sc = d * sc.astype(np.float32)       # [nb, 8]
    d_mn = dmin * mn.astype(np.float32)    # [nb, 8]

    out = np.empty((nb, 256), dtype=np.float32)
    for j in range(4):
        q_blk = qs[:, j * 32:(j + 1) * 32]
        lo = (q_blk & 0x0F).astype(np.float32)
        hi = (q_blk >> 4).astype(np.float32)
        out[:, j * 64:j * 64 + 32] = d_sc[:, 2 * j:2 * j + 1] * lo - d_mn[:, 2 * j:2 * j + 1]
        out[:, j * 64 + 32:j * 64 + 64] = d_sc[:, 2 * j + 1:2 * j + 2] * hi - d_mn[:, 2 * j + 1:2 * j + 2]
    return out


def dequant_q6_k(raw, n_elems):
    """Vectorized GGML Q6_K dequantization (210 bytes per 256 elements)."""
    nb = n_elems // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = b[:, 0:128]                                               # [nb, 128]
    qh = b[:, 128:192]                                             # [nb, 64]
    scales = b[:, 192:208].copy().view(np.int8).astype(np.float32) # [nb, 16]
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)   # [nb, 1]

    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64:(half + 1) * 64]
        qh_h = qh[:, half * 32:(half + 1) * 32]
        sc_h = scales[:, half * 8:(half + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
        base = half * 128
        for l_idx, qv in enumerate((q1, q2, q3, q4)):
            # 32 elements split into two 16-element sub-blocks with separate int8 scale
            s0 = d * sc_h[:, 2 * l_idx:2 * l_idx + 1]
            s1 = d * sc_h[:, 2 * l_idx + 1:2 * l_idx + 2]
            out[:, base + l_idx * 32:base + l_idx * 32 + 16] = qv[:, 0:16].astype(np.float32) * s0
            out[:, base + l_idx * 32 + 16:base + l_idx * 32 + 32] = qv[:, 16:32].astype(np.float32) * s1
    return out


def load_rows_f32(f, data_off, meta, row_start=0, row_count=None):
    """Load [row_count, cols] rows from a 2D or flattened-3D GGUF tensor as float32."""
    ne, tt, off = meta
    cols = ne[0]
    total_rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
    if row_count is None:
        row_count = total_rows - row_start
    if tt == GGML_F32:
        row_bytes = cols * 4
        f.seek(data_off + off + row_start * row_bytes)
        return np.frombuffer(f.read(row_count * row_bytes), dtype=np.float32).copy().reshape(row_count, cols)
    elif tt == GGML_F16:
        row_bytes = cols * 2
        f.seek(data_off + off + row_start * row_bytes)
        return np.frombuffer(f.read(row_count * row_bytes), dtype=np.float16).astype(np.float32).reshape(row_count, cols)
    elif tt == GGML_Q4_K:
        row_bytes = (cols // 256) * 144
        f.seek(data_off + off + row_start * row_bytes)
        raw = f.read(row_count * row_bytes)
        return dequant_q4_k(raw, row_count * cols).reshape(row_count, cols)
    elif tt == GGML_Q6_K:
        row_bytes = (cols // 256) * 210
        f.seek(data_off + off + row_start * row_bytes)
        raw = f.read(row_count * row_bytes)
        return dequant_q6_k(raw, row_count * cols).reshape(row_count, cols)
    else:
        raise ValueError(f"Unsupported GGUF tensor type {tt}")


def build_quarot_h2048(seed=0x517CC1B727220A95):
    """Exact Sylvester H2048 (H16 kron H128) + deterministic sign vector S for HIDDEN=2048."""
    def sylvester(k):
        H = np.array([[1.0]], dtype=np.float32)
        for _ in range(k):
            H = np.block([[H, H], [H, -H]])
        return H / math.sqrt(float(1 << k))
    H16 = sylvester(4)
    H128 = sylvester(7)
    S = np.empty(HIDDEN, dtype=np.float32)
    st = seed
    mask64 = (1 << 64) - 1
    for i in range(HIDDEN):
        st = (st ^ (st >> 12)) & mask64
        st = (st ^ (st << 25)) & mask64
        st = (st ^ (st >> 27)) & mask64
        S[i] = 1.0 if (((st * 0x2545F4914F6CDD1D) & mask64) >> 63) else -1.0
    return H16, H128, S


def apply_right_Q(mat, H16, H128, S):
    """Compute mat @ Q where Q = diag(S) * (H16 kron H128), shape [M, 2048]."""
    x = (mat * S[None, :]).reshape(mat.shape[0], 16, 128)
    x = np.einsum("mij,jk->mik", x, H128, optimize=True)
    x = np.einsum("ij,mik->mjk", H16, x, optimize=True)
    return x.reshape(mat.shape[0], HIDDEN)


def quant_mse_i4(W, steps=17):
    """Per-row MSE-optimal symmetric 4-bit quantization [-7, 7]."""
    N, _ = W.shape
    amax = np.max(np.abs(W), axis=1, keepdims=True)
    amax_safe = np.maximum(amax, 1e-12)
    best_step = (amax_safe[:, 0] / 7.0).astype(np.float32)
    best_mse = np.full(N, np.inf, dtype=np.float64)
    for s in range(steps):
        alpha = 0.45 + 0.55 * (s / max(1, steps - 1))
        step = (amax_safe * alpha) / 7.0
        q = np.clip(np.rint(W / step), -7, 7)
        err = W - q * step
        mse = np.sum(err.astype(np.float64) ** 2, axis=1)
        better = mse < best_mse
        best_mse[better] = mse[better]
        best_step[better] = step[better, 0]
    q_i8 = np.clip(np.rint(W / best_step[:, None]), -7, 7).astype(np.int8)
    q_i8[amax[:, 0] < 1e-12] = 0
    best_step[amax[:, 0] < 1e-12] = 0.0
    return q_i8, best_step


def pack_rkp4_op(W, fp):
    """Pack [N, K] into RK3588 INT4 NATIVE layout (N_npu % 384 == 0, 3 shards)."""
    N, K = W.shape
    assert K % 32 == 0
    q_i8, scales = quant_mse_i4(W, steps=21)
    N_npu = ((N + 383) // 384) * 384
    sn = N_npu // 3
    fp.write(struct.pack("<III", K, N, N_npu))
    sc_pad = np.zeros(N_npu, dtype=np.float32)
    sc_pad[:N] = scales
    fp.write(sc_pad.tobytes())
    w_pad = np.zeros((N_npu, K), dtype=np.int8)
    w_pad[:N, :] = q_i8
    kb_cnt = K // 32
    nb_cnt = sn // 64
    for shard in range(3):
        sub = w_pad[shard * sn:(shard + 1) * sn, :]
        tiles = sub.reshape(nb_cnt, 64, kb_cnt, 32).transpose(0, 2, 1, 3).reshape(-1, 2)
        packed = (tiles[:, 0].astype(np.uint8) & 0x0F) | ((tiles[:, 1].astype(np.uint8) & 0x0F) << 4)
        fp.write(packed.tobytes())


def pack_rowmajor_i4(W, fp):
    """Pack [N, K] into compact row-major signed 4-bit nibbles (2 elems/byte) + per-row FP32 scales for A76 SDOT."""
    q_i8, scales = quant_mse_i4(W, steps=11)
    fp.write(scales.astype(np.float32).tobytes())
    pairs = q_i8.reshape(-1, 2)
    packed = (pairs[:, 0].astype(np.uint8) & 0x0F) | ((pairs[:, 1].astype(np.uint8) & 0x0F) << 4)
    fp.write(packed.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf_path")
    ap.add_argument("out_dir")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    f, data_off, T = parse_gguf(args.gguf_path)
    H16, H128, S = build_quarot_h2048()
    print(f"[QuaRot] H2048 ready. Parsed {len(T)} GGUF tensors.", flush=True)

    # 1. Embeddings rotated by Q -> emb_quarot_f16.bin
    emb_path = os.path.join(args.out_dir, "emb_quarot_f16.bin")
    with open(emb_path, "wb") as ef:
        ef.write(b"RKE1")
        ef.write(struct.pack("<II", VOCAB, HIDDEN))
        for r0 in range(0, VOCAB, 4096):
            cnt = min(4096, VOCAB - r0)
            blk = load_rows_f32(f, data_off, T["token_embd.weight"], r0, cnt)
            ef.write(apply_right_Q(blk, H16, H128, S).astype(np.float16).tobytes())
    print(f"[EMB] Wrote {emb_path} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Dense / Attention / Shared / lm_head -> minicpm5_dense_rkp4.bin
    #    Router -> minicpm5_router.bin
    #    Routed Experts -> minicpm5_experts_q4.bin
    dense_path = os.path.join(args.out_dir, "minicpm5_dense_rkp4.bin")
    router_path = os.path.join(args.out_dir, "minicpm5_router.bin")
    exp_path = os.path.join(args.out_dir, "minicpm5_experts_q4.bin")
    # Ops: 28*(qkvg + o) + L0(gate, up, d0, d1) + 27*(sh_gu, sh_d) + 10 lm_head = 56 + 4 + 54 + 10 = 124
    total_dense_ops = 124

    with open(dense_path, "wb") as df, open(router_path, "wb") as rf, open(exp_path, "wb") as xf:
        df.write(b"RKP4")
        df.write(struct.pack("<III", N_LAYERS, total_dense_ops, 0))
        rf.write(b"RMR1")
        rf.write(struct.pack("<III", N_LAYERS - 1, N_EXPERTS, HIDDEN))
        xf.write(b"RME4")
        xf.write(struct.pack("<IIII", N_LAYERS - 1, N_EXPERTS, HIDDEN, MOE_INTER))

        for l in range(N_LAYERS):
            tl0 = time.time()
            an = load_rows_f32(f, data_off, T[f"blk.{l}.attn_norm.weight"]).reshape(1, HIDDEN)
            fn = load_rows_f32(f, data_off, T[f"blk.{l}.ffn_norm.weight"]).reshape(1, HIDDEN)

            # Fused Q + Gate + K + V [8704, 2048]
            Wq = load_rows_f32(f, data_off, T[f"blk.{l}.attn_q.weight"])
            Wg = load_rows_f32(f, data_off, T[f"blk.{l}.attn_gate.weight"])
            Wk = load_rows_f32(f, data_off, T[f"blk.{l}.attn_k.weight"])
            Wv = load_rows_f32(f, data_off, T[f"blk.{l}.attn_v.weight"])
            W_qkvg = np.concatenate([Wq, Wg, Wk, Wv], axis=0) * an
            pack_rkp4_op(apply_right_Q(W_qkvg, H16, H128, S), df)

            # O_proj [2048, 4096] (output rotated by Q -> Q^T @ Wo)
            Wo = load_rows_f32(f, data_off, T[f"blk.{l}.attn_output.weight"])
            pack_rkp4_op(apply_right_Q(Wo.T, H16, H128, S).T, df)

            if l == 0:
                Wfg = load_rows_f32(f, data_off, T["blk.0.ffn_gate.weight"]) * fn
                Wfu = load_rows_f32(f, data_off, T["blk.0.ffn_up.weight"]) * fn
                pack_rkp4_op(apply_right_Q(Wfg, H16, H128, S), df)
                pack_rkp4_op(apply_right_Q(Wfu, H16, H128, S), df)
                Wfd = load_rows_f32(f, data_off, T["blk.0.ffn_down.weight"])
                pack_rkp4_op(apply_right_Q(Wfd[:, :4096].T, H16, H128, S).T, df)
                pack_rkp4_op(apply_right_Q(Wfd[:, 4096:].T, H16, H128, S).T, df)
            else:
                # Shared expert fused gate+up [1024, 2048] + down [2048, 512]
                Wsg = load_rows_f32(f, data_off, T[f"blk.{l}.ffn_gate_shexp.weight"]) * fn
                Wsu = load_rows_f32(f, data_off, T[f"blk.{l}.ffn_up_shexp.weight"]) * fn
                pack_rkp4_op(apply_right_Q(np.concatenate([Wsg, Wsu], axis=0), H16, H128, S), df)
                Wsd = load_rows_f32(f, data_off, T[f"blk.{l}.ffn_down_shexp.weight"])
                pack_rkp4_op(apply_right_Q(Wsd.T, H16, H128, S).T, df)

                # Router [160, 2048] (absorbs fn and rotated by Q) + bias [160]
                Wrt = load_rows_f32(f, data_off, T[f"blk.{l}.ffn_gate_inp.weight"]) * fn
                rf.write(apply_right_Q(Wrt, H16, H128, S).astype(np.float32).tobytes())
                brt = load_rows_f32(f, data_off, T[f"blk.{l}.exp_probs_b.bias"]).reshape(N_EXPERTS)
                rf.write(brt.astype(np.float32).tobytes())

                # 160 Routed experts -> RME4 (fused gate_up [1024, 2048] + down [2048, 512])
                m_ge = T[f"blk.{l}.ffn_gate_exps.weight"]
                m_ue = T[f"blk.{l}.ffn_up_exps.weight"]
                m_de = T[f"blk.{l}.ffn_down_exps.weight"]
                for e in range(N_EXPERTS):
                    eg = load_rows_f32(f, data_off, m_ge, e * MOE_INTER, MOE_INTER) * fn
                    eu = load_rows_f32(f, data_off, m_ue, e * MOE_INTER, MOE_INTER) * fn
                    egu_q = apply_right_Q(np.concatenate([eg, eu], axis=0), H16, H128, S)
                    pack_rowmajor_i4(egu_q, xf)
                    ed = load_rows_f32(f, data_off, m_de, e * HIDDEN, HIDDEN)
                    ed_q = apply_right_Q(ed.T, H16, H128, S).T
                    pack_rowmajor_i4(ed_q, xf)

            print(f"[L{l:02d}] packed in {time.time() - tl0:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

        # lm_head (10 chunks x 13056, absorbs output_norm and rotated by Q)
        on = load_rows_f32(f, data_off, T["output_norm.weight"]).reshape(1, HIDDEN)
        for c in range(LM_CHUNKS):
            Wlm = load_rows_f32(f, data_off, T["output.weight"], c * LM_CHUNK, LM_CHUNK) * on
            pack_rkp4_op(apply_right_Q(Wlm, H16, H128, S), df)
        print(f"[LM_HEAD] 10 chunks packed (total {time.time() - t0:.1f}s)", flush=True)

    f.close()
    print(f"[DONE] MiniCPM5-15B-A2.5B packed to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
