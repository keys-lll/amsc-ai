#!/usr/bin/env python3
"""Offline Packer for openbmb/MiniCPM5-15B-A2.5B-DSpark -> 2M-W4A8 RKP4 (3-Core RKNPU).

Produces /userdata/minicpm5_15b/packed_rkp4/minicpm5_dspark_rkp4.bin (~286 MB):
  - Header: "RKD5" + n_layers(5) + block_size(7) + markov_rank(256) + vocab(130560)
  - 5 x fc_block [2048, 2048] (right-rotated by Q, output unrotated)
  - hidden_norm [2048] F32
  - dspark_norm_ratio [2048] F32 (= dspark.norm / target.output_norm)
  - dspark_norm [2048] F32 (for confidence_head input)
  - confidence_head weight [2304] F32 + bias [1] F32
  - For each layer 0..4:
      q_norm [128] F32, k_norm [128] F32
      qkv_noise_op: [4608, 2048] RKP4 (input_layernorm absorbed, right-rotated by Q)
      kv_ctx_op:    [512, 2048]  RKP4 (right-rotated by Q, takes ctx_h @ Q)
      o_proj_op:    [2048, 4096] RKP4 (left-rotated by Q^T)
      gate_op:      [8192, 2048] RKP4 (post_ln absorbed, right-rotated by Q)
      up_op:        [8192, 2048] RKP4 (post_ln absorbed, right-rotated by Q)
      down0_op:     [2048, 4096] RKP4 (left-rotated by Q^T)
      down1_op:     [2048, 4096] RKP4 (left-rotated by Q^T)
  - markov_w1 [130560, 256] FP16
  - markov_w2 [130560, 256] INT8 + per-row FP32 scales [130560]
"""

import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_minicpm5_15b_rkp4 import (
    HIDDEN, DENSE_INTER, VOCAB,
    build_quarot_h2048, apply_right_Q, pack_rkp4_op, parse_gguf, load_rows_f32,
)


def load_safetensors_bf16(st_path):
    f = open(st_path, "rb")
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len))
    data_off = 8 + hdr_len
    return f, data_off, hdr


def read_st_f32(f, data_off, hdr, name):
    meta = hdr[name]
    s0, s1 = meta["data_offsets"]
    f.seek(data_off + s0)
    raw = f.read(s1 - s0)
    dt = meta["dtype"]
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).copy()
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dt == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unsupported dtype {dt} for {name}")
    return arr.reshape(meta["shape"])


def apply_left_QT(mat, H16, H128, S):
    """Compute Q^T @ mat = (mat^T @ Q)^T for mat [2048, K]."""
    return apply_right_Q(mat.T, H16, H128, S).T.copy()


def main():
    st_path = sys.argv[1]
    gguf_path = sys.argv[2]
    out_path = sys.argv[3]

    t0 = time.time()
    H16, H128, S = build_quarot_h2048()
    sf, s_off, shdr = load_safetensors_bf16(st_path)
    gf, g_off, gT = parse_gguf(gguf_path)

    target_out_norm = load_rows_f32(gf, g_off, gT["output_norm.weight"]).reshape(HIDDEN)
    gf.close()

    with open(out_path, "wb") as fp:
        fp.write(b"RKD5")
        fp.write(struct.pack("<IIII", 5, 7, 256, VOCAB))

        # 1. 5 x fc blocks [2048, 2048] right-rotated by Q (takes rotated target h_l, outputs unrotated)
        fc_w = read_st_f32(sf, s_off, shdr, "fc.weight")  # [2048, 10240]
        for i in range(5):
            blk = fc_w[:, i * HIDDEN:(i + 1) * HIDDEN]
            pack_rkp4_op(apply_right_Q(blk, H16, H128, S), fp)
        del fc_w
        print(f"[DSpark] packed 5x fc blocks ({time.time()-t0:.1f}s)", flush=True)

        # 2. Norms & Confidence head
        hidden_norm = read_st_f32(sf, s_off, shdr, "hidden_norm.weight").reshape(HIDDEN)
        dspark_norm = read_st_f32(sf, s_off, shdr, "norm.weight").reshape(HIDDEN)
        norm_ratio = (dspark_norm / np.where(np.abs(target_out_norm) > 1e-8, target_out_norm, 1.0)).astype(np.float32)
        conf_w = read_st_f32(sf, s_off, shdr, "confidence_head.proj.weight").reshape(HIDDEN + 256)
        conf_b = read_st_f32(sf, s_off, shdr, "confidence_head.proj.bias").reshape(1)
        fp.write(hidden_norm.astype(np.float32).tobytes())
        fp.write(norm_ratio.astype(np.float32).tobytes())
        fp.write(dspark_norm.astype(np.float32).tobytes())
        fp.write(conf_w.astype(np.float32).tobytes())
        fp.write(conf_b.astype(np.float32).tobytes())

        # 3. 5 Dense Decoder Layers
        for l in range(5):
            p = f"layers.{l}"
            in_ln = read_st_f32(sf, s_off, shdr, f"{p}.input_layernorm.weight").reshape(HIDDEN)
            po_ln = read_st_f32(sf, s_off, shdr, f"{p}.post_attention_layernorm.weight").reshape(HIDDEN)
            q_n = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.q_norm.weight").reshape(128)
            k_n = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.k_norm.weight").reshape(128)
            fp.write(q_n.astype(np.float32).tobytes())
            fp.write(k_n.astype(np.float32).tobytes())

            wq = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.q_proj.weight")  # [4096, 2048]
            wk = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.k_proj.weight")  # [256, 2048]
            wv = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.v_proj.weight")  # [256, 2048]
            wo = read_st_f32(sf, s_off, shdr, f"{p}.self_attn.o_proj.weight")  # [2048, 4096]

            # qkv_noise (input_layernorm absorbed, right-rotated by Q)
            qkv_n = np.concatenate([wq, wk, wv], axis=0) * in_ln[None, :]
            pack_rkp4_op(apply_right_Q(qkv_n, H16, H128, S), fp)
            # kv_ctx (takes ctx_h @ Q, no input_layernorm)
            kv_c = np.concatenate([wk, wv], axis=0)
            pack_rkp4_op(apply_right_Q(kv_c, H16, H128, S), fp)
            # o_proj (left-rotated by Q^T)
            pack_rkp4_op(apply_left_QT(wo, H16, H128, S), fp)

            wg = read_st_f32(sf, s_off, shdr, f"{p}.mlp.gate_proj.weight") * po_ln[None, :]
            wu = read_st_f32(sf, s_off, shdr, f"{p}.mlp.up_proj.weight") * po_ln[None, :]
            wd = read_st_f32(sf, s_off, shdr, f"{p}.mlp.down_proj.weight")
            pack_rkp4_op(apply_right_Q(wg, H16, H128, S), fp)
            pack_rkp4_op(apply_right_Q(wu, H16, H128, S), fp)
            wd_rot = apply_left_QT(wd, H16, H128, S)
            pack_rkp4_op(wd_rot[:, :4096], fp)
            pack_rkp4_op(wd_rot[:, 4096:], fp)
            print(f"[DSpark] packed layer {l}/4 ({time.time()-t0:.1f}s)", flush=True)

        # 4. Markov Head (w1 FP16 [130560, 256], w2 INT8 [130560, 256] + FP32 scales [130560])
        mw1 = read_st_f32(sf, s_off, shdr, "markov_head.markov_w1.weight").astype(np.float16)
        fp.write(mw1.tobytes())
        del mw1
        mw2 = read_st_f32(sf, s_off, shdr, "markov_head.markov_w2.weight")  # [130560, 256]
        amax = np.max(np.abs(mw2), axis=1)
        sc = np.where(amax > 1e-12, amax / 127.0, 0.0).astype(np.float32)
        q8 = np.clip(np.rint(mw2 / np.where(sc[:, None] > 0, sc[:, None], 1.0)), -127, 127).astype(np.int8)
        fp.write(sc.tobytes())
        fp.write(q8.tobytes())

    sf.close()
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[DSpark DONE] {out_path} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
