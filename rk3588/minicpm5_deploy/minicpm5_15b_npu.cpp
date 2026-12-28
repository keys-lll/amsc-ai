// SPDX-FileCopyrightText: 2026 RK3588 Deeploy Port
// SPDX-License-Identifier: Apache-2.0
//
// MiniCPM5-15B-A2.5B MoE Inference Engine on RK3588:
//   - 2M-W4A8 (QuaRot H2048 + MSE 4-bit RKP4) on 3-Core RKNPU for Attention, L0 Dense, Shared Expert, and 10-chunk lm_head
//   - 4x Cortex-A76 ARMv8.2 SDOT (vdotq_s32) for 16-of-160 Routed Experts (RME4, ~6.53 GB RAM)
//   - Built-in Zero-Cost Prompt-Lookup / N-gram Speculative Draft (--draft, K=3 -> M=4 1-pass Verify)
//   - 4096 context with 256-token chunked Prefill

#include <arm_neon.h>
#include "rknn_matmul_api.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::high_resolution_clock;
static inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------- Model Constants (MiniCPM5-15B-A2.5B) ----------------
static constexpr int32_t HIDDEN = 2048;
static constexpr int32_t DENSE_INTER = 8192;
static constexpr int32_t MOE_INTER = 512;
static constexpr int32_t N_LAYERS = 28;
static constexpr int32_t N_EXPERTS = 160;
static constexpr int32_t TOP_K = 16;
static constexpr float ROUTED_SCALE = 3.66f;
static constexpr int32_t Q_HEADS = 32;
static constexpr int32_t KV_HEADS = 2;
static constexpr int32_t HEAD_DIM = 128;
static constexpr int32_t Q_DIM = Q_HEADS * HEAD_DIM;     // 4096
static constexpr int32_t KV_DIM = KV_HEADS * HEAD_DIM;   // 256
static constexpr int32_t QKVG_DIM = Q_DIM * 2 + KV_DIM * 2; // 8704
static constexpr int32_t VOCAB = 130560;
static constexpr int32_t LM_CHUNKS = 10;
static constexpr int32_t LM_CHUNK = 13056;
static constexpr int32_t TOK_EOS1 = 1;
static constexpr int32_t TOK_EOS2 = 130073;

// ---------------- Thread Pools ----------------
static void pin_to_cpu(int cpu_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

struct SpinPool {
    int n_threads = 0;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    void (*fn)(int, int, void*) = nullptr;
    void* arg = nullptr;

    void init(const std::vector<int>& cpus) {
        n_threads = (int)cpus.size();
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this, i, cpu = cpus[i]]() {
                pin_to_cpu(cpu);
                uint64_t my_gen = 0;
                while (true) {
                    while (gen.load(std::memory_order_acquire) == my_gen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        __asm__ volatile("yield");
                    }
                    my_gen = gen.load(std::memory_order_acquire);
                    fn(i, n_threads, arg);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void dispatch(void (*f)(int, int, void*), void* a) {
        fn = f; arg = a;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < n_threads) __asm__ volatile("yield");
    }

    uint64_t launch(void (*f)(int, int, void*), void* a) {
        fn = f; arg = a;
        done.store(0, std::memory_order_relaxed);
        return gen.fetch_add(1, std::memory_order_release) + 1;
    }

    void wait(uint64_t) {
        while (done.load(std::memory_order_acquire) < n_threads) __asm__ volatile("yield");
    }

    ~SpinPool() {
        stop.store(true, std::memory_order_release);
        for (auto& t : workers) if (t.joinable()) t.join();
    }
};

static SpinPool g_a55;
static SpinPool g_a76;

// ---------------- NEON Math Helpers ----------------
static inline float32x4_t neon_exp_f32(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t ln2 = vdupq_n_f32(0.69314718056f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vmlsq_f32(x, fx, ln2);
    float32x4_t p = vdupq_n_f32(0.0013888889f);
    p = vfmaq_f32(vdupq_n_f32(0.0083333333f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.1666666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t emm = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(emm));
}

static inline float quantize_f32_to_i8_119(const float* src, int8_t* dst, int32_t n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int32_t i = 0; i < n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    float amax = vmaxvq_f32(vmax);
    if (amax < 1e-12f) { std::memset(dst, 0, n); return 0.0f; }
    float sc = amax / 119.0f;
    float32x4_t vinv = vdupq_n_f32(119.0f / amax);
    for (int32_t i = 0; i < n; i += 16) {
        int16x4_t s0 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 0), vinv)));
        int16x4_t s1 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv)));
        int16x4_t s2 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv)));
        int16x4_t s3 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv)));
        int8x16_t b = vcombine_s8(vqmovn_s16(vcombine_s16(s0, s1)), vqmovn_s16(vcombine_s16(s2, s3)));
        vst1q_s8(dst + i, b);
    }
    return sc;
}

static inline void rmsnorm_unit_quant(const float* x, int8_t* dst, float& out_scale, int32_t D) {
    float32x4_t vss = vdupq_n_f32(0.0f), vmax = vdupq_n_f32(0.0f);
    for (int32_t i = 0; i < D; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, vx, vx);
        vmax = vmaxq_f32(vmax, vabsq_f32(vx));
    }
    float rstd = 1.0f / std::sqrt(vaddvq_f32(vss) / (float)D + 1e-6f);
    float amax = vmaxvq_f32(vmax) * rstd;
    if (amax < 1e-12f) { std::memset(dst, 0, D); out_scale = 0.0f; return; }
    out_scale = amax / 119.0f;
    float32x4_t vmul = vdupq_n_f32(rstd * (119.0f / amax));
    for (int32_t i = 0; i < D; i += 16) {
        int16x4_t s0 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 0), vmul)));
        int16x4_t s1 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vmul)));
        int16x4_t s2 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vmul)));
        int16x4_t s3 = vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vmul)));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(vcombine_s16(s0, s1)), vqmovn_s16(vcombine_s16(s2, s3))));
    }
}

static inline void rmsnorm_unit_f32(const float* x, float* y, int32_t D) {
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int32_t i = 0; i < D; i += 4) { float32x4_t vx = vld1q_f32(x + i); vss = vfmaq_f32(vss, vx, vx); }
    float32x4_t vr = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vss) / (float)D + 1e-6f));
    for (int32_t i = 0; i < D; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(x + i), vr));
}

static inline void rmsnorm_weighted_f32(const float* x, const float* w, float* y, int32_t D) {
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int32_t i = 0; i < D; i += 4) { float32x4_t vx = vld1q_f32(x + i); vss = vfmaq_f32(vss, vx, vx); }
    float32x4_t vr = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vss) / (float)D + 1e-6f));
    for (int32_t i = 0; i < D; i += 4) vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vr), vld1q_f32(w + i)));
}

// Exact Sylvester H2048 (H16 kron H128) + sign vector S for QuaRot <-> unrotated transforms (<0.005 ms/tok)
struct QuaRotH2048 {
    float S[HIDDEN];
    bool inited = false;
    void init(uint64_t seed = 0x517CC1B727220A95ULL) {
        if (inited) return;
        uint64_t st = seed;
        for (int i = 0; i < HIDDEN; ++i) {
            st ^= (st >> 12);
            st ^= (st << 25);
            st ^= (st >> 27);
            S[i] = (((st * 0x2545F4914F6CDD1DULL) >> 63) ? 1.0f : -1.0f);
        }
        inited = true;
    }
    static inline void fwht_inplace(float* x, int n) {
        for (int len = 1; len < n; len <<= 1) {
            for (int i = 0; i < n; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = x[i + j], b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
    }
    static inline void apply_H2048(float* x) {
        // 16 blocks of H128
        for (int b = 0; b < 16; ++b) fwht_inplace(x + b * 128, 128);
        // 128 strided H16
        float tmp[16];
        const float sc = 1.0f / std::sqrt((float)HIDDEN);
        for (int j = 0; j < 128; ++j) {
            for (int b = 0; b < 16; ++b) tmp[b] = x[b * 128 + j];
            fwht_inplace(tmp, 16);
            for (int b = 0; b < 16; ++b) x[b * 128 + j] = tmp[b] * sc;
        }
    }
    void apply_Q(const float* in, float* out) const {
        for (int i = 0; i < HIDDEN; ++i) out[i] = in[i] * S[i];
        apply_H2048(out);
    }
    void apply_QT(const float* in, float* out) const {
        std::memcpy(out, in, HIDDEN * sizeof(float));
        apply_H2048(out);
        for (int i = 0; i < HIDDEN; ++i) out[i] *= S[i];
    }
};
static QuaRotH2048 g_quarot;

// ---------------- 2M-W4A8 NPU Operator (RKP4, M={1, 4, 32}) ----------------
static bool g_int4_inited = false;
static rknn_matmul_ctx g_int4_max_ctx = 0;
static rknn_tensor_mem* g_int4_mA[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
static rknn_tensor_mem* g_int4_mC[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};

static bool ensure_int4_arena() {
    if (g_int4_inited) return true;
    rknn_matmul_info info{};
    info.M = 64; info.K = 4096; info.N = 4608;
    info.type = RKNN_INT4_MM_INT4_TO_INT16;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_io_attr io{};
    if (rknn_matmul_create(&g_int4_max_ctx, &info, &io) != 0) return false;
    for (int b = 0; b < 2; ++b) {
        for (int c = 0; c < 3; ++c) {
            g_int4_mA[b][c] = rknn_create_mem(g_int4_max_ctx, io.A.size);
            g_int4_mC[b][c] = rknn_create_mem(g_int4_max_ctx, io.C.size);
            if (!g_int4_mA[b][c] || !g_int4_mC[b][c]) return false;
        }
    }
    g_int4_inited = true;
    return true;
}

static inline void split_i8_to_i4(int8_t x, int8_t& hi, int8_t& lo) {
    int v = (int)x;
    if (v > 119) v = 119; else if (v < -120) v = -120;
    int h = (v >= 0) ? ((v + 8) / 16) : -((-v + 7) / 16);
    hi = (int8_t)h;
    lo = (int8_t)(v - 16 * h);
}

struct Rkp4Op {
    int32_t K = 0, N = 0, N_npu = 0, sn = 0;
    std::vector<float> w_scales;
    rknn_matmul_ctx ctx[3] = {0, 0, 0};
    rknn_tensor_mem* mB[3] = {nullptr, nullptr, nullptr};
    rknn_matmul_io_attr ios[4]{}; // {2, K, sn}, {8, K, sn}, {16, K, sn}, {64, K, sn}
    int last_m2[3] = {-1, -1, -1};
    int last_buf[3] = {-1, -1, -1};

    bool load(FILE* f) {
        uint32_t K_u = 0, N_u = 0, ns = 0;
        if (std::fread(&K_u, 4, 1, f) != 1 || std::fread(&N_u, 4, 1, f) != 1 || std::fread(&ns, 4, 1, f) != 1) return false;
        K = (int32_t)K_u; N = (int32_t)N_u; N_npu = (int32_t)ns; sn = N_npu / 3;
        w_scales.assign(N_npu, 0.0f);
        if (std::fread(w_scales.data(), 4, ns, f) != ns) return false;
        if (!ensure_int4_arena()) return false;
        const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
        rknn_matmul_info info{};
        info.M = 64; info.K = K; info.N = sn;
        info.type = RKNN_INT4_MM_INT4_TO_INT16;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_shape shapes[4] = {{2, K, sn}, {8, K, sn}, {16, K, sn}, {64, K, sn}};
        const size_t per_b = (size_t)K * (size_t)sn / 2;
        for (int c = 0; c < 3; ++c) {
            if (rknn_matmul_create_dynamic_shape(&ctx[c], &info, 4, shapes, ios) != 0) return false;
            rknn_matmul_set_core_mask(ctx[c], masks[c]);
            mB[c] = rknn_create_mem(ctx[c], per_b);
            if (!mB[c] || std::fread(mB[c]->virt_addr, 1, per_b, f) != per_b) return false;
            if (rknn_matmul_set_io_mem(ctx[c], mB[c], &ios[0].B) != 0) return false;
        }
        return true;
    }

    void pack_a_tile(int buf_id, const int8_t* X_i8, int32_t m0, int32_t M_blk, int32_t M_npu) const {
        const int kb_cnt = K >> 5;
        const int32_t M2 = 2 * M_npu;
        uint8_t* dstA0 = static_cast<uint8_t*>(g_int4_mA[buf_id][0]->virt_addr);
        uint8_t* dstA1 = static_cast<uint8_t*>(g_int4_mA[buf_id][1]->virt_addr);
        uint8_t* dstA2 = static_cast<uint8_t*>(g_int4_mA[buf_id][2]->virt_addr);
        if (M_blk <= 2) {
            const size_t a_bytes = (size_t)K * M2 / 2;
            if (M_blk < M_npu) std::memset(dstA0, 0, a_bytes);
            for (int32_t m = 0; m < M_blk; ++m) {
                const int8_t* xm = X_i8 + (size_t)(m0 + m) * K;
                for (int kb = 0; kb < kb_cnt; ++kb) {
                    const int8_t* xk = xm + kb * 32;
                    uint8_t* d_hi = dstA0 + ((size_t)kb * M2 + m) * 16;
                    uint8_t* d_lo = dstA0 + ((size_t)kb * M2 + (M_npu + m)) * 16;
                    for (int i = 0; i < 16; ++i) {
                        int8_t hi0, lo0, hi1, lo1;
                        split_i8_to_i4(xk[2 * i], hi0, lo0);
                        split_i8_to_i4(xk[2 * i + 1], hi1, lo1);
                        d_hi[i] = ((uint8_t)(hi0 & 0x0F)) | (((uint8_t)(hi1 & 0x0F)) << 4);
                        d_lo[i] = ((uint8_t)(lo0 & 0x0F)) | (((uint8_t)(lo1 & 0x0F)) << 4);
                    }
                }
            }
            std::memcpy(dstA1, dstA0, a_bytes);
            std::memcpy(dstA2, dstA0, a_bytes);
            return;
        }
        struct PackCtx {
            const int8_t* X_i8; uint8_t* d0; uint8_t* d1; uint8_t* d2;
            int32_t K, kb_cnt, m0, M_blk, M_npu, M2;
        } pctx{X_i8, dstA0, dstA1, dstA2, K, kb_cnt, m0, M_blk, M_npu, M2};
        g_a76.dispatch([](int tid, int nt, void* p) {
            auto* c = static_cast<PackCtx*>(p);
            int kb_ch = (c->kb_cnt + nt - 1) / nt;
            int kb_s = tid * kb_ch, kb_e = std::min(c->kb_cnt, kb_s + kb_ch);
            if (kb_s >= kb_e) return;
            size_t off_b = (size_t)kb_s * c->M2 * 16;
            size_t len_b = (size_t)(kb_e - kb_s) * c->M2 * 16;
            if (c->M_blk < c->M_npu) std::memset(c->d0 + off_b, 0, len_b);
            for (int kb = kb_s; kb < kb_e; ++kb) {
                uint8_t* base = c->d0 + (size_t)kb * c->M2 * 16;
                for (int32_t m = 0; m < c->M_blk; ++m) {
                    const int8_t* xk = c->X_i8 + (size_t)(c->m0 + m) * c->K + kb * 32;
                    uint8_t* d_hi = base + (size_t)m * 16;
                    uint8_t* d_lo = base + (size_t)(c->M_npu + m) * 16;
                    for (int i = 0; i < 16; ++i) {
                        int8_t hi0, lo0, hi1, lo1;
                        split_i8_to_i4(xk[2 * i], hi0, lo0);
                        split_i8_to_i4(xk[2 * i + 1], hi1, lo1);
                        d_hi[i] = ((uint8_t)(hi0 & 0x0F)) | (((uint8_t)(hi1 & 0x0F)) << 4);
                        d_lo[i] = ((uint8_t)(lo0 & 0x0F)) | (((uint8_t)(lo1 & 0x0F)) << 4);
                    }
                }
            }
            std::memcpy(c->d1 + off_b, c->d0 + off_b, len_b);
            std::memcpy(c->d2 + off_b, c->d0 + off_b, len_b);
        }, &pctx);
    }

    void dequant_c_tile(int buf_id, const float* X_scales, float* Y_f32,
                        int32_t m0, int32_t M_blk, int32_t M_npu, int32_t Y_stride, bool accumulate) {
        if (M_blk == 1 && M_npu == 1) {
            // Fast single-thread NEON path for M=1 (avoids 124x g_a76.dispatch overhead per token!)
            const int32_t total_n = std::min(N_npu, N);
            const int32_t nb_total = total_n / 8;
            const int32_t sn_nb = sn / 8;
            const float* ws = w_scales.data();
            const float xsm = X_scales[m0];
            float* dst_base = Y_f32 + (size_t)m0 * Y_stride;
            const int16_t* c0 = static_cast<const int16_t*>(g_int4_mC[buf_id][0]->virt_addr);
            const int16_t* c1 = static_cast<const int16_t*>(g_int4_mC[buf_id][1]->virt_addr);
            const int16_t* c2 = static_cast<const int16_t*>(g_int4_mC[buf_id][2]->virt_addr);
            const int16_t* cs[3] = {c0, c1, c2};
            const float32x4_t vxs = vdupq_n_f32(xsm);
            for (int32_t nb = 0; nb < nb_total; ++nb) {
                const int cid = nb / sn_nb, local_nb = nb - cid * sn_nb, n0 = nb * 8;
                const int16_t* cb = cs[cid] + (size_t)local_nb * 16;
                int16x8_t vhi = vld1q_s16(cb);
                int16x8_t vlo = vld1q_s16(cb + 8);
                int32x4_t a0 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_low_s16(vhi)), 4), vmovl_s16(vget_low_s16(vlo)));
                int32x4_t a1 = vaddq_s32(vshlq_n_s32(vmovl_s16(vget_high_s16(vhi)), 4), vmovl_s16(vget_high_s16(vlo)));
                float32x4_t f0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a0), vxs), vld1q_f32(ws + n0));
                float32x4_t f1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a1), vxs), vld1q_f32(ws + n0 + 4));
                if (accumulate) {
                    vst1q_f32(dst_base + n0, vaddq_f32(vld1q_f32(dst_base + n0), f0));
                    vst1q_f32(dst_base + n0 + 4, vaddq_f32(vld1q_f32(dst_base + n0 + 4), f1));
                } else {
                    vst1q_f32(dst_base + n0, f0);
                    vst1q_f32(dst_base + n0 + 4, f1);
                }
            }
            return;
        }
        struct DeqCtx { Rkp4Op* s; int buf_id; const float* xs; float* Y; int32_t m0, M_blk, M_npu, Ys; bool acc; }
        dctx{this, buf_id, X_scales, Y_f32, m0, M_blk, M_npu, Y_stride, accumulate};
        g_a76.dispatch([](int tid, int nt, void* p) {
            auto* c = static_cast<DeqCtx*>(p);
            auto* s = c->s;
            const int32_t total_n = std::min(s->N_npu, s->N);
            const int32_t nb_total = total_n / 8;
            const int32_t nb_chunk = (nb_total + nt - 1) / nt;
            const int32_t nb_s = tid * nb_chunk, nb_e = std::min(nb_total, nb_s + nb_chunk);
            const int32_t sn_nb = s->sn / 8, M2 = 2 * c->M_npu;
            const float* ws = s->w_scales.data();
            for (int32_t nb = nb_s; nb < nb_e; ++nb) {
                const int cid = nb / sn_nb, local_nb = nb - cid * sn_nb, n0 = nb * 8;
                const int16_t* c_base = static_cast<const int16_t*>(g_int4_mC[c->buf_id][cid]->virt_addr) + (size_t)local_nb * M2 * 8;
                for (int32_t m = 0; m < c->M_blk; ++m) {
                    const float xsm = c->xs[c->m0 + m];
                    const int16_t* hi = c_base + (size_t)m * 8;
                    const int16_t* lo = c_base + (size_t)(c->M_npu + m) * 8;
                    float* dst = c->Y + (size_t)(c->m0 + m) * c->Ys + n0;
                    for (int i = 0; i < 8; ++i) {
                        int32_t acc_i = 16 * (int32_t)hi[i] + (int32_t)lo[i];
                        float v = (float)acc_i * xsm * ws[n0 + i];
                        if (c->acc) dst[i] += v; else dst[i] = v;
                    }
                }
            }
        }, &dctx);
    }

    struct SubCtx { Rkp4Op* s; int shape_idx; int M2; int buf_id; };
    static void npu_submit_fn(int cid, int, void* p) {
        auto* c = static_cast<SubCtx*>(p);
        auto* s = c->s;
        if (s->last_m2[cid] != c->M2 || s->last_buf[cid] != c->buf_id) {
            rknn_matmul_shape sh{c->M2, s->K, s->sn};
            rknn_matmul_set_dynamic_shape(s->ctx[cid], &sh);
            rknn_matmul_set_io_mem(s->ctx[cid], g_int4_mA[c->buf_id][cid], &s->ios[c->shape_idx].A);
            rknn_matmul_set_io_mem(s->ctx[cid], g_int4_mC[c->buf_id][cid], &s->ios[c->shape_idx].C);
            s->last_m2[cid] = c->M2; s->last_buf[cid] = c->buf_id;
        }
        rknn_matmul_run(s->ctx[cid]);
    }

    void run(const int8_t* X_i8, const float* X_scales, float* Y_f32, int32_t M_valid, int32_t Y_stride, bool accumulate = false) {
        int n_tiles = (M_valid + 31) / 32;
        if (n_tiles == 1) {
            int32_t M_npu = (M_valid == 1) ? 1 : ((M_valid <= 4) ? 4 : ((M_valid <= 8) ? 8 : 32));
            int shape_idx = (M_npu == 1) ? 0 : ((M_npu == 4) ? 1 : ((M_npu == 8) ? 2 : 3));
            pack_a_tile(0, X_i8, 0, M_valid, M_npu);
            SubCtx sctx{this, shape_idx, 2 * M_npu, 0};
            g_a55.dispatch(npu_submit_fn, &sctx);
            dequant_c_tile(0, X_scales, Y_f32, 0, M_valid, M_npu, Y_stride, accumulate);
            return;
        }
        int prev_buf = 0, prev_m0 = 0, prev_blk = 0, prev_npu = 0;
        uint64_t g = 0;
        SubCtx sctxs[2];
        for (int t = 0; t < n_tiles; ++t) {
            int buf = t & 1;
            int32_t m0 = t * 32, M_blk = std::min<int32_t>(32, M_valid - m0);
            int32_t M_npu = (M_blk == 1) ? 1 : ((M_blk <= 4) ? 4 : ((M_blk <= 8) ? 8 : 32));
            int shape_idx = (M_npu == 1) ? 0 : ((M_npu == 4) ? 1 : ((M_npu == 8) ? 2 : 3));
            pack_a_tile(buf, X_i8, m0, M_blk, M_npu);
            if (t > 0) {
                g_a55.wait(g);
                sctxs[buf] = {this, shape_idx, 2 * M_npu, buf};
                g = g_a55.launch(npu_submit_fn, &sctxs[buf]);
                dequant_c_tile(prev_buf, X_scales, Y_f32, prev_m0, prev_blk, prev_npu, Y_stride, accumulate);
            } else {
                sctxs[buf] = {this, shape_idx, 2 * M_npu, buf};
                g = g_a55.launch(npu_submit_fn, &sctxs[buf]);
            }
            prev_buf = buf; prev_m0 = m0; prev_blk = M_blk; prev_npu = M_npu;
        }
        g_a55.wait(g);
        dequant_c_tile(prev_buf, X_scales, Y_f32, prev_m0, prev_blk, prev_npu, Y_stride, accumulate);
    }
};

// ---------------- Shared-Context 3-Core RKNPU MoE Operator ----------------
struct MoeNpuMatmul {
    int32_t K = 0, N = 0, N_npu = 0, sn = 0;
    size_t shard_b = 0;
    size_t shard2_valid_b = 0; // non-zero bytes in shard 2 (skips 12.5% zero-padded tail!)
    rknn_matmul_ctx ctx[2][3] = {{0, 0, 0}, {0, 0, 0}};
    rknn_tensor_mem* mB[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    rknn_matmul_io_attr ios[4]{}; // shapes: M2 = {8, 16, 32, 64} -> M_npu = {4, 8, 16, 32}
    int last_m2[2][3] = {{-1, -1, -1}, {-1, -1, -1}};

    bool init(int32_t k, int32_t n, int32_t n_npu) {
        K = k; N = n; N_npu = n_npu; sn = N_npu / 3;
        shard_b = (size_t)sn * K / 2;
        int32_t rem_n = std::max<int32_t>(0, N - 2 * sn);
        int32_t rem_n_pad = ((rem_n + 63) / 64) * 64;
        shard2_valid_b = (size_t)rem_n_pad * K / 2;
        if (!ensure_int4_arena()) return false;
        const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
        rknn_matmul_info info{};
        info.M = 64; info.K = K; info.N = sn;
        info.type = RKNN_INT4_MM_INT4_TO_INT16;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_shape shapes[4] = {{8, K, sn}, {16, K, sn}, {32, K, sn}, {64, K, sn}};
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 3; ++c) {
                if (rknn_matmul_create_dynamic_shape(&ctx[b][c], &info, 4, shapes, ios) != 0) return false;
                rknn_matmul_set_core_mask(ctx[b][c], masks[c]);
                mB[b][c] = rknn_create_mem(ctx[b][c], shard_b);
                if (!mB[b][c]) return false;
                if (c == 2 && shard2_valid_b < shard_b) {
                    std::memset(static_cast<uint8_t*>(mB[b][c]->virt_addr) + shard2_valid_b, 0, shard_b - shard2_valid_b);
                    rknn_mem_sync(ctx[b][c], mB[b][c], RKNN_MEMORY_SYNC_TO_DEVICE);
                }
                // Bind B ONCE at init — never call set_io_mem(B) per expert!
                if (rknn_matmul_set_io_mem(ctx[b][c], mB[b][c], &ios[0].B) != 0) return false;
            }
        }
        return true;
    }

    struct SubCtx { MoeNpuMatmul* s; int shape_idx; int M2; int buf_id; bool sync_b; };
    static void npu_submit_fn(int cid, int, void* p) {
        auto* c = static_cast<SubCtx*>(p);
        auto* s = c->s;
        int b = c->buf_id;
        if (s->last_m2[b][cid] != c->M2) {
            rknn_matmul_shape sh{c->M2, s->K, s->sn};
            rknn_matmul_set_dynamic_shape(s->ctx[b][cid], &sh);
            rknn_matmul_set_io_mem(s->ctx[b][cid], g_int4_mA[b][cid], &s->ios[c->shape_idx].A);
            rknn_matmul_set_io_mem(s->ctx[b][cid], g_int4_mC[b][cid], &s->ios[c->shape_idx].C);
            s->last_m2[b][cid] = c->M2;
        }
        if (c->sync_b) rknn_mem_sync(s->ctx[b][cid], s->mB[b][cid], RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(s->ctx[b][cid]);
    }
};

static MoeNpuMatmul g_moe_gu;
static MoeNpuMatmul g_moe_dn;

// Parallel helpers for double-buffered 3-Core NPU MoE Prefill (skips zero-padded tail of shard 2!)
static void moe_copy_b_parallel(MoeNpuMatmul& op, int buf, const uint8_t* src_rkp4) {
    struct CopyBCtx { MoeNpuMatmul* op; int buf; const uint8_t* src; } ctx{&op, buf, src_rkp4};
    g_a76.dispatch([](int tid, int nt, void* p) {
        auto* c = static_cast<CopyBCtx*>(p);
        size_t sb = c->op->shard_b;
        size_t sb2 = c->op->shard2_valid_b;
        size_t ch = (sb + nt - 1) / nt;
        size_t s0 = (size_t)tid * ch, s1 = std::min(sb, s0 + ch);
        if (s0 < s1) {
            size_t len = s1 - s0;
            std::memcpy(static_cast<uint8_t*>(c->op->mB[c->buf][0]->virt_addr) + s0, c->src + s0, len);
            std::memcpy(static_cast<uint8_t*>(c->op->mB[c->buf][1]->virt_addr) + s0, c->src + sb + s0, len);
        }
        size_t ch2 = (sb2 + nt - 1) / nt;
        size_t p0 = (size_t)tid * ch2, p1 = std::min(sb2, p0 + ch2);
        if (p0 < p1) {
            std::memcpy(static_cast<uint8_t*>(c->op->mB[c->buf][2]->virt_addr) + p0, c->src + 2 * sb + p0, p1 - p0);
        }
    }, &ctx);
}

static void moe_presplit_x_parallel(const int8_t* X_q, uint8_t* X_hi, uint8_t* X_lo, int32_t M) {
    struct PreCtx { const int8_t* X_q; uint8_t* X_hi; uint8_t* X_lo; int32_t M; } ctx{X_q, X_hi, X_lo, M};
    g_a76.dispatch([](int tid, int nt, void* p) {
        auto* c = static_cast<PreCtx*>(p);
        for (int m = tid; m < c->M; m += nt) {
            const int8_t* xm = c->X_q + (size_t)m * HIDDEN;
            uint8_t* d_hi = c->X_hi + (size_t)m * (HIDDEN / 2);
            uint8_t* d_lo = c->X_lo + (size_t)m * (HIDDEN / 2);
            for (int i = 0; i < HIDDEN / 2; ++i) {
                int8_t hi0, lo0, hi1, lo1;
                split_i8_to_i4(xm[2 * i], hi0, lo0);
                split_i8_to_i4(xm[2 * i + 1], hi1, lo1);
                d_hi[i] = ((uint8_t)(hi0 & 0x0F)) | (((uint8_t)(hi1 & 0x0F)) << 4);
                d_lo[i] = ((uint8_t)(lo0 & 0x0F)) | (((uint8_t)(lo1 & 0x0F)) << 4);
            }
        }
    }, &ctx);
}

static void moe_pack_a_gu_parallel(int buf, const uint8_t* X_hi, const uint8_t* X_lo,
                                   const std::pair<int32_t, float>* lst, int t0, int M_blk, int M_npu) {
    struct PackGuCtx {
        const uint8_t* X_hi; const uint8_t* X_lo; const std::pair<int32_t, float>* lst;
        uint8_t* d0; uint8_t* d1; uint8_t* d2;
        int t0, M_blk, M_npu, M2;
    } ctx{X_hi, X_lo, lst,
          static_cast<uint8_t*>(g_int4_mA[buf][0]->virt_addr),
          static_cast<uint8_t*>(g_int4_mA[buf][1]->virt_addr),
          static_cast<uint8_t*>(g_int4_mA[buf][2]->virt_addr),
          t0, M_blk, M_npu, 2 * M_npu};
    g_a76.dispatch([](int tid, int nt, void* p) {
        auto* c = static_cast<PackGuCtx*>(p);
        constexpr int kb_cnt = HIDDEN / 32; // 64
        int kb_ch = (kb_cnt + nt - 1) / nt;
        int kb_s = tid * kb_ch, kb_e = std::min(kb_cnt, kb_s + kb_ch);
        if (kb_s >= kb_e) return;
        size_t off_b = (size_t)kb_s * c->M2 * 16;
        size_t len_b = (size_t)(kb_e - kb_s) * c->M2 * 16;
        if (c->M_blk < c->M_npu) std::memset(c->d0 + off_b, 0, len_b);
        for (int kb = kb_s; kb < kb_e; ++kb) {
            uint8_t* base = c->d0 + (size_t)kb * c->M2 * 16;
            size_t x_kb_off = (size_t)kb * 16;
            for (int m = 0; m < c->M_blk; ++m) {
                size_t tok_off = (size_t)c->lst[c->t0 + m].first * (HIDDEN / 2) + x_kb_off;
                std::memcpy(base + (size_t)m * 16, c->X_hi + tok_off, 16);
                std::memcpy(base + (size_t)(c->M_npu + m) * 16, c->X_lo + tok_off, 16);
            }
        }
        std::memcpy(c->d1 + off_b, c->d0 + off_b, len_b);
        std::memcpy(c->d2 + off_b, c->d0 + off_b, len_b);
    }, &ctx);
}

static void moe_swiglu_pack_dn_parallel(int buf, const float* gu_sc, const float* X_sc,
                                        const std::pair<int32_t, float>* lst, int t0, int M_blk, int M_npu,
                                        float* out_act_sc) {
    const int M2 = 2 * M_npu;
    uint8_t* d0 = static_cast<uint8_t*>(g_int4_mA[buf][0]->virt_addr);
    uint8_t* d1 = static_cast<uint8_t*>(g_int4_mA[buf][1]->virt_addr);
    uint8_t* d2 = static_cast<uint8_t*>(g_int4_mA[buf][2]->virt_addr);
    if (M_blk < M_npu) {
        size_t a_bytes = (size_t)MOE_INTER * M2 / 2;
        std::memset(d0, 0, a_bytes);
        std::memset(d1, 0, a_bytes);
        std::memset(d2, 0, a_bytes);
    }
    struct SwiPackCtx {
        const int16_t* c0; const int16_t* c1; const int16_t* c2;
        const float* gu_sc; const float* X_sc; const std::pair<int32_t, float>* lst;
        uint8_t* d0; uint8_t* d1; uint8_t* d2; float* out_sc;
        int t0, M_blk, M_npu, M2;
    } ctx{static_cast<const int16_t*>(g_int4_mC[buf][0]->virt_addr),
          static_cast<const int16_t*>(g_int4_mC[buf][1]->virt_addr),
          static_cast<const int16_t*>(g_int4_mC[buf][2]->virt_addr),
          gu_sc, X_sc, lst, d0, d1, d2, out_act_sc, t0, M_blk, M_npu, M2};
    g_a76.dispatch([](int tid, int nt, void* p) {
        auto* c = static_cast<SwiPackCtx*>(p);
        const int16_t* cs[3] = {c->c0, c->c1, c->c2};
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        alignas(16) float g_buf[MOE_INTER], u_buf[MOE_INTER];
        alignas(16) int8_t act_q[MOE_INTER];
        for (int m = tid; m < c->M_blk; m += nt) {
            const int tok = c->lst[c->t0 + m].first;
            const float xsm = c->X_sc[tok];
            // Dequant gate (rows 0..511 -> nb 0..63) and up (rows 512..1023 -> nb 64..127)
            for (int nb = 0; nb < 64; ++nb) {
                int cid = (nb < 48) ? 0 : 1;
                int lnb = (nb < 48) ? nb : (nb - 48);
                const int16_t* cb = cs[cid] + (size_t)lnb * c->M2 * 8;
                const int16_t* hi = cb + (size_t)m * 8;
                const int16_t* lo = cb + (size_t)(c->M_npu + m) * 8;
                int n0 = nb * 8;
                for (int i = 0; i < 8; ++i) {
                    g_buf[n0 + i] = (float)(16 * (int32_t)hi[i] + (int32_t)lo[i]) * xsm * c->gu_sc[n0 + i];
                }
            }
            for (int nb = 64; nb < 128; ++nb) {
                int cid = (nb < 96) ? 1 : 2;
                int lnb = (nb < 96) ? (nb - 48) : (nb - 96);
                const int16_t* cb = cs[cid] + (size_t)lnb * c->M2 * 8;
                const int16_t* hi = cb + (size_t)m * 8;
                const int16_t* lo = cb + (size_t)(c->M_npu + m) * 8;
                int n0 = (nb - 64) * 8;
                int ws0 = nb * 8;
                for (int i = 0; i < 8; ++i) {
                    u_buf[n0 + i] = (float)(16 * (int32_t)hi[i] + (int32_t)lo[i]) * xsm * c->gu_sc[ws0 + i];
                }
            }
            for (int i = 0; i < MOE_INTER; i += 4) {
                float32x4_t gv = vld1q_f32(g_buf + i);
                float32x4_t uv = vld1q_f32(u_buf + i);
                float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(gv))));
                vst1q_f32(g_buf + i, vmulq_f32(vmulq_f32(gv, sig), uv));
            }
            c->out_sc[m] = quantize_f32_to_i8_119(g_buf, act_q, MOE_INTER) * c->lst[c->t0 + m].second;
            constexpr int kb_cnt = MOE_INTER / 32; // 16
            for (int kb = 0; kb < kb_cnt; ++kb) {
                const int8_t* xk = act_q + kb * 32;
                size_t off_hi = ((size_t)kb * c->M2 + m) * 16;
                size_t off_lo = ((size_t)kb * c->M2 + (c->M_npu + m)) * 16;
                uint8_t hi_b[16], lo_b[16];
                for (int i = 0; i < 16; ++i) {
                    int8_t hi0, lo0, hi1, lo1;
                    split_i8_to_i4(xk[2 * i], hi0, lo0);
                    split_i8_to_i4(xk[2 * i + 1], hi1, lo1);
                    hi_b[i] = ((uint8_t)(hi0 & 0x0F)) | (((uint8_t)(hi1 & 0x0F)) << 4);
                    lo_b[i] = ((uint8_t)(lo0 & 0x0F)) | (((uint8_t)(lo1 & 0x0F)) << 4);
                }
                std::memcpy(c->d0 + off_hi, hi_b, 16); std::memcpy(c->d0 + off_lo, lo_b, 16);
                std::memcpy(c->d1 + off_hi, hi_b, 16); std::memcpy(c->d1 + off_lo, lo_b, 16);
                std::memcpy(c->d2 + off_hi, hi_b, 16); std::memcpy(c->d2 + off_lo, lo_b, 16);
            }
        }
    }, &ctx);
}

static void moe_dequant_dn_scatter_add(int buf, const float* dn_sc, const float* act_sc,
                                       const std::pair<int32_t, float>* lst, int t0, int M_blk, int M_npu,
                                       float* hidden) {
    struct DeqDnCtx {
        const int16_t* c0; const int16_t* c1; const int16_t* c2;
        const float* dn_sc; const float* act_sc; const std::pair<int32_t, float>* lst;
        float* hidden; int t0, M_blk, M_npu, M2;
    } ctx{static_cast<const int16_t*>(g_int4_mC[buf][0]->virt_addr),
          static_cast<const int16_t*>(g_int4_mC[buf][1]->virt_addr),
          static_cast<const int16_t*>(g_int4_mC[buf][2]->virt_addr),
          dn_sc, act_sc, lst, hidden, t0, M_blk, M_npu, 2 * M_npu};
    g_a76.dispatch([](int tid, int nt, void* p) {
        auto* c = static_cast<DeqDnCtx*>(p);
        const int16_t* cs[3] = {c->c0, c->c1, c->c2};
        constexpr int nb_total = HIDDEN / 8; // 256
        constexpr int sn_nb = 768 / 8;       // 96
        int nb_ch = (nb_total + nt - 1) / nt;
        int nb_s = tid * nb_ch, nb_e = std::min(nb_total, nb_s + nb_ch);
        for (int nb = nb_s; nb < nb_e; ++nb) {
            int cid = nb / sn_nb, lnb = nb - cid * sn_nb, n0 = nb * 8;
            const int16_t* cb = cs[cid] + (size_t)lnb * c->M2 * 8;
            for (int m = 0; m < c->M_blk; ++m) {
                int tok = c->lst[c->t0 + m].first;
                float sc_m = c->act_sc[m];
                const int16_t* hi = cb + (size_t)m * 8;
                const int16_t* lo = cb + (size_t)(c->M_npu + m) * 8;
                float* dst = c->hidden + (size_t)tok * HIDDEN + n0;
                for (int i = 0; i < 8; ++i) {
                    dst[i] += (float)(16 * (int32_t)hi[i] + (int32_t)lo[i]) * sc_m * c->dn_sc[n0 + i];
                }
            }
        }
    }, &ctx);
}

// ---------------- ARMv8.2 NEON SDOT RMP4-Native Sequential Streaming INT4 GEMV/GEMM ----------------
// Streams [sh][nb][kb][nl=64][16B] 100% sequentially (zero strided jumps!) and deinterleaves x once per kb
// so we eliminate vzipq_s8 and vandq_u8 completely (only 2 shifts + 2 SDOT per 32 weights!).
static inline void gemv_rmp4_sdot(const uint8_t* w_rkp4, const float* w_sc,
                                  const int8_t* x_q, float x_sc,
                                  float* out, int32_t N, int32_t K, int32_t N_npu, bool accumulate) {
    const int32_t sn = N_npu / 3;
    const int32_t nb_cnt = sn / 64;
    const int32_t kb_cnt = K / 32;
    const size_t shard_b = (size_t)sn * K / 2;
    // Pre-deinterleave x_q into even/odd nibbles once (K <= 2048 -> 2 KB in L1)
    alignas(16) int8_t x_ev[2048 / 2], x_od[2048 / 2];
    for (int kb = 0; kb < kb_cnt; ++kb) {
        int8x16x2_t uz = vuzpq_s8(vld1q_s8(x_q + kb * 32), vld1q_s8(x_q + kb * 32 + 16));
        vst1q_s8(x_ev + kb * 16, uz.val[0]);
        vst1q_s8(x_od + kb * 16, uz.val[1]);
    }
    alignas(16) int32_t acc[64];
    for (int sh = 0; sh < 3; ++sh) {
        const uint8_t* w_sh = w_rkp4 + (size_t)sh * shard_b;
        for (int nb = 0; nb < nb_cnt; ++nb) {
            const int32_t row_base = sh * sn + nb * 64;
            if (row_base >= N) break;
            const int32_t nl_max = std::min<int32_t>(64, N - row_base);
            std::memset(acc, 0, sizeof(acc));
            const uint8_t* w_nb = w_sh + (size_t)nb * kb_cnt * (64 * 16);
            for (int kb = 0; kb < kb_cnt; kb += 2) {
                int8x16_t xe0 = vld1q_s8(x_ev + (kb + 0) * 16);
                int8x16_t xo0 = vld1q_s8(x_od + (kb + 0) * 16);
                int8x16_t xe1 = vld1q_s8(x_ev + (kb + 1) * 16);
                int8x16_t xo1 = vld1q_s8(x_od + (kb + 1) * 16);
                const uint8_t* wp0 = w_nb + (size_t)(kb + 0) * (64 * 16);
                const uint8_t* wp1 = wp0 + (64 * 16);
                __builtin_prefetch(wp0 + 128 * 16, 0, 0);
                __builtin_prefetch(wp0 + 192 * 16, 0, 0);
                for (int nl = 0; nl < nl_max; nl += 4) {
                    int8x16_t a0 = vreinterpretq_s8_u8(vld1q_u8(wp0 + (nl + 0) * 16));
                    int8x16_t a1 = vreinterpretq_s8_u8(vld1q_u8(wp0 + (nl + 1) * 16));
                    int8x16_t a2 = vreinterpretq_s8_u8(vld1q_u8(wp0 + (nl + 2) * 16));
                    int8x16_t a3 = vreinterpretq_s8_u8(vld1q_u8(wp0 + (nl + 3) * 16));
                    int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(a0, 4), 4), xe0), vshrq_n_s8(a0, 4), xo0);
                    int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(a1, 4), 4), xe0), vshrq_n_s8(a1, 4), xo0);
                    int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(a2, 4), 4), xe0), vshrq_n_s8(a2, 4), xo0);
                    int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vshrq_n_s8(vshlq_n_s8(a3, 4), 4), xe0), vshrq_n_s8(a3, 4), xo0);
                    int8x16_t b0 = vreinterpretq_s8_u8(vld1q_u8(wp1 + (nl + 0) * 16));
                    int8x16_t b1 = vreinterpretq_s8_u8(vld1q_u8(wp1 + (nl + 1) * 16));
                    int8x16_t b2 = vreinterpretq_s8_u8(vld1q_u8(wp1 + (nl + 2) * 16));
                    int8x16_t b3 = vreinterpretq_s8_u8(vld1q_u8(wp1 + (nl + 3) * 16));
                    s0 = vdotq_s32(vdotq_s32(s0, vshrq_n_s8(vshlq_n_s8(b0, 4), 4), xe1), vshrq_n_s8(b0, 4), xo1);
                    s1 = vdotq_s32(vdotq_s32(s1, vshrq_n_s8(vshlq_n_s8(b1, 4), 4), xe1), vshrq_n_s8(b1, 4), xo1);
                    s2 = vdotq_s32(vdotq_s32(s2, vshrq_n_s8(vshlq_n_s8(b2, 4), 4), xe1), vshrq_n_s8(b2, 4), xo1);
                    s3 = vdotq_s32(vdotq_s32(s3, vshrq_n_s8(vshlq_n_s8(b3, 4), 4), xe1), vshrq_n_s8(b3, 4), xo1);
                    int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    vst1q_s32(acc + nl, vaddq_s32(vld1q_s32(acc + nl), sum4));
                }
            }
            float32x4_t vxs = vdupq_n_f32(x_sc);
            for (int nl = 0; nl < nl_max; nl += 4) {
                float32x4_t v = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc + nl)), vxs), vld1q_f32(w_sc + row_base + nl));
                if (accumulate) vst1q_f32(out + row_base + nl, vaddq_f32(vld1q_f32(out + row_base + nl), v));
                else            vst1q_f32(out + row_base + nl, v);
            }
        }
    }
}

// Multi-token (1..4 tokens) sequential streaming RMP4 SDOT: reads weight matrix ONCE for all tokens!
static inline void gemm_rmp4_sdot_multi(const uint8_t* w_rkp4, const float* w_sc,
                                        const int8_t* const* x_qs, const float* x_scs, int cnt,
                                        float* const* outs, int32_t N, int32_t K, int32_t N_npu, bool accumulate) {
    if (cnt == 1) {
        gemv_rmp4_sdot(w_rkp4, w_sc, x_qs[0], x_scs[0], outs[0], N, K, N_npu, accumulate);
        return;
    }
    const int32_t sn = N_npu / 3;
    const int32_t nb_cnt = sn / 64;
    const int32_t kb_cnt = K / 32;
    const size_t shard_b = (size_t)sn * K / 2;
    alignas(16) int8_t x_ev[4][2048 / 2], x_od[4][2048 / 2];
    for (int t = 0; t < cnt; ++t) {
        for (int kb = 0; kb < kb_cnt; ++kb) {
            int8x16x2_t uz = vuzpq_s8(vld1q_s8(x_qs[t] + kb * 32), vld1q_s8(x_qs[t] + kb * 32 + 16));
            vst1q_s8(x_ev[t] + kb * 16, uz.val[0]);
            vst1q_s8(x_od[t] + kb * 16, uz.val[1]);
        }
    }
    alignas(16) int32_t acc[4][64];
    for (int sh = 0; sh < 3; ++sh) {
        const uint8_t* w_sh = w_rkp4 + (size_t)sh * shard_b;
        for (int nb = 0; nb < nb_cnt; ++nb) {
            const int32_t row_base = sh * sn + nb * 64;
            if (row_base >= N) break;
            const int32_t nl_max = std::min<int32_t>(64, N - row_base);
            for (int t = 0; t < cnt; ++t) std::memset(acc[t], 0, sizeof(acc[t]));
            const uint8_t* w_nb = w_sh + (size_t)nb * kb_cnt * (64 * 16);
            for (int kb = 0; kb < kb_cnt; ++kb) {
                int8x16_t xe[4], xo[4];
                for (int t = 0; t < cnt; ++t) {
                    xe[t] = vld1q_s8(x_ev[t] + kb * 16);
                    xo[t] = vld1q_s8(x_od[t] + kb * 16);
                }
                const uint8_t* wp = w_nb + (size_t)kb * (64 * 16);
                __builtin_prefetch(wp + 64 * 16, 0, 0);
                __builtin_prefetch(wp + 128 * 16, 0, 0);
                for (int nl = 0; nl < nl_max; nl += 4) {
                    int8x16_t wb0 = vreinterpretq_s8_u8(vld1q_u8(wp + (nl + 0) * 16));
                    int8x16_t wb1 = vreinterpretq_s8_u8(vld1q_u8(wp + (nl + 1) * 16));
                    int8x16_t wb2 = vreinterpretq_s8_u8(vld1q_u8(wp + (nl + 2) * 16));
                    int8x16_t wb3 = vreinterpretq_s8_u8(vld1q_u8(wp + (nl + 3) * 16));
                    int8x16_t l0 = vshrq_n_s8(vshlq_n_s8(wb0, 4), 4), h0 = vshrq_n_s8(wb0, 4);
                    int8x16_t l1 = vshrq_n_s8(vshlq_n_s8(wb1, 4), 4), h1 = vshrq_n_s8(wb1, 4);
                    int8x16_t l2 = vshrq_n_s8(vshlq_n_s8(wb2, 4), 4), h2 = vshrq_n_s8(wb2, 4);
                    int8x16_t l3 = vshrq_n_s8(vshlq_n_s8(wb3, 4), 4), h3 = vshrq_n_s8(wb3, 4);
                    for (int t = 0; t < cnt; ++t) {
                        int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, xe[t]), h0, xo[t]);
                        int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l1, xe[t]), h1, xo[t]);
                        int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l2, xe[t]), h2, xo[t]);
                        int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l3, xe[t]), h3, xo[t]);
                        int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                        vst1q_s32(acc[t] + nl, vaddq_s32(vld1q_s32(acc[t] + nl), sum4));
                    }
                }
            }
            for (int t = 0; t < cnt; ++t) {
                float32x4_t vxs = vdupq_n_f32(x_scs[t]);
                for (int nl = 0; nl < nl_max; nl += 4) {
                    float32x4_t v = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(acc[t] + nl)), vxs), vld1q_f32(w_sc + row_base + nl));
                    if (accumulate) vst1q_f32(outs[t] + row_base + nl, vaddq_f32(vld1q_f32(outs[t] + row_base + nl), v));
                    else            vst1q_f32(outs[t] + row_base + nl, v);
                }
            }
        }
    }
}

// ---------------- Model & State ----------------
struct LayerOps {
    Rkp4Op qkvg, o_proj;
    // L0 dense
    Rkp4Op f_gate, f_up, f_down0, f_down1;
    // L1..27 MoE shared expert + router
    Rkp4Op sh_gu, sh_down;
    std::vector<float> router_w; // [160 * 2048]
    std::vector<float> router_b; // [160]
};

struct MiniCPM5Model {
    std::vector<uint16_t> emb_f16;
    std::vector<LayerOps> layers;
    std::vector<Rkp4Op> lm_head;
    std::vector<float> rope_inv_freq;

    // mmap'd RMP4 experts (~7.17 GB, 3-Core NPU INT4 NATIVE layout)
    int exp_fd = -1;
    size_t exp_size = 0;
    const uint8_t* exp_base = nullptr;
    static constexpr int32_t GU_N_NPU = 1152;
    static constexpr int32_t GU_SN = 384;
    static constexpr int32_t DN_N_NPU = 2304;
    static constexpr int32_t DN_SN = 768;
    static constexpr size_t GU_SC_B = (size_t)GU_N_NPU * 4;
    static constexpr size_t GU_SHARD_B = (size_t)GU_SN * HIDDEN / 2;
    static constexpr size_t GU_PK_B = 3 * GU_SHARD_B;
    static constexpr size_t DN_SC_B = (size_t)DN_N_NPU * 4;
    static constexpr size_t DN_SHARD_B = (size_t)DN_SN * MOE_INTER / 2;
    static constexpr size_t DN_PK_B = 3 * DN_SHARD_B;
    static constexpr size_t EXP_STRIDE = GU_SC_B + GU_PK_B + DN_SC_B + DN_PK_B;

    bool load(const std::string& dir) {
        FILE* fe = std::fopen((dir + "/emb_quarot_f16.bin").c_str(), "rb");
        if (!fe) return false;
        char mag[4]; uint32_t v, h;
        std::fread(mag, 1, 4, fe); std::fread(&v, 4, 1, fe); std::fread(&h, 4, 1, fe);
        emb_f16.resize((size_t)VOCAB * HIDDEN);
        std::fread(emb_f16.data(), 2, emb_f16.size(), fe);
        std::fclose(fe);

        FILE* df = std::fopen((dir + "/minicpm5_dense_rkp4.bin").c_str(), "rb");
        FILE* rf = std::fopen((dir + "/minicpm5_router.bin").c_str(), "rb");
        if (!df || !rf) return false;
        uint32_t nl, nops, res, ne, hd;
        std::fread(mag, 1, 4, df); std::fread(&nl, 4, 1, df); std::fread(&nops, 4, 1, df); std::fread(&res, 4, 1, df);
        std::fread(mag, 1, 4, rf); std::fread(&nl, 4, 1, rf); std::fread(&ne, 4, 1, rf); std::fread(&hd, 4, 1, rf);

        layers.resize(N_LAYERS);
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& ly = layers[l];
            if (!ly.qkvg.load(df) || !ly.o_proj.load(df)) return false;
            if (l == 0) {
                if (!ly.f_gate.load(df) || !ly.f_up.load(df) || !ly.f_down0.load(df) || !ly.f_down1.load(df)) return false;
            } else {
                if (!ly.sh_gu.load(df) || !ly.sh_down.load(df)) return false;
                ly.router_w.resize((size_t)N_EXPERTS * HIDDEN);
                ly.router_b.resize(N_EXPERTS);
                std::fread(ly.router_w.data(), 4, ly.router_w.size(), rf);
                std::fread(ly.router_b.data(), 4, ly.router_b.size(), rf);
            }
        }
        lm_head.resize(LM_CHUNKS);
        for (int c = 0; c < LM_CHUNKS; ++c) if (!lm_head[c].load(df)) return false;
        std::fclose(df); std::fclose(rf);

        if (!g_moe_gu.init(HIDDEN, 2 * MOE_INTER, GU_N_NPU)) return false;
        if (!g_moe_dn.init(MOE_INTER, HIDDEN, DN_N_NPU)) return false;

        exp_fd = ::open((dir + "/minicpm5_experts_rkp4.bin").c_str(), O_RDONLY);
        if (exp_fd < 0) return false;
        struct stat st{};
        fstat(exp_fd, &st);
        exp_size = (size_t)st.st_size;
        void* p = mmap(nullptr, exp_size, PROT_READ, MAP_PRIVATE, exp_fd, 0);
        if (p == MAP_FAILED) return false;
        exp_base = static_cast<const uint8_t*>(p) + 20; // 4B magic + 4*4B header

        rope_inv_freq.resize(HEAD_DIM / 2);
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            rope_inv_freq[i] = 1.0f / std::pow(5000000.0f, (float)(2 * i) / (float)HEAD_DIM);
        }
        return true;
    }

    void lookup_embed(int32_t tok, float* out) const {
        const uint16_t* src = emb_f16.data() + (size_t)tok * HIDDEN;
        for (int i = 0; i < HIDDEN; ++i) { __fp16 h; std::memcpy(&h, &src[i], 2); out[i] = (float)h; }
    }

    ~MiniCPM5Model() {
        if (exp_base) munmap(const_cast<uint8_t*>(exp_base - 20), exp_size);
        if (exp_fd >= 0) ::close(exp_fd);
    }
};

struct TreeSpec {
    int32_t M = 0;
    int32_t tok[16]{};
    int32_t depth[16]{};
    int32_t parent[16]{};
    uint16_t anc_mask[16]{}; // bit j set iff node j is ancestor of (or equal to) node m
};

struct KVState {
    int32_t max_seq = 4608, max_M = 512, seq_len = 0;
    std::vector<std::vector<float>> k_cache, v_cache;
    std::vector<float> hidden, q_sc, qkvg_buf, attn_out, proj_out, gate_buf, up_buf, sh_gu_buf, sh_out, moe_out, x_norm;
    std::vector<int8_t> q_in, d0_in, d1_in;
    std::vector<uint8_t> x_hi, x_lo;
    std::vector<float> d0_sc, d1_sc;
    std::vector<float> thr_buf[4];
    std::vector<float> rope_cos, rope_sin, router_logits;
    bool capture_dspark = false;
    std::vector<float> dspark_feat[5]; // target_layer_ids = {1, 7, 13, 19, 25}

    void init(int32_t ms = 4096, int32_t mm = 512) {
        max_seq = ms; max_M = mm; seq_len = 0;
        k_cache.resize(N_LAYERS); v_cache.resize(N_LAYERS);
        for (int l = 0; l < N_LAYERS; ++l) {
            k_cache[l].assign((size_t)max_seq * KV_DIM, 0.0f);
            v_cache[l].assign((size_t)max_seq * KV_DIM, 0.0f);
        }
        hidden.resize((size_t)max_M * HIDDEN);
        x_norm.resize((size_t)max_M * HIDDEN);
        q_in.resize((size_t)max_M * DENSE_INTER);
        x_hi.resize((size_t)max_M * (HIDDEN / 2));
        x_lo.resize((size_t)max_M * (HIDDEN / 2));
        q_sc.resize(max_M);
        qkvg_buf.resize((size_t)max_M * QKVG_DIM);
        attn_out.resize((size_t)max_M * Q_DIM);
        proj_out.resize((size_t)max_M * HIDDEN);
        gate_buf.resize((size_t)max_M * DENSE_INTER);
        up_buf.resize((size_t)max_M * DENSE_INTER);
        sh_gu_buf.resize((size_t)max_M * 2 * MOE_INTER);
        sh_out.resize((size_t)max_M * HIDDEN);
        moe_out.resize((size_t)max_M * HIDDEN);
        d0_in.resize((size_t)max_M * 4096); d1_in.resize((size_t)max_M * 4096);
        d0_sc.resize(max_M); d1_sc.resize(max_M);
        for (int t = 0; t < 4; ++t) thr_buf[t].resize((size_t)max_M * HIDDEN);
        rope_cos.resize((size_t)max_M * (HEAD_DIM / 2));
        rope_sin.resize((size_t)max_M * (HEAD_DIM / 2));
        router_logits.resize((size_t)max_M * N_EXPERTS);
        for (int i = 0; i < 5; ++i) dspark_feat[i].resize((size_t)max_M * HIDDEN);
    }
};

static void forward_batch(MiniCPM5Model& mdl, KVState& st, const float* X_in, int32_t M,
                          float* logits_out, int32_t n_logits_tail, const TreeSpec* tree = nullptr) {
    static const int prof_lvl = []() { const char* e = std::getenv("PROF"); return e ? std::atoi(e) : 0; }();
    const bool do_prof = (prof_lvl > 0);
    double t_norm = 0, t_qkvg = 0, t_att = 0, t_oproj = 0, t_l0 = 0, t_shexp = 0, t_router = 0, t_moe = 0, t_lm = 0;
    double tm_cpb = 0, tm_pack = 0, tm_wait = 0, tm_swi = 0, tm_deq = 0, tm_cpu = 0;
    int tm_ntasks = 0, tm_ncpu = 0;
    std::memcpy(st.hidden.data(), X_in, (size_t)M * HIDDEN * sizeof(float));

    // Precompute RoPE cos/sin once for all 28 layers (uses tree->depth[m] when verifying a Draft Tree!)
    for (int m = 0; m < M; ++m) {
        int32_t pos = st.seq_len + (tree ? tree->depth[m] : m);
        float* cs = st.rope_cos.data() + (size_t)m * (HEAD_DIM / 2);
        float* sn = st.rope_sin.data() + (size_t)m * (HEAD_DIM / 2);
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            float ang = (float)pos * mdl.rope_inv_freq[i];
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
        }
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        auto& ly = mdl.layers[l];
        auto tp = Clock::now();
        if (M >= 8) {
            struct NqCtx { const float* h; int8_t* q; float* sc; int32_t M; } nctx{st.hidden.data(), st.q_in.data(), st.q_sc.data(), M};
            g_a76.dispatch([](int tid, int nt, void* p) {
                auto* c = static_cast<NqCtx*>(p);
                for (int m = tid; m < c->M; m += nt)
                    rmsnorm_unit_quant(c->h + (size_t)m * HIDDEN, c->q + (size_t)m * HIDDEN, c->sc[m], HIDDEN);
            }, &nctx);
        } else {
            for (int m = 0; m < M; ++m)
                rmsnorm_unit_quant(st.hidden.data() + (size_t)m * HIDDEN, st.q_in.data() + (size_t)m * HIDDEN, st.q_sc[m], HIDDEN);
        }
        if (do_prof) { t_norm += ms_since(tp); tp = Clock::now(); }
        ly.qkvg.run(st.q_in.data(), st.q_sc.data(), st.qkvg_buf.data(), M, QKVG_DIM);
        if (do_prof) { t_qkvg += ms_since(tp); tp = Clock::now(); }

        // 1) RoPE on K (2 heads) + write K, V to cache
        for (int m = 0; m < M; ++m) {
            int32_t pos = st.seq_len + m;
            const float* cs = st.rope_cos.data() + (size_t)m * (HEAD_DIM / 2);
            const float* sn = st.rope_sin.data() + (size_t)m * (HEAD_DIM / 2);
            float* km = st.qkvg_buf.data() + (size_t)m * QKVG_DIM + 2 * Q_DIM;
            float* vm = km + KV_DIM;
            for (int h = 0; h < KV_HEADS; ++h) {
                float* kh = km + h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float k0 = kh[i], k1 = kh[i + HEAD_DIM / 2];
                    kh[i] = k0 * cs[i] - k1 * sn[i];
                    kh[i + HEAD_DIM / 2] = k1 * cs[i] + k0 * sn[i];
                }
            }
            std::memcpy(st.k_cache[l].data() + (size_t)pos * KV_DIM, km, KV_DIM * sizeof(float));
            std::memcpy(st.v_cache[l].data() + (size_t)pos * KV_DIM, vm, KV_DIM * sizeof(float));
        }

        // 2) Single dispatch per layer over 32 Q-heads (4-head register-blocked GQA + optional Tree Attention mask!)
        struct AttnBatchCtx {
            float* qkvg; const float* kc; const float* vc; float* out;
            const float* rcos; const float* rsin; int32_t seq_len, M;
            const uint16_t* anc_mask;
        } actx{st.qkvg_buf.data(), st.k_cache[l].data(), st.v_cache[l].data(), st.attn_out.data(),
               st.rope_cos.data(), st.rope_sin.data(), st.seq_len, M, tree ? tree->anc_mask : nullptr};
        g_a76.dispatch([](int tid, int nt, void* p) {
            auto* c = static_cast<AttnBatchCtx*>(p);
            int ch = Q_HEADS / nt, hs = tid * ch, he = hs + ch; // 8 heads per thread, all same kvh!
            const float scale = 1.0f / std::sqrt((float)HEAD_DIM);
            alignas(16) float sc4[4][4608];
            const float32x4_t v_one = vdupq_n_f32(1.0f);
            for (int h = hs; h < he; h += 4) {
                const int kvh = h / (Q_HEADS / KV_HEADS);
                const float* kc_h = c->kc + kvh * HEAD_DIM;
                const float* vc_h = c->vc + kvh * HEAD_DIM;
                for (int m = 0; m < c->M; ++m) {
                    const int32_t kv_len = c->seq_len + m + 1;
                    const uint16_t amask = c->anc_mask ? c->anc_mask[m] : 0xFFFF;
                    float* q0p = c->qkvg + (size_t)m * QKVG_DIM + (h + 0) * HEAD_DIM;
                    float* q1p = q0p + HEAD_DIM;
                    float* q2p = q1p + HEAD_DIM;
                    float* q3p = q2p + HEAD_DIM;
                    const float* cs = c->rcos + (size_t)m * (HEAD_DIM / 2);
                    const float* sn = c->rsin + (size_t)m * (HEAD_DIM / 2);
                    // RoPE on 4 Q heads
                    for (int hh = 0; hh < 4; ++hh) {
                        float* qh = q0p + hh * HEAD_DIM;
                        for (int i = 0; i < HEAD_DIM / 2; i += 4) {
                            float32x4_t qa = vld1q_f32(qh + i);
                            float32x4_t qb = vld1q_f32(qh + i + HEAD_DIM / 2);
                            float32x4_t vc = vld1q_f32(cs + i);
                            float32x4_t vs = vld1q_f32(sn + i);
                            vst1q_f32(qh + i, vmlsq_f32(vmulq_f32(qa, vc), qb, vs));
                            vst1q_f32(qh + i + HEAD_DIM / 2, vfmaq_f32(vmulq_f32(qb, vc), qa, vs));
                        }
                    }
                    // 4-head shared-K dot product (reads K once for 4 Q heads!)
                    float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    for (int s = 0; s < kv_len; ++s) {
                        if (c->anc_mask && s >= c->seq_len && !((amask >> (s - c->seq_len)) & 1)) {
                            sc4[0][s] = sc4[1][s] = sc4[2][s] = sc4[3][s] = -1e30f;
                            continue;
                        }
                        const float* kh = kc_h + (size_t)s * KV_DIM;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        for (int d = 0; d < HEAD_DIM; d += 4) {
                            float32x4_t kv = vld1q_f32(kh + d);
                            a0 = vfmaq_f32(a0, vld1q_f32(q0p + d), kv);
                            a1 = vfmaq_f32(a1, vld1q_f32(q1p + d), kv);
                            a2 = vfmaq_f32(a2, vld1q_f32(q2p + d), kv);
                            a3 = vfmaq_f32(a3, vld1q_f32(q3p + d), kv);
                        }
                        float s0 = vaddvq_f32(a0) * scale; sc4[0][s] = s0; if (s0 > mx[0]) mx[0] = s0;
                        float s1 = vaddvq_f32(a1) * scale; sc4[1][s] = s1; if (s1 > mx[1]) mx[1] = s1;
                        float s2 = vaddvq_f32(a2) * scale; sc4[2][s] = s2; if (s2 > mx[2]) mx[2] = s2;
                        float s3 = vaddvq_f32(a3) * scale; sc4[3][s] = s3; if (s3 > mx[3]) mx[3] = s3;
                    }
                    // Softmax for 4 heads (normalized in place)
                    for (int hh = 0; hh < 4; ++hh) {
                        float* sc = sc4[hh];
                        float32x4_t vmx = vdupq_n_f32(mx[hh]), vsum = vdupq_n_f32(0.0f);
                        int s = 0;
                        for (; s + 3 < kv_len; s += 4) {
                            float32x4_t e = neon_exp_f32(vsubq_f32(vld1q_f32(sc + s), vmx));
                            vst1q_f32(sc + s, e);
                            vsum = vaddq_f32(vsum, e);
                        }
                        float sum = vaddvq_f32(vsum);
                        for (; s < kv_len; ++s) { sc[s] = std::exp(sc[s] - mx[hh]); sum += sc[s]; }
                        float inv = 1.0f / sum;
                        float32x4_t vinv = vdupq_n_f32(inv);
                        int s2 = 0;
                        for (; s2 + 3 < kv_len; s2 += 4) vst1q_f32(sc + s2, vmulq_f32(vld1q_f32(sc + s2), vinv));
                        for (; s2 < kv_len; ++s2) sc[s2] *= inv;
                    }
                    // 4-head register-blocked V-sum (16 floats x 4 heads = 16 NEON accumulators, zero dst load/store!)
                    float* d0p = c->out + (size_t)m * Q_DIM + (h + 0) * HEAD_DIM;
                    float* d1p = d0p + HEAD_DIM;
                    float* d2p = d1p + HEAD_DIM;
                    float* d3p = d2p + HEAD_DIM;
                    const float* g0p = c->qkvg + (size_t)m * QKVG_DIM + Q_DIM + (h + 0) * HEAD_DIM;
                    for (int db = 0; db < HEAD_DIM; db += 16) {
                        float32x4_t o00 = vdupq_n_f32(0.0f), o01 = vdupq_n_f32(0.0f), o02 = vdupq_n_f32(0.0f), o03 = vdupq_n_f32(0.0f);
                        float32x4_t o10 = vdupq_n_f32(0.0f), o11 = vdupq_n_f32(0.0f), o12 = vdupq_n_f32(0.0f), o13 = vdupq_n_f32(0.0f);
                        float32x4_t o20 = vdupq_n_f32(0.0f), o21 = vdupq_n_f32(0.0f), o22 = vdupq_n_f32(0.0f), o23 = vdupq_n_f32(0.0f);
                        float32x4_t o30 = vdupq_n_f32(0.0f), o31 = vdupq_n_f32(0.0f), o32 = vdupq_n_f32(0.0f), o33 = vdupq_n_f32(0.0f);
                        for (int s = 0; s < kv_len; ++s) {
                            const float* vh = vc_h + (size_t)s * KV_DIM + db;
                            float32x4_t v0 = vld1q_f32(vh + 0), v1 = vld1q_f32(vh + 4);
                            float32x4_t v2 = vld1q_f32(vh + 8), v3 = vld1q_f32(vh + 12);
                            float32x4_t w0 = vdupq_n_f32(sc4[0][s]);
                            o00 = vfmaq_f32(o00, w0, v0); o01 = vfmaq_f32(o01, w0, v1); o02 = vfmaq_f32(o02, w0, v2); o03 = vfmaq_f32(o03, w0, v3);
                            float32x4_t w1 = vdupq_n_f32(sc4[1][s]);
                            o10 = vfmaq_f32(o10, w1, v0); o11 = vfmaq_f32(o11, w1, v1); o12 = vfmaq_f32(o12, w1, v2); o13 = vfmaq_f32(o13, w1, v3);
                            float32x4_t w2 = vdupq_n_f32(sc4[2][s]);
                            o20 = vfmaq_f32(o20, w2, v0); o21 = vfmaq_f32(o21, w2, v1); o22 = vfmaq_f32(o22, w2, v2); o23 = vfmaq_f32(o23, w2, v3);
                            float32x4_t w3 = vdupq_n_f32(sc4[3][s]);
                            o30 = vfmaq_f32(o30, w3, v0); o31 = vfmaq_f32(o31, w3, v1); o32 = vfmaq_f32(o32, w3, v2); o33 = vfmaq_f32(o33, w3, v3);
                        }
                        vst1q_f32(d0p + db + 0, o00); vst1q_f32(d0p + db + 4, o01); vst1q_f32(d0p + db + 8, o02); vst1q_f32(d0p + db + 12, o03);
                        vst1q_f32(d1p + db + 0, o10); vst1q_f32(d1p + db + 4, o11); vst1q_f32(d1p + db + 8, o12); vst1q_f32(d1p + db + 12, o13);
                        vst1q_f32(d2p + db + 0, o20); vst1q_f32(d2p + db + 4, o21); vst1q_f32(d2p + db + 8, o22); vst1q_f32(d2p + db + 12, o23);
                        vst1q_f32(d3p + db + 0, o30); vst1q_f32(d3p + db + 4, o31); vst1q_f32(d3p + db + 8, o32); vst1q_f32(d3p + db + 12, o33);
                    }
                    // Apply sigmoid gate to all 4 heads
                    for (int hh = 0; hh < 4; ++hh) {
                        float* dst = d0p + hh * HEAD_DIM;
                        const float* gh = g0p + hh * HEAD_DIM;
                        for (int d = 0; d < HEAD_DIM; d += 4) {
                            float32x4_t gv = vld1q_f32(gh + d);
                            float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(gv))));
                            vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), sig));
                        }
                    }
                }
            }
        }, &actx);
        if (do_prof) { t_att += ms_since(tp); tp = Clock::now(); }

        if (M >= 8) {
            struct QqCtx { const float* a; int8_t* q; float* sc; int32_t M; } qqctx{st.attn_out.data(), st.q_in.data(), st.q_sc.data(), M};
            g_a76.dispatch([](int tid, int nt, void* p) {
                auto* c = static_cast<QqCtx*>(p);
                for (int m = tid; m < c->M; m += nt)
                    c->sc[m] = quantize_f32_to_i8_119(c->a + (size_t)m * Q_DIM, c->q + (size_t)m * Q_DIM, Q_DIM);
            }, &qqctx);
        } else {
            for (int m = 0; m < M; ++m)
                st.q_sc[m] = quantize_f32_to_i8_119(st.attn_out.data() + (size_t)m * Q_DIM, st.q_in.data() + (size_t)m * Q_DIM, Q_DIM);
        }
        ly.o_proj.run(st.q_in.data(), st.q_sc.data(), st.proj_out.data(), M, HIDDEN);
        for (size_t i = 0; i < (size_t)M * HIDDEN; i += 4) {
            vst1q_f32(st.hidden.data() + i, vaddq_f32(vld1q_f32(st.hidden.data() + i), vld1q_f32(st.proj_out.data() + i)));
        }
        if (do_prof) { t_oproj += ms_since(tp); tp = Clock::now(); }

        // Pre-FFN RMSNorm (unit) + quantize
        if (M >= 8) {
            struct NfCtx { const float* h; float* xn; int8_t* q; float* sc; int32_t M; } nfctx{st.hidden.data(), st.x_norm.data(), st.q_in.data(), st.q_sc.data(), M};
            g_a76.dispatch([](int tid, int nt, void* p) {
                auto* c = static_cast<NfCtx*>(p);
                for (int m = tid; m < c->M; m += nt) {
                    rmsnorm_unit_f32(c->h + (size_t)m * HIDDEN, c->xn + (size_t)m * HIDDEN, HIDDEN);
                    c->sc[m] = quantize_f32_to_i8_119(c->xn + (size_t)m * HIDDEN, c->q + (size_t)m * HIDDEN, HIDDEN);
                }
            }, &nfctx);
        } else {
            for (int m = 0; m < M; ++m) {
                rmsnorm_unit_f32(st.hidden.data() + (size_t)m * HIDDEN, st.x_norm.data() + (size_t)m * HIDDEN, HIDDEN);
                st.q_sc[m] = quantize_f32_to_i8_119(st.x_norm.data() + (size_t)m * HIDDEN, st.q_in.data() + (size_t)m * HIDDEN, HIDDEN);
            }
        }
        if (do_prof) { t_norm += ms_since(tp); tp = Clock::now(); }

        if (l == 0) {
            ly.f_gate.run(st.q_in.data(), st.q_sc.data(), st.gate_buf.data(), M, DENSE_INTER);
            ly.f_up.run(st.q_in.data(), st.q_sc.data(), st.up_buf.data(), M, DENSE_INTER);
            for (int m = 0; m < M; ++m) {
                float* gm = st.gate_buf.data() + (size_t)m * DENSE_INTER;
                const float* um = st.up_buf.data() + (size_t)m * DENSE_INTER;
                for (int i = 0; i < DENSE_INTER; ++i) gm[i] = (gm[i] / (1.0f + std::exp(-gm[i]))) * um[i];
                st.d0_sc[m] = quantize_f32_to_i8_119(gm, st.d0_in.data() + (size_t)m * 4096, 4096);
                st.d1_sc[m] = quantize_f32_to_i8_119(gm + 4096, st.d1_in.data() + (size_t)m * 4096, 4096);
            }
            ly.f_down0.run(st.d0_in.data(), st.d0_sc.data(), st.proj_out.data(), M, HIDDEN, false);
            ly.f_down1.run(st.d1_in.data(), st.d1_sc.data(), st.proj_out.data(), M, HIDDEN, true);
            for (size_t i = 0; i < (size_t)M * HIDDEN; i += 4) {
                vst1q_f32(st.hidden.data() + i, vaddq_f32(vld1q_f32(st.hidden.data() + i), vld1q_f32(st.proj_out.data() + i)));
            }
            if (do_prof) { t_l0 += ms_since(tp); }
        } else {
            const uint8_t* layer_exp = mdl.exp_base + (size_t)(l - 1) * N_EXPERTS * MiniCPM5Model::EXP_STRIDE;
            if (M == 1) {
                // Overlapped M=1 Decode:
                //   Phase 1: 3-Core NPU runs sh_gu  || 4x A76 runs Router + Top-16
                //   Phase 2: 3-Core NPU runs sh_down -> A55 joins 4x A76 on 7-Core dynamic work-stealing MoE!
                ly.sh_gu.pack_a_tile(0, st.q_in.data(), 0, 1, 1);
                Rkp4Op::SubCtx sctx_gu{&ly.sh_gu, 0, 2, 0};
                uint64_t g_sh = g_a55.launch(Rkp4Op::npu_submit_fn, &sctx_gu);

                const float* xn = st.x_norm.data();
                float probs[N_EXPERTS], scores[N_EXPERTS];
                struct R1Ctx { const float* xn; const float* rw; const float* rb; float* probs; float* scores; }
                r1ctx{xn, ly.router_w.data(), ly.router_b.data(), probs, scores};
                g_a76.dispatch([](int tid, int nt, void* p) {
                    auto* c = static_cast<R1Ctx*>(p);
                    int ch = (N_EXPERTS + nt - 1) / nt, es = tid * ch, ee = std::min(N_EXPERTS, es + ch);
                    for (int e = es; e < ee; ++e) {
                        const float* rw = c->rw + (size_t)e * HIDDEN;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < HIDDEN; i += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(c->xn + i), vld1q_f32(rw + i));
                            a1 = vfmaq_f32(a1, vld1q_f32(c->xn + i + 4), vld1q_f32(rw + i + 4));
                        }
                        float pr = 1.0f / (1.0f + std::exp(-vaddvq_f32(vaddq_f32(a0, a1))));
                        c->probs[e] = pr; c->scores[e] = pr + c->rb[e];
                    }
                }, &r1ctx);
                int idx[N_EXPERTS];
                for (int e = 0; e < N_EXPERTS; ++e) idx[e] = e;
                std::partial_sort(idx, idx + TOP_K, idx + N_EXPERTS, [&](int a, int b) { return scores[a] > scores[b]; });

                // Optional Route B: Decode Top-K cap (MOE_TOP_K) or adaptive cumulative-weight pruning (MOE_PRUNE_THRESH)
                static const int dec_top_k = []() {
                    const char* e = std::getenv("MOE_TOP_K");
                    int v = e ? std::atoi(e) : TOP_K;
                    return std::max(1, std::min((int)TOP_K, v));
                }();
                static const float prune_thresh = []() {
                    const char* e = std::getenv("MOE_PRUNE_THRESH");
                    return e ? (float)std::atof(e) : 0.0f;
                }();
                int active_k = dec_top_k;
                if (prune_thresh > 0.0f) {
                    float tot16 = 0.0f;
                    for (int k = 0; k < TOP_K; ++k) tot16 += probs[idx[k]];
                    float cum = 0.0f;
                    active_k = 0;
                    for (int k = 0; k < dec_top_k; ++k) {
                        cum += probs[idx[k]];
                        active_k = k + 1;
                        if (active_k >= 6 && cum >= tot16 * prune_thresh) break;
                    }
                }
                float wsum = 0.0f, ew[TOP_K];
                for (int k = 0; k < active_k; ++k) { ew[k] = probs[idx[k]]; wsum += ew[k]; }
                float inv_w = ROUTED_SCALE / (wsum + 1e-20f);
                for (int k = 0; k < active_k; ++k) ew[k] *= inv_w;

                g_a55.wait(g_sh);
                ly.sh_gu.dequant_c_tile(0, st.q_sc.data(), st.sh_gu_buf.data(), 0, 1, 1, 2 * MOE_INTER, false);
                {
                    float* gm = st.sh_gu_buf.data();
                    const float* um = gm + MOE_INTER;
                    const float32x4_t v_one = vdupq_n_f32(1.0f);
                    for (int i = 0; i < MOE_INTER; i += 4) {
                        float32x4_t g = vld1q_f32(gm + i), u = vld1q_f32(um + i);
                        float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(g))));
                        vst1q_f32(gm + i, vmulq_f32(vmulq_f32(g, sig), u));
                    }
                    st.d0_sc[0] = quantize_f32_to_i8_119(gm, st.d0_in.data(), MOE_INTER);
                }
                ly.sh_down.pack_a_tile(0, st.d0_in.data(), 0, 1, 1);
                if (do_prof) { t_shexp += ms_since(tp); tp = Clock::now(); }

                // Pure 4x A76 static-split MoE (saturates 21.6 GB/s with ZERO A55 stragglers!) overlapped with NPU sh_down
                alignas(16) float thr_out[4][HIDDEN];
                Rkp4Op::SubCtx sctx_dn{&ly.sh_down, 0, 2, 0};
                uint64_t g55 = g_a55.launch(Rkp4Op::npu_submit_fn, &sctx_dn);
                struct MoeCtx {
                    const uint8_t* layer_exp; const int8_t* x_q; float x_sc;
                    const int* top_idx; const float* top_w; float (*thr_out)[HIDDEN]; int active_k;
                } mctx{layer_exp, st.q_in.data(), st.q_sc[0], idx, ew, thr_out, active_k};
                g_a76.dispatch([](int tid, int nt, void* p) {
                    auto* c = static_cast<MoeCtx*>(p);
                    float* acc_out = c->thr_out[tid];
                    std::memset(acc_out, 0, HIDDEN * sizeof(float));
                    alignas(16) float gu_out[2 * MOE_INTER];
                    alignas(16) int8_t act_q[MOE_INTER];
                    const float32x4_t v_one = vdupq_n_f32(1.0f);
                    for (int k = tid; k < c->active_k; k += nt) {
                        int e = c->top_idx[k];
                        float w_e = c->top_w[k];
                        const uint8_t* ep = c->layer_exp + (size_t)e * MiniCPM5Model::EXP_STRIDE;
                        const float* gu_sc = reinterpret_cast<const float*>(ep);
                        const uint8_t* gu_pk = ep + MiniCPM5Model::GU_SC_B;
                        const float* dn_sc = reinterpret_cast<const float*>(gu_pk + MiniCPM5Model::GU_PK_B);
                        const uint8_t* dn_pk = reinterpret_cast<const uint8_t*>(dn_sc) + MiniCPM5Model::DN_SC_B;
                        gemv_rmp4_sdot(gu_pk, gu_sc, c->x_q, c->x_sc, gu_out, 2 * MOE_INTER, HIDDEN, MiniCPM5Model::GU_N_NPU, false);
                        for (int r = 0; r < MOE_INTER; r += 4) {
                            float32x4_t gv = vld1q_f32(gu_out + r);
                            float32x4_t uv = vld1q_f32(gu_out + MOE_INTER + r);
                            float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(gv))));
                            vst1q_f32(gu_out + r, vmulq_f32(vmulq_f32(gv, sig), uv));
                        }
                        float a_sc = quantize_f32_to_i8_119(gu_out, act_q, MOE_INTER) * w_e;
                        gemv_rmp4_sdot(dn_pk, dn_sc, act_q, a_sc, acc_out, HIDDEN, MOE_INTER, MiniCPM5Model::DN_N_NPU, true);
                    }
                }, &mctx);
                g_a55.wait(g55);
                ly.sh_down.dequant_c_tile(0, st.d0_sc.data(), st.sh_out.data(), 0, 1, 1, HIDDEN, false);

                float* hm = st.hidden.data();
                const float* sm = st.sh_out.data();
                for (int i = 0; i < HIDDEN; i += 4) {
                    float32x4_t v = vaddq_f32(vld1q_f32(hm + i), vld1q_f32(sm + i));
                    v = vaddq_f32(v, vaddq_f32(vld1q_f32(thr_out[0] + i), vld1q_f32(thr_out[1] + i)));
                    v = vaddq_f32(v, vaddq_f32(vld1q_f32(thr_out[2] + i), vld1q_f32(thr_out[3] + i)));
                    vst1q_f32(hm + i, v);
                }
                if (do_prof) { t_moe += ms_since(tp); }
            } else {
                // 1. Shared Expert on 3-Core NPU (M > 1)
                ly.sh_gu.run(st.q_in.data(), st.q_sc.data(), st.sh_gu_buf.data(), M, 2 * MOE_INTER);
                if (M >= 8) {
                    struct ShSwiCtx { float* gu; int8_t* d0; float* sc; int32_t M; } shctx{st.sh_gu_buf.data(), st.d0_in.data(), st.d0_sc.data(), M};
                    g_a76.dispatch([](int tid, int nt, void* p) {
                        auto* c = static_cast<ShSwiCtx*>(p);
                        const float32x4_t v_one = vdupq_n_f32(1.0f);
                        for (int m = tid; m < c->M; m += nt) {
                            float* gm = c->gu + (size_t)m * (2 * MOE_INTER);
                            const float* um = gm + MOE_INTER;
                            for (int i = 0; i < MOE_INTER; i += 4) {
                                float32x4_t g = vld1q_f32(gm + i);
                                float32x4_t u = vld1q_f32(um + i);
                                float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(g))));
                                vst1q_f32(gm + i, vmulq_f32(vmulq_f32(g, sig), u));
                            }
                            c->sc[m] = quantize_f32_to_i8_119(gm, c->d0 + (size_t)m * MOE_INTER, MOE_INTER);
                        }
                    }, &shctx);
                } else {
                    for (int m = 0; m < M; ++m) {
                        float* gm = st.sh_gu_buf.data() + (size_t)m * (2 * MOE_INTER);
                        const float* um = gm + MOE_INTER;
                        for (int i = 0; i < MOE_INTER; ++i) gm[i] = (gm[i] / (1.0f + std::exp(-gm[i]))) * um[i];
                        st.d0_sc[m] = quantize_f32_to_i8_119(gm, st.d0_in.data() + (size_t)m * MOE_INTER, MOE_INTER);
                    }
                }
                ly.sh_down.run(st.d0_in.data(), st.d0_sc.data(), st.sh_out.data(), M, HIDDEN);
                if (do_prof) { t_shexp += ms_since(tp); tp = Clock::now(); }
                // Parallel 4-token register-blocked F32 Router GEMM on 4x Cortex-A76
                struct RouterCtx {
                    const float* x_norm; const float* rw; float* out; int32_t M;
                } rctx{st.x_norm.data(), ly.router_w.data(), st.router_logits.data(), M};
                g_a76.dispatch([](int tid, int nt, void* p) {
                    auto* c = static_cast<RouterCtx*>(p);
                    int e_ch = (N_EXPERTS + nt - 1) / nt;
                    int e_s = tid * e_ch, e_e = std::min(N_EXPERTS, e_s + e_ch);
                    for (int e = e_s; e < e_e; ++e) {
                        const float* rw = c->rw + (size_t)e * HIDDEN;
                        int m = 0;
                        for (; m + 3 < c->M; m += 4) {
                            const float* x0 = c->x_norm + (size_t)(m + 0) * HIDDEN;
                            const float* x1 = c->x_norm + (size_t)(m + 1) * HIDDEN;
                            const float* x2 = c->x_norm + (size_t)(m + 2) * HIDDEN;
                            const float* x3 = c->x_norm + (size_t)(m + 3) * HIDDEN;
                            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                            for (int i = 0; i < HIDDEN; i += 4) {
                                float32x4_t w = vld1q_f32(rw + i);
                                a0 = vfmaq_f32(a0, vld1q_f32(x0 + i), w);
                                a1 = vfmaq_f32(a1, vld1q_f32(x1 + i), w);
                                a2 = vfmaq_f32(a2, vld1q_f32(x2 + i), w);
                                a3 = vfmaq_f32(a3, vld1q_f32(x3 + i), w);
                            }
                            c->out[(size_t)(m + 0) * N_EXPERTS + e] = vaddvq_f32(a0);
                            c->out[(size_t)(m + 1) * N_EXPERTS + e] = vaddvq_f32(a1);
                            c->out[(size_t)(m + 2) * N_EXPERTS + e] = vaddvq_f32(a2);
                            c->out[(size_t)(m + 3) * N_EXPERTS + e] = vaddvq_f32(a3);
                        }
                        for (; m < c->M; ++m) {
                            const float* xm = c->x_norm + (size_t)m * HIDDEN;
                            float32x4_t a0 = vdupq_n_f32(0.0f);
                            for (int i = 0; i < HIDDEN; i += 4) a0 = vfmaq_f32(a0, vld1q_f32(xm + i), vld1q_f32(rw + i));
                            c->out[(size_t)m * N_EXPERTS + e] = vaddvq_f32(a0);
                        }
                    }
                }, &rctx);

                // Expert-Grouped Batching for M > 1 (Prefill & Verify): read each active expert ONCE!
                static const int dec_top_k_m = []() {
                    const char* e = std::getenv("MOE_TOP_K");
                    int v = e ? std::atoi(e) : TOP_K;
                    return std::max(1, std::min((int)TOP_K, v));
                }();
                static const float prune_thresh_m = []() {
                    const char* e = std::getenv("MOE_PRUNE_THRESH");
                    return e ? (float)std::atof(e) : 0.0f;
                }();
                std::vector<std::vector<std::pair<int32_t, float>>> exp_toks(N_EXPERTS);
                for (int m = 0; m < M; ++m) {
                    const float* rl = st.router_logits.data() + (size_t)m * N_EXPERTS;
                    float probs[N_EXPERTS], scores[N_EXPERTS];
                    for (int e = 0; e < N_EXPERTS; ++e) {
                        float pr = 1.0f / (1.0f + std::exp(-rl[e]));
                        probs[e] = pr; scores[e] = pr + ly.router_b[e];
                    }
                    int idx[N_EXPERTS];
                    for (int e = 0; e < N_EXPERTS; ++e) idx[e] = e;
                    std::partial_sort(idx, idx + TOP_K, idx + N_EXPERTS, [&](int a, int b) { return scores[a] > scores[b]; });
                    int ak = (M <= 4) ? dec_top_k_m : TOP_K;
                    if (M <= 4 && prune_thresh_m > 0.0f) {
                        float tot16 = 0.0f;
                        for (int k = 0; k < TOP_K; ++k) tot16 += probs[idx[k]];
                        float cum = 0.0f; ak = 0;
                        for (int k = 0; k < dec_top_k_m; ++k) {
                            cum += probs[idx[k]]; ak = k + 1;
                            if (ak >= 6 && cum >= tot16 * prune_thresh_m) break;
                        }
                    }
                    float wsum = 0.0f;
                    for (int k = 0; k < ak; ++k) wsum += probs[idx[k]];
                    float inv_w = ROUTED_SCALE / (wsum + 1e-20f);
                    for (int k = 0; k < ak; ++k) exp_toks[idx[k]].push_back({m, probs[idx[k]] * inv_w});
                }
                if (do_prof) { t_router += ms_since(tp); tp = Clock::now(); }

                // Add shared expert output to hidden first
                for (size_t i = 0; i < (size_t)M * HIDDEN; i += 4) {
                    vst1q_f32(st.hidden.data() + i, vaddq_f32(vld1q_f32(st.hidden.data() + i), vld1q_f32(st.sh_out.data() + i)));
                }

                // Split active experts into 3-Core RKNPU tasks (cnt >= npu_min) and A76 SDOT small tasks
                static const int moe_npu_min = []() {
                    const char* e = std::getenv("MOE_NPU_MIN");
                    return e ? std::atoi(e) : 3;
                }();
                struct MoeTask { int e, t0, M_blk, M_npu, shape_idx; };
                std::vector<MoeTask> npu_tasks;
                std::vector<int> cpu_exps;
                npu_tasks.reserve(N_EXPERTS + 32);
                // Keep all tiles of the SAME expert adjacent so B weights are copied & synced ONCE per expert!
                // Sort experts by token count descending to minimize dynamic shape switches.
                std::vector<int> exp_order;
                exp_order.reserve(N_EXPERTS);
                for (int e = 0; e < N_EXPERTS; ++e) {
                    int cnt = (int)exp_toks[e].size();
                    if (cnt == 0) continue;
                    if (M < 16 || cnt < moe_npu_min) cpu_exps.push_back(e);
                    else exp_order.push_back(e);
                }
                std::sort(exp_order.begin(), exp_order.end(), [&](int a, int b) {
                    return exp_toks[a].size() > exp_toks[b].size();
                });
                for (int e : exp_order) {
                    int cnt = (int)exp_toks[e].size();
                    for (int t0 = 0; t0 < cnt; t0 += 32) {
                        int mb = std::min(32, cnt - t0);
                        int m_npu = (mb <= 4) ? 4 : ((mb <= 8) ? 8 : ((mb <= 16) ? 16 : 32));
                        int sidx = (m_npu == 4) ? 0 : ((m_npu == 8) ? 1 : ((m_npu == 16) ? 2 : 3));
                        npu_tasks.push_back({e, t0, mb, m_npu, sidx});
                    }
                }

                // 2a. Double-buffered 3-Core RKNPU Pipeline with Zero-Copy Multi-Tile Expert B-Reuse!
                tm_ntasks += (int)npu_tasks.size();
                tm_ncpu += (int)cpu_exps.size();
                if (!npu_tasks.empty()) {
                    // Pre-split X_q into X_hi / X_lo ONCE per layer (saves 16x redundant split_i8_to_i4!)
                    auto ts = Clock::now();
                    moe_presplit_x_parallel(st.q_in.data(), st.x_hi.data(), st.x_lo.data(), M);
                    if (do_prof) tm_pack += ms_since(ts);

                    const int T = (int)npu_tasks.size();
                    // Assign buffer IDs: flip buf ONLY when switching to a NEW expert!
                    std::vector<int> task_buf(T, 0);
                    for (int i = 1; i < T; ++i) {
                        task_buf[i] = (npu_tasks[i].e == npu_tasks[i - 1].e) ? task_buf[i - 1] : (task_buf[i - 1] ^ 1);
                    }
                    int last_gu_e[2] = {-1, -1}, last_dn_e[2] = {-1, -1};
                    float act_sc[2][32];
                    MoeNpuMatmul::SubCtx sctx_gu[2], sctx_dn[2];

                    auto exp_ptrs = [&](int e, const float*& gu_sc, const uint8_t*& gu_pk,
                                        const float*& dn_sc, const uint8_t*& dn_pk) {
                        const uint8_t* ep = layer_exp + (size_t)e * MiniCPM5Model::EXP_STRIDE;
                        gu_sc = reinterpret_cast<const float*>(ep);
                        gu_pk = ep + MiniCPM5Model::GU_SC_B;
                        dn_sc = reinterpret_cast<const float*>(gu_pk + MiniCPM5Model::GU_PK_B);
                        dn_pk = reinterpret_cast<const uint8_t*>(dn_sc) + MiniCPM5Model::DN_SC_B;
                    };

                    // Prime task 0 on buf 0
                    const float *gu_sc0, *dn_sc0; const uint8_t *gu_pk0, *dn_pk0;
                    exp_ptrs(npu_tasks[0].e, gu_sc0, gu_pk0, dn_sc0, dn_pk0);
                    ts = Clock::now();
                    moe_copy_b_parallel(g_moe_gu, 0, gu_pk0);
                    if (do_prof) { tm_cpb += ms_since(ts); ts = Clock::now(); }
                    last_gu_e[0] = npu_tasks[0].e;
                    moe_pack_a_gu_parallel(0, st.x_hi.data(), st.x_lo.data(), exp_toks[npu_tasks[0].e].data(),
                                           npu_tasks[0].t0, npu_tasks[0].M_blk, npu_tasks[0].M_npu);
                    if (do_prof) { tm_pack += ms_since(ts); }
                    sctx_gu[0] = {&g_moe_gu, npu_tasks[0].shape_idx, 2 * npu_tasks[0].M_npu, 0, true};
                    uint64_t g = g_a55.launch(MoeNpuMatmul::npu_submit_fn, &sctx_gu[0]);
                    bool pending_deq = false;

                    for (int i = 0; i < T; ++i) {
                        int buf = task_buf[i];
                        const auto& tk = npu_tasks[i];
                        const float *gu_sc, *dn_sc; const uint8_t *gu_pk, *dn_pk;
                        exp_ptrs(tk.e, gu_sc, gu_pk, dn_sc, dn_pk);

                        // Overlapped with gu(i, buf): dequant previous dn (if on other buf) + copy dn B(i, buf) if new expert
                        if (pending_deq) {
                            ts = Clock::now();
                            const auto& ptk = npu_tasks[i - 1];
                            int pbuf = task_buf[i - 1];
                            const float *p_gu_sc, *p_dn_sc; const uint8_t *p_gu_pk, *p_dn_pk;
                            exp_ptrs(ptk.e, p_gu_sc, p_gu_pk, p_dn_sc, p_dn_pk);
                            moe_dequant_dn_scatter_add(pbuf, p_dn_sc, act_sc[pbuf], exp_toks[ptk.e].data(),
                                                       ptk.t0, ptk.M_blk, ptk.M_npu, st.hidden.data());
                            pending_deq = false;
                            if (do_prof) tm_deq += ms_since(ts);
                        }
                        bool sync_dn_b = false;
                        if (last_dn_e[buf] != tk.e) {
                            ts = Clock::now();
                            moe_copy_b_parallel(g_moe_dn, buf, dn_pk);
                            if (do_prof) tm_cpb += ms_since(ts);
                            last_dn_e[buf] = tk.e;
                            sync_dn_b = true;
                        }

                        ts = Clock::now();
                        g_a55.wait(g); // gu(i, buf) done
                        if (do_prof) { tm_wait += ms_since(ts); ts = Clock::now(); }

                        // Fused dequant(gu) + SwiGLU + quant + pack_a(dn) on 4x A76
                        moe_swiglu_pack_dn_parallel(buf, gu_sc, st.q_sc.data(), exp_toks[tk.e].data(),
                                                    tk.t0, tk.M_blk, tk.M_npu, act_sc[buf]);
                        if (do_prof) tm_swi += ms_since(ts);

                        // Launch dn(i, buf) on 3-Core NPU
                        sctx_dn[buf] = {&g_moe_dn, tk.shape_idx, 2 * tk.M_npu, buf, sync_dn_b};
                        g = g_a55.launch(MoeNpuMatmul::npu_submit_fn, &sctx_dn[buf]);

                        // If next task is on a DIFFERENT buffer (new expert), overlap copy gu B + pack_a(gu)!
                        bool next_same_buf = (i + 1 < T && task_buf[i + 1] == buf);
                        bool sync_next_gu_b = false;
                        if (i + 1 < T && !next_same_buf) {
                            int nbuf = task_buf[i + 1];
                            const auto& ntk = npu_tasks[i + 1];
                            const float *n_gu_sc, *n_dn_sc; const uint8_t *n_gu_pk, *n_dn_pk;
                            exp_ptrs(ntk.e, n_gu_sc, n_gu_pk, n_dn_sc, n_dn_pk);
                            if (last_gu_e[nbuf] != ntk.e) {
                                ts = Clock::now();
                                moe_copy_b_parallel(g_moe_gu, nbuf, n_gu_pk);
                                if (do_prof) tm_cpb += ms_since(ts);
                                last_gu_e[nbuf] = ntk.e;
                                sync_next_gu_b = true;
                            }
                            ts = Clock::now();
                            moe_pack_a_gu_parallel(nbuf, st.x_hi.data(), st.x_lo.data(), exp_toks[ntk.e].data(),
                                                   ntk.t0, ntk.M_blk, ntk.M_npu);
                            if (do_prof) tm_pack += ms_since(ts);
                        }

                        ts = Clock::now();
                        g_a55.wait(g); // dn(i, buf) done
                        if (do_prof) tm_wait += ms_since(ts);

                        if (i + 1 < T) {
                            const auto& ntk = npu_tasks[i + 1];
                            int nbuf = task_buf[i + 1];
                            if (next_same_buf) {
                                // Same expert! Drain dn(i, buf) now and pack next tile's A into buf — ZERO copy_B!
                                ts = Clock::now();
                                moe_dequant_dn_scatter_add(buf, dn_sc, act_sc[buf], exp_toks[tk.e].data(),
                                                           tk.t0, tk.M_blk, tk.M_npu, st.hidden.data());
                                if (do_prof) { tm_deq += ms_since(ts); ts = Clock::now(); }
                                moe_pack_a_gu_parallel(buf, st.x_hi.data(), st.x_lo.data(), exp_toks[ntk.e].data(),
                                                       ntk.t0, ntk.M_blk, ntk.M_npu);
                                if (do_prof) tm_pack += ms_since(ts);
                                pending_deq = false;
                            } else {
                                pending_deq = true;
                            }
                            sctx_gu[nbuf] = {&g_moe_gu, ntk.shape_idx, 2 * ntk.M_npu, nbuf, sync_next_gu_b};
                            g = g_a55.launch(MoeNpuMatmul::npu_submit_fn, &sctx_gu[nbuf]);
                        } else {
                            pending_deq = true;
                        }
                    }

                    // Drain final dn(T-1)
                    if (pending_deq) {
                        ts = Clock::now();
                        const auto& ltk = npu_tasks[T - 1];
                        int lbuf = task_buf[T - 1];
                        const float *l_gu_sc, *l_dn_sc; const uint8_t *l_gu_pk, *l_dn_pk;
                        exp_ptrs(ltk.e, l_gu_sc, l_gu_pk, l_dn_sc, l_dn_pk);
                        moe_dequant_dn_scatter_add(lbuf, l_dn_sc, act_sc[lbuf], exp_toks[ltk.e].data(),
                                                   ltk.t0, ltk.M_blk, ltk.M_npu, st.hidden.data());
                        if (do_prof) tm_deq += ms_since(ts);
                    }
                }

                // 2b. Small experts (or M <= 4 Draft Verify): Pure 4x A76 multi-token streaming SDOT (zero A55 stragglers!)
                auto tcpu0 = Clock::now();
                if (!cpu_exps.empty()) {
                    const int n_slots = 4;
                    std::vector<float> extra_buf[3];
                    float* slot_ptrs[7];
                    for (int t = 0; t < 4; ++t) {
                        std::memset(st.thr_buf[t].data(), 0, (size_t)M * HIDDEN * sizeof(float));
                        slot_ptrs[t] = st.thr_buf[t].data();
                    }
                    if (n_slots == 7) {
                        for (int t = 0; t < 3; ++t) {
                            extra_buf[t].assign((size_t)M * HIDDEN, 0.0f);
                            slot_ptrs[4 + t] = extra_buf[t].data();
                        }
                    }
                    std::atomic<size_t> next_idx{0};
                    struct SmallMoeCtx {
                        const uint8_t* layer_exp; const int8_t* X_q; const float* X_sc;
                        const std::vector<int>* cpu_exps;
                        const std::vector<std::vector<std::pair<int32_t, float>>>* exp_toks;
                        float** slot_ptrs; std::atomic<size_t>* next_idx;
                    } sctx{layer_exp, st.q_in.data(), st.q_sc.data(), &cpu_exps, &exp_toks, slot_ptrs, &next_idx};
                    auto small_worker = [](int slot, SmallMoeCtx* c) {
                        float* dst_all = c->slot_ptrs[slot];
                        alignas(16) float gu_out[4][2 * MOE_INTER];
                        alignas(16) int8_t act_q[4][MOE_INTER];
                        const float32x4_t v_one = vdupq_n_f32(1.0f);
                        while (true) {
                            size_t idx = c->next_idx->fetch_add(1, std::memory_order_relaxed);
                            if (idx >= c->cpu_exps->size()) break;
                            int e = (*c->cpu_exps)[idx];
                            const auto& lst = (*c->exp_toks)[e];
                            int cnt = (int)lst.size();
                            const uint8_t* ep = c->layer_exp + (size_t)e * MiniCPM5Model::EXP_STRIDE;
                            const float* gu_sc = reinterpret_cast<const float*>(ep);
                            const uint8_t* gu_pk = ep + MiniCPM5Model::GU_SC_B;
                            const float* dn_sc = reinterpret_cast<const float*>(gu_pk + MiniCPM5Model::GU_PK_B);
                            const uint8_t* dn_pk = reinterpret_cast<const uint8_t*>(dn_sc) + MiniCPM5Model::DN_SC_B;
                            for (int t0 = 0; t0 < cnt; t0 += 4) {
                                int nb = std::min(4, cnt - t0);
                                const int8_t* xqs[4]; float xscs[4]; float* gu_ps[4];
                                const int8_t* aqs[4]; float ascs[4]; float* dn_ps[4];
                                for (int q = 0; q < nb; ++q) {
                                    int m0 = lst[t0 + q].first;
                                    xqs[q] = c->X_q + (size_t)m0 * HIDDEN;
                                    xscs[q] = c->X_sc[m0];
                                    gu_ps[q] = gu_out[q];
                                }
                                gemm_rmp4_sdot_multi(gu_pk, gu_sc, xqs, xscs, nb, gu_ps, 2 * MOE_INTER, HIDDEN, MiniCPM5Model::GU_N_NPU, false);
                                for (int q = 0; q < nb; ++q) {
                                    for (int r = 0; r < MOE_INTER; r += 4) {
                                        float32x4_t gv = vld1q_f32(gu_out[q] + r);
                                        float32x4_t uv = vld1q_f32(gu_out[q] + MOE_INTER + r);
                                        float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(gv))));
                                        vst1q_f32(gu_out[q] + r, vmulq_f32(vmulq_f32(gv, sig), uv));
                                    }
                                    ascs[q] = quantize_f32_to_i8_119(gu_out[q], act_q[q], MOE_INTER) * lst[t0 + q].second;
                                    aqs[q] = act_q[q];
                                    dn_ps[q] = dst_all + (size_t)lst[t0 + q].first * HIDDEN;
                                }
                                gemm_rmp4_sdot_multi(dn_pk, dn_sc, aqs, ascs, nb, dn_ps, HIDDEN, MOE_INTER, MiniCPM5Model::DN_N_NPU, true);
                            }
                        }
                    };
                    struct SWrap { SmallMoeCtx* s; void (*fn)(int, SmallMoeCtx*); } sw{&sctx, small_worker};
                    if (n_slots == 7) {
                        uint64_t g55 = g_a55.launch([](int tid, int, void* p) {
                            auto* w = static_cast<SWrap*>(p);
                            w->fn(4 + tid, w->s);
                        }, &sw);
                        g_a76.dispatch([](int tid, int, void* p) {
                            auto* w = static_cast<SWrap*>(p);
                            w->fn(tid, w->s);
                        }, &sw);
                        g_a55.wait(g55);
                        for (size_t i = 0; i < (size_t)M * HIDDEN; i += 4) {
                            float32x4_t v = vld1q_f32(st.hidden.data() + i);
                            v = vaddq_f32(v, vaddq_f32(vld1q_f32(slot_ptrs[0] + i), vld1q_f32(slot_ptrs[1] + i)));
                            v = vaddq_f32(v, vaddq_f32(vld1q_f32(slot_ptrs[2] + i), vld1q_f32(slot_ptrs[3] + i)));
                            v = vaddq_f32(v, vaddq_f32(vld1q_f32(slot_ptrs[4] + i), vld1q_f32(slot_ptrs[5] + i)));
                            v = vaddq_f32(v, vld1q_f32(slot_ptrs[6] + i));
                            vst1q_f32(st.hidden.data() + i, v);
                        }
                    } else {
                        g_a76.dispatch([](int tid, int, void* p) {
                            auto* w = static_cast<SWrap*>(p);
                            w->fn(tid, w->s);
                        }, &sw);
                        for (size_t i = 0; i < (size_t)M * HIDDEN; i += 4) {
                            float32x4_t v = vld1q_f32(st.hidden.data() + i);
                            v = vaddq_f32(v, vaddq_f32(vld1q_f32(slot_ptrs[0] + i), vld1q_f32(slot_ptrs[1] + i)));
                            v = vaddq_f32(v, vaddq_f32(vld1q_f32(slot_ptrs[2] + i), vld1q_f32(slot_ptrs[3] + i)));
                            vst1q_f32(st.hidden.data() + i, v);
                        }
                    }
                }
                if (do_prof) { tm_cpu += ms_since(tcpu0); t_moe += ms_since(tp); }
            }
        }
        // Capture hidden states at DSpark target_layer_ids = {1, 7, 13, 19, 25}
        if (st.capture_dspark) {
            int dslot = -1;
            if (l == 1) dslot = 0;
            else if (l == 7) dslot = 1;
            else if (l == 13) dslot = 2;
            else if (l == 19) dslot = 3;
            else if (l == 25) dslot = 4;
            if (dslot >= 0) {
                std::memcpy(st.dspark_feat[dslot].data(), st.hidden.data(), (size_t)M * HIDDEN * sizeof(float));
            }
        }
    }

    st.seq_len += M;
    if (logits_out && n_logits_tail > 0) {
        auto tp = Clock::now();
        int m0 = M - n_logits_tail;
        std::vector<int8_t> x_lm((size_t)n_logits_tail * HIDDEN);
        std::vector<float> sc_lm(n_logits_tail), tmp((size_t)n_logits_tail * LM_CHUNK);
        for (int b = 0; b < n_logits_tail; ++b) {
            rmsnorm_unit_quant(st.hidden.data() + (size_t)(m0 + b) * HIDDEN, x_lm.data() + (size_t)b * HIDDEN, sc_lm[b], HIDDEN);
        }
        for (int c = 0; c < LM_CHUNKS; ++c) {
            mdl.lm_head[c].run(x_lm.data(), sc_lm.data(), tmp.data(), n_logits_tail, LM_CHUNK);
            for (int b = 0; b < n_logits_tail; ++b) {
                std::memcpy(logits_out + (size_t)b * VOCAB + (size_t)c * LM_CHUNK, tmp.data() + (size_t)b * LM_CHUNK, LM_CHUNK * sizeof(float));
            }
        }
        if (do_prof) { t_lm += ms_since(tp); }
    }
    if (do_prof && (M >= 32 || prof_lvl >= 2)) {
        std::fprintf(stderr, "[PROF M=%d] norm=%.1f qkvg=%.1f att=%.1f oproj=%.1f l0=%.1f shexp=%.1f router=%.1f moe=%.1f lm=%.1f TOTAL=%.1f ms\n",
                     M, t_norm, t_qkvg, t_att, t_oproj, t_l0, t_shexp, t_router, t_moe, t_lm,
                     t_norm + t_qkvg + t_att + t_oproj + t_l0 + t_shexp + t_router + t_moe + t_lm);
        if (M > 1) {
            std::fprintf(stderr, "  [MOE_SUB] tasks=%d cpu_exps=%d cpb=%.1f pack=%.1f wait=%.1f swi=%.1f deq=%.1f cpu=%.1f ms\n",
                         tm_ntasks, tm_ncpu, tm_cpb, tm_pack, tm_wait, tm_swi, tm_deq, tm_cpu);
        }
    }
}

// ---------------- MiniCPM5-15B-A2.5B-DSpark (5-Layer Block-Parallel Draft + Markov + Tree) ----------------
struct DSparkLayer {
    float q_norm[HEAD_DIM];
    float k_norm[HEAD_DIM];
    Rkp4Op qkv_noise; // [4608, 2048]
    Rkp4Op kv_ctx;    // [512, 2048]
    Rkp4Op o_proj;    // [2048, 4096]
    Rkp4Op gate, up, down0, down1;
};

struct DSparkModel {
    static constexpr int N_DLAYERS = 5;
    static constexpr int BLOCK_SZ = 7;
    static constexpr int MARKOV_R = 256;
    static constexpr int MASK_TOK = 5;
    static constexpr int QKV_N_DIM = Q_DIM + 2 * KV_DIM; // 4608

    Rkp4Op fc[5];
    float hidden_norm[HIDDEN];
    float norm_ratio[HIDDEN];
    float dspark_norm[HIDDEN];
    float conf_w[HIDDEN + MARKOV_R];
    float conf_b = 0.0f;
    DSparkLayer layers[N_DLAYERS];
    std::vector<uint16_t> markov_w1;    // [VOCAB * 256] FP16
    std::vector<float> markov_w2_sc;    // [VOCAB] FP32
    std::vector<int8_t> markov_w2_q8;   // [VOCAB * 256] INT8
    bool loaded = false;

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char mag[4]; uint32_t hdr[4];
        if (std::fread(mag, 1, 4, f) != 4 || std::memcmp(mag, "RKD5", 4) != 0) { std::fclose(f); return false; }
        if (std::fread(hdr, 4, 4, f) != 4) { std::fclose(f); return false; }
        for (int i = 0; i < 5; ++i) if (!fc[i].load(f)) { std::fclose(f); return false; }
        if (std::fread(hidden_norm, 4, HIDDEN, f) != HIDDEN) { std::fclose(f); return false; }
        if (std::fread(norm_ratio, 4, HIDDEN, f) != HIDDEN) { std::fclose(f); return false; }
        if (std::fread(dspark_norm, 4, HIDDEN, f) != HIDDEN) { std::fclose(f); return false; }
        if (std::fread(conf_w, 4, HIDDEN + MARKOV_R, f) != (size_t)(HIDDEN + MARKOV_R)) { std::fclose(f); return false; }
        if (std::fread(&conf_b, 4, 1, f) != 1) { std::fclose(f); return false; }
        for (int l = 0; l < N_DLAYERS; ++l) {
            auto& ly = layers[l];
            if (std::fread(ly.q_norm, 4, HEAD_DIM, f) != HEAD_DIM) { std::fclose(f); return false; }
            if (std::fread(ly.k_norm, 4, HEAD_DIM, f) != HEAD_DIM) { std::fclose(f); return false; }
            if (!ly.qkv_noise.load(f) || !ly.kv_ctx.load(f) || !ly.o_proj.load(f)) { std::fclose(f); return false; }
            if (!ly.gate.load(f) || !ly.up.load(f) || !ly.down0.load(f) || !ly.down1.load(f)) { std::fclose(f); return false; }
        }
        markov_w1.resize((size_t)VOCAB * MARKOV_R);
        markov_w2_sc.resize(VOCAB);
        markov_w2_q8.resize((size_t)VOCAB * MARKOV_R);
        if (std::fread(markov_w1.data(), 2, markov_w1.size(), f) != markov_w1.size()) { std::fclose(f); return false; }
        if (std::fread(markov_w2_sc.data(), 4, VOCAB, f) != (size_t)VOCAB) { std::fclose(f); return false; }
        if (std::fread(markov_w2_q8.data(), 1, markov_w2_q8.size(), f) != markov_w2_q8.size()) { std::fclose(f); return false; }
        std::fclose(f);
        loaded = true;
        return true;
    }

    void lookup_markov_w1(int32_t tok, float* out256) const {
        const uint16_t* src = markov_w1.data() + (size_t)tok * MARKOV_R;
        for (int i = 0; i < MARKOV_R; ++i) { __fp16 h; std::memcpy(&h, &src[i], 2); out256[i] = (float)h; }
    }
};

struct DSparkState {
    int32_t max_seq = 4096, ctx_len = 0;
    std::vector<float> k_cache[DSparkModel::N_DLAYERS];
    std::vector<float> v_cache[DSparkModel::N_DLAYERS];
    std::vector<float> h, qkv_buf, attn_out, proj_out, gate_buf, up_buf, ctx_fc, ctx_rot, kv_buf, base_logits;
    std::vector<int8_t> q_in, d0_in, d1_in;
    std::vector<float> q_sc, d0_sc, d1_sc;

    void init(int32_t ms = 4096) {
        max_seq = ms; ctx_len = 0;
        for (int l = 0; l < DSparkModel::N_DLAYERS; ++l) {
            k_cache[l].assign((size_t)max_seq * KV_DIM, 0.0f);
            v_cache[l].assign((size_t)max_seq * KV_DIM, 0.0f);
        }
        constexpr int MAX_B = 512;
        h.resize((size_t)DSparkModel::BLOCK_SZ * HIDDEN);
        qkv_buf.resize((size_t)DSparkModel::BLOCK_SZ * DSparkModel::QKV_N_DIM);
        attn_out.resize((size_t)DSparkModel::BLOCK_SZ * Q_DIM);
        proj_out.resize((size_t)DSparkModel::BLOCK_SZ * HIDDEN);
        gate_buf.resize((size_t)DSparkModel::BLOCK_SZ * DENSE_INTER);
        up_buf.resize((size_t)DSparkModel::BLOCK_SZ * DENSE_INTER);
        ctx_fc.resize((size_t)MAX_B * HIDDEN);
        ctx_rot.resize((size_t)MAX_B * HIDDEN);
        kv_buf.resize((size_t)MAX_B * 2 * KV_DIM);
        q_in.resize((size_t)MAX_B * DENSE_INTER);
        d0_in.resize((size_t)DSparkModel::BLOCK_SZ * 4096);
        d1_in.resize((size_t)DSparkModel::BLOCK_SZ * 4096);
        q_sc.resize(MAX_B); d0_sc.resize(DSparkModel::BLOCK_SZ); d1_sc.resize(DSparkModel::BLOCK_SZ);
        base_logits.resize((size_t)DSparkModel::BLOCK_SZ * VOCAB);
    }
};

static void dspark_append_context(MiniCPM5Model& mdl, DSparkModel& ds, DSparkState& dst,
                                  const std::vector<float> feat[5], int32_t n_new, int32_t pos_start) {
    if (n_new <= 0) return;
    // 1. Project 5 target hidden states -> fc_out (unrotated)
    for (int i = 0; i < 5; ++i) {
        for (int m = 0; m < n_new; ++m) {
            dst.q_sc[m] = quantize_f32_to_i8_119(feat[i].data() + (size_t)m * HIDDEN,
                                                 dst.q_in.data() + (size_t)m * HIDDEN, HIDDEN);
        }
        ds.fc[i].run(dst.q_in.data(), dst.q_sc.data(), dst.ctx_fc.data(), n_new, HIDDEN, (i > 0));
    }
    // 2. hidden_norm -> rotate by Q -> quantize once for all 5 DSpark layers' kv_ctx
    for (int m = 0; m < n_new; ++m) {
        float tmp[HIDDEN];
        rmsnorm_weighted_f32(dst.ctx_fc.data() + (size_t)m * HIDDEN, ds.hidden_norm, tmp, HIDDEN);
        g_quarot.apply_Q(tmp, dst.ctx_rot.data() + (size_t)m * HIDDEN);
        dst.q_sc[m] = quantize_f32_to_i8_119(dst.ctx_rot.data() + (size_t)m * HIDDEN,
                                             dst.q_in.data() + (size_t)m * HIDDEN, HIDDEN);
    }
    // 3. For each DSpark layer 0..4, compute k_ctx (with k_norm + RoPE) and v_ctx and cache!
    for (int l = 0; l < DSparkModel::N_DLAYERS; ++l) {
        auto& ly = ds.layers[l];
        ly.kv_ctx.run(dst.q_in.data(), dst.q_sc.data(), dst.kv_buf.data(), n_new, 2 * KV_DIM);
        for (int m = 0; m < n_new; ++m) {
            int32_t pos = pos_start + m;
            float* km = dst.kv_buf.data() + (size_t)m * (2 * KV_DIM);
            float* vm = km + KV_DIM;
            float cs[HEAD_DIM / 2], sn[HEAD_DIM / 2];
            for (int i = 0; i < HEAD_DIM / 2; ++i) {
                float ang = (float)pos * mdl.rope_inv_freq[i];
                cs[i] = std::cos(ang); sn[i] = std::sin(ang);
            }
            for (int h = 0; h < KV_HEADS; ++h) {
                float* kh = km + h * HEAD_DIM;
                rmsnorm_weighted_f32(kh, ly.k_norm, kh, HEAD_DIM);
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float k0 = kh[i], k1 = kh[i + HEAD_DIM / 2];
                    kh[i] = k0 * cs[i] - k1 * sn[i];
                    kh[i + HEAD_DIM / 2] = k1 * cs[i] + k0 * sn[i];
                }
            }
            std::memcpy(dst.k_cache[l].data() + (size_t)pos * KV_DIM, km, KV_DIM * sizeof(float));
            std::memcpy(dst.v_cache[l].data() + (size_t)pos * KV_DIM, vm, KV_DIM * sizeof(float));
        }
    }
    dst.ctx_len = pos_start + n_new;
}

struct DSparkProposal {
    int32_t top1[DSparkModel::BLOCK_SZ];
    int32_t top2[DSparkModel::BLOCK_SZ];
    int32_t top2_child0; // best Markov continuation after top2[0] at step 1
    float conf[DSparkModel::BLOCK_SZ];
    int32_t k_prop = 0; // 0 => bypassed lm_head due to low root confidence
};

static void dspark_propose(MiniCPM5Model& mdl, DSparkModel& ds, DSparkState& dst,
                           int32_t anchor_tok, int32_t anchor_pos, DSparkProposal& out, float bypass_th = 0.50f) {
    constexpr int B = DSparkModel::BLOCK_SZ; // 7
    // 1. Build 7 noise embeddings [anchor_tok, 5, 5, 5, 5, 5, 5] (already QuaRot-rotated!)
    mdl.lookup_embed(anchor_tok, dst.h.data());
    for (int m = 1; m < B; ++m) mdl.lookup_embed(DSparkModel::MASK_TOK, dst.h.data() + (size_t)m * HIDDEN);

    float rcos[B][HEAD_DIM / 2], rsin[B][HEAD_DIM / 2];
    for (int m = 0; m < B; ++m) {
        int32_t pos = anchor_pos + m;
        for (int i = 0; i < HEAD_DIM / 2; ++i) {
            float ang = (float)pos * mdl.rope_inv_freq[i];
            rcos[m][i] = std::cos(ang); rsin[m][i] = std::sin(ang);
        }
    }

    // 2. Run 5 DSpark Dense Layers (M = 7 -> M_npu = 8 on 3-Core RKNPU!)
    for (int l = 0; l < DSparkModel::N_DLAYERS; ++l) {
        auto& ly = ds.layers[l];
        for (int m = 0; m < B; ++m) {
            rmsnorm_unit_quant(dst.h.data() + (size_t)m * HIDDEN, dst.q_in.data() + (size_t)m * HIDDEN, dst.q_sc[m], HIDDEN);
        }
        ly.qkv_noise.run(dst.q_in.data(), dst.q_sc.data(), dst.qkv_buf.data(), B, DSparkModel::QKV_N_DIM);

        // Apply q_norm + RoPE to Q, k_norm + RoPE to K_noise; place K_noise/V_noise temporarily at k_cache[anchor_pos .. +6]
        for (int m = 0; m < B; ++m) {
            float* qm = dst.qkv_buf.data() + (size_t)m * DSparkModel::QKV_N_DIM;
            float* km = qm + Q_DIM;
            float* vm = km + KV_DIM;
            for (int h = 0; h < Q_HEADS; ++h) {
                float* qh = qm + h * HEAD_DIM;
                rmsnorm_weighted_f32(qh, ly.q_norm, qh, HEAD_DIM);
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float q0 = qh[i], q1 = qh[i + HEAD_DIM / 2];
                    qh[i] = q0 * rcos[m][i] - q1 * rsin[m][i];
                    qh[i + HEAD_DIM / 2] = q1 * rcos[m][i] + q0 * rsin[m][i];
                }
            }
            for (int h = 0; h < KV_HEADS; ++h) {
                float* kh = km + h * HEAD_DIM;
                rmsnorm_weighted_f32(kh, ly.k_norm, kh, HEAD_DIM);
                for (int i = 0; i < HEAD_DIM / 2; ++i) {
                    float k0 = kh[i], k1 = kh[i + HEAD_DIM / 2];
                    kh[i] = k0 * rcos[m][i] - k1 * rsin[m][i];
                    kh[i + HEAD_DIM / 2] = k1 * rcos[m][i] + k0 * rsin[m][i];
                }
            }
            std::memcpy(dst.k_cache[l].data() + (size_t)(anchor_pos + m) * KV_DIM, km, KV_DIM * sizeof(float));
            std::memcpy(dst.v_cache[l].data() + (size_t)(anchor_pos + m) * KV_DIM, vm, KV_DIM * sizeof(float));
        }

        // Full bidirectional attention over [0 .. anchor_pos + B - 1] (context + 7-token draft block!)
        struct DAttnCtx { const float* qkv; const float* kc; const float* vc; float* out; int32_t total_kv; }
        dactx{dst.qkv_buf.data(), dst.k_cache[l].data(), dst.v_cache[l].data(), dst.attn_out.data(), anchor_pos + B};
        g_a76.dispatch([](int tid, int nt, void* p) {
            auto* c = static_cast<DAttnCtx*>(p);
            int ch = Q_HEADS / nt, hs = tid * ch, he = hs + ch;
            const float scale = 1.0f / std::sqrt((float)HEAD_DIM);
            alignas(16) float sc[4608];
            for (int h = hs; h < he; ++h) {
                int kvh = h / (Q_HEADS / KV_HEADS);
                const float* kc_h = c->kc + kvh * HEAD_DIM;
                const float* vc_h = c->vc + kvh * HEAD_DIM;
                for (int m = 0; m < B; ++m) {
                    const float* qh = c->qkv + (size_t)m * DSparkModel::QKV_N_DIM + h * HEAD_DIM;
                    float mx = -1e30f;
                    for (int s = 0; s < c->total_kv; ++s) {
                        const float* kh = kc_h + (size_t)s * KV_DIM;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int d = 0; d < HEAD_DIM; d += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(qh + d), vld1q_f32(kh + d));
                            a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vld1q_f32(kh + d + 4));
                        }
                        float v = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
                        sc[s] = v; if (v > mx) mx = v;
                    }
                    float sum = 0.0f;
                    for (int s = 0; s < c->total_kv; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                    float inv = 1.0f / sum;
                    float* d_out = c->out + (size_t)m * Q_DIM + h * HEAD_DIM;
                    std::memset(d_out, 0, HEAD_DIM * sizeof(float));
                    for (int s = 0; s < c->total_kv; ++s) {
                        float32x4_t vw = vdupq_n_f32(sc[s] * inv);
                        const float* vh = vc_h + (size_t)s * KV_DIM;
                        for (int d = 0; d < HEAD_DIM; d += 4)
                            vst1q_f32(d_out + d, vfmaq_f32(vld1q_f32(d_out + d), vw, vld1q_f32(vh + d)));
                    }
                }
            }
        }, &dactx);

        for (int m = 0; m < B; ++m)
            dst.q_sc[m] = quantize_f32_to_i8_119(dst.attn_out.data() + (size_t)m * Q_DIM, dst.q_in.data() + (size_t)m * Q_DIM, Q_DIM);
        ly.o_proj.run(dst.q_in.data(), dst.q_sc.data(), dst.proj_out.data(), B, HIDDEN);
        for (size_t i = 0; i < (size_t)B * HIDDEN; i += 4)
            vst1q_f32(dst.h.data() + i, vaddq_f32(vld1q_f32(dst.h.data() + i), vld1q_f32(dst.proj_out.data() + i)));

        for (int m = 0; m < B; ++m)
            rmsnorm_unit_quant(dst.h.data() + (size_t)m * HIDDEN, dst.q_in.data() + (size_t)m * HIDDEN, dst.q_sc[m], HIDDEN);
        ly.gate.run(dst.q_in.data(), dst.q_sc.data(), dst.gate_buf.data(), B, DENSE_INTER);
        ly.up.run(dst.q_in.data(), dst.q_sc.data(), dst.up_buf.data(), B, DENSE_INTER);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        for (int m = 0; m < B; ++m) {
            float* gm = dst.gate_buf.data() + (size_t)m * DENSE_INTER;
            const float* um = dst.up_buf.data() + (size_t)m * DENSE_INTER;
            for (int i = 0; i < DENSE_INTER; i += 4) {
                float32x4_t g = vld1q_f32(gm + i), u = vld1q_f32(um + i);
                float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, neon_exp_f32(vnegq_f32(g))));
                vst1q_f32(gm + i, vmulq_f32(vmulq_f32(g, sig), u));
            }
            dst.d0_sc[m] = quantize_f32_to_i8_119(gm, dst.d0_in.data() + (size_t)m * 4096, 4096);
            dst.d1_sc[m] = quantize_f32_to_i8_119(gm + 4096, dst.d1_in.data() + (size_t)m * 4096, 4096);
        }
        ly.down0.run(dst.d0_in.data(), dst.d0_sc.data(), dst.proj_out.data(), B, HIDDEN, false);
        ly.down1.run(dst.d1_in.data(), dst.d1_sc.data(), dst.proj_out.data(), B, HIDDEN, true);
        for (size_t i = 0; i < (size_t)B * HIDDEN; i += 4)
            vst1q_f32(dst.h.data() + i, vaddq_f32(vld1q_f32(dst.h.data() + i), vld1q_f32(dst.proj_out.data() + i)));
    }

    // 3. Final DSpark norm -> Pre-LM-Head Root Confidence Gate!
    float h_normed[B][HIDDEN];
    for (int m = 0; m < B; ++m) {
        float hu[HIDDEN], hu_unit[HIDDEN], hlm_u[HIDDEN], hlm_r[HIDDEN];
        g_quarot.apply_QT(dst.h.data() + (size_t)m * HIDDEN, hu);
        rmsnorm_unit_f32(hu, hu_unit, HIDDEN);
        for (int i = 0; i < HIDDEN; ++i) {
            h_normed[m][i] = hu_unit[i] * ds.dspark_norm[i];
            hlm_u[i] = hu_unit[i] * ds.norm_ratio[i];
        }
        g_quarot.apply_Q(hlm_u, hlm_r);
        dst.q_sc[m] = quantize_f32_to_i8_119(hlm_r, dst.q_in.data() + (size_t)m * HIDDEN, HIDDEN);
    }
    // Check root confidence BEFORE running 10-chunk lm_head!
    {
        float u0[DSparkModel::MARKOV_R];
        ds.lookup_markov_w1(anchor_tok, u0);
        float32x4_t ca = vdupq_n_f32(0.0f);
        for (int i = 0; i < HIDDEN; i += 4) ca = vfmaq_f32(ca, vld1q_f32(h_normed[0] + i), vld1q_f32(ds.conf_w + i));
        for (int i = 0; i < DSparkModel::MARKOV_R; i += 4) ca = vfmaq_f32(ca, vld1q_f32(u0 + i), vld1q_f32(ds.conf_w + HIDDEN + i));
        out.conf[0] = 1.0f / (1.0f + std::exp(-(vaddvq_f32(ca) + ds.conf_b)));
        if (out.conf[0] < bypass_th) {
            out.k_prop = 0;
            return;
        }
    }
    out.k_prop = B;
    std::vector<float> lm_tmp((size_t)B * LM_CHUNK);
    for (int c = 0; c < LM_CHUNKS; ++c) {
        mdl.lm_head[c].run(dst.q_in.data(), dst.q_sc.data(), lm_tmp.data(), B, LM_CHUNK);
        for (int m = 0; m < B; ++m) {
            std::memcpy(dst.base_logits.data() + (size_t)m * VOCAB + (size_t)c * LM_CHUNK,
                        lm_tmp.data() + (size_t)m * LM_CHUNK, LM_CHUNK * sizeof(float));
        }
    }

    // 4. Sequential VanillaMarkov Head + Confidence Head over Top-128 candidates of each position
    auto eval_markov_top2 = [&](int step, int32_t prev_tok, int32_t& t1, int32_t& t2, float& conf_out) {
        const float* lg = dst.base_logits.data() + (size_t)step * VOCAB;
        float u[DSparkModel::MARKOV_R];
        ds.lookup_markov_w1(prev_tok, u);
        // Confidence head: sigmoid(dot(conf_w, [h_normed[step], u]) + conf_b)
        float32x4_t ca = vdupq_n_f32(0.0f);
        for (int i = 0; i < HIDDEN; i += 4) ca = vfmaq_f32(ca, vld1q_f32(h_normed[step] + i), vld1q_f32(ds.conf_w + i));
        for (int i = 0; i < DSparkModel::MARKOV_R; i += 4) ca = vfmaq_f32(ca, vld1q_f32(u + i), vld1q_f32(ds.conf_w + HIDDEN + i));
        float clog = vaddvq_f32(ca) + ds.conf_b;
        conf_out = 1.0f / (1.0f + std::exp(-clog));

        // Fast 2-pass NEON Top-128 selection over 130,560 logits (<0.3 ms instead of 8 ms scalar!)
        constexpr int TOPC = 128;
        float32x4_t vmax_v = vdupq_n_f32(-1e30f);
        for (int32_t v = 0; v < VOCAB; v += 4) vmax_v = vmaxq_f32(vmax_v, vld1q_f32(lg + v));
        float max_lg = vmaxvq_f32(vmax_v);
        // Binary/histogram-free adaptive threshold: collect candidates above max_lg - margin
        std::pair<float, int32_t> cands[TOPC];
        int n_cands = 0;
        for (float margin : {4.5f, 8.0f, 14.0f, 1e9f}) {
            float th = max_lg - margin;
            n_cands = 0;
            for (int32_t v = 0; v < VOCAB; ++v) {
                if (lg[v] >= th) {
                    if (n_cands < TOPC) {
                        cands[n_cands++] = {lg[v], v};
                    } else {
                        // Replace smallest
                        int mi = 0; float mv = cands[0].first;
                        for (int j = 1; j < TOPC; ++j) if (cands[j].first < mv) { mv = cands[j].first; mi = j; }
                        if (lg[v] > mv) cands[mi] = {lg[v], v};
                    }
                }
            }
            if (n_cands >= 32) break;
        }
        // Quantize u to int8 for fast SDOT against markov_w2_q8
        alignas(16) int8_t u_q[DSparkModel::MARKOV_R];
        float u_sc = quantize_f32_to_i8_119(u, u_q, DSparkModel::MARKOV_R);
        float b1 = -1e30f, b2 = -1e30f;
        t1 = 0; t2 = 0;
        for (int j = 0; j < n_cands; ++j) {
            int32_t v = cands[j].second;
            const int8_t* w2 = ds.markov_w2_q8.data() + (size_t)v * DSparkModel::MARKOV_R;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            for (int k = 0; k < DSparkModel::MARKOV_R; k += 32) {
                a0 = vdotq_s32(a0, vld1q_s8(w2 + k), vld1q_s8(u_q + k));
                a1 = vdotq_s32(a1, vld1q_s8(w2 + k + 16), vld1q_s8(u_q + k + 16));
            }
            float score = cands[j].first + (float)vaddvq_s32(vaddq_s32(a0, a1)) * u_sc * ds.markov_w2_sc[v];
            if (score > b1) { b2 = b1; t2 = t1; b1 = score; t1 = v; }
            else if (score > b2) { b2 = score; t2 = v; }
        }
    };

    int32_t prev = anchor_tok;
    for (int s = 0; s < B; ++s) {
        eval_markov_top2(s, prev, out.top1[s], out.top2[s], out.conf[s]);
        prev = out.top1[s];
        // Early stop if confidence already collapsed (saves Markov scans!)
        if (s >= 1 && out.conf[s] < 0.35f) {
            for (int r = s + 1; r < B; ++r) { out.top1[r] = 0; out.top2[r] = 0; out.conf[r] = 0.0f; }
            break;
        }
    }
    if (out.conf[0] < 0.85f) {
        int32_t dummy_t2 = 0; float dummy_c = 0.0f;
        eval_markov_top2(1, out.top2[0], out.top2_child0, dummy_t2, dummy_c);
    } else {
        out.top2_child0 = 0;
    }
}

static inline int32_t argmax_vocab(const float* logits) {
    int32_t best = 0; float bv = logits[0];
    for (int32_t v = 1; v < VOCAB; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
    return best;
}

// Zero-cost N-gram / Prompt-Lookup Draft (adaptive K: ng>=3 -> K=3 high-conf, ng==2 -> K=1 low-overhead)
static int propose_ngram_draft(const std::vector<int32_t>& hist, int max_k, int32_t* out_draft) {
    int n = (int)hist.size();
    for (int ng = 5; ng >= 2; --ng) {
        if (n < ng + 2) continue;
        int cap = std::min(max_k, (ng >= 3) ? 3 : 1);
        for (int i = n - ng - 1; i >= 0; --i) {
            bool match = true;
            for (int j = 0; j < ng; ++j) if (hist[i + j] != hist[n - ng + j]) { match = false; break; }
            if (match) {
                int k = 0;
                while (k < cap && i + ng + k < n) {
                    out_draft[k] = hist[i + ng + k];
                    k++;
                }
                if (k > 0) return k;
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <packed_dir> [--draft | --dspark | --dspark-tree]\n", argv[0]);
        return 1;
    }
    bool use_draft = false, use_dspark = false, use_dspark_tree = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--draft") use_draft = true;
        else if (a == "--dspark") use_dspark = true;
        else if (a == "--dspark-tree") { use_dspark = true; use_dspark_tree = true; }
    }

    setpriority(PRIO_PROCESS, 0, -10);
    pin_to_cpu(3); // Pin main thread to 4th Cortex-A55 core (all 8 cores active!)
    g_quarot.init();
    g_a55.init({0, 1, 2});
    g_a76.init({4, 5, 6, 7});

    auto t0 = Clock::now();
    MiniCPM5Model mdl;
    if (!mdl.load(argv[1])) { std::fprintf(stderr, "[ERR] failed to load model from %s\n", argv[1]); return 2; }
    KVState state;
    state.init(4608, 512);
    DSparkModel dspark;
    DSparkState dstate;
    if (use_dspark) {
        if (!dspark.load(std::string(argv[1]) + "/minicpm5_dspark_rkp4.bin")) {
            std::fprintf(stderr, "[ERR] failed to load minicpm5_dspark_rkp4.bin\n");
            return 3;
        }
        dstate.init(4608);
        state.capture_dspark = true;
    }
    std::printf("[READY] load_ms=%.1f draft=%d dspark=%d tree=%d\n",
                ms_since(t0), use_draft ? 1 : 0, use_dspark ? 1 : 0, use_dspark_tree ? 1 : 0);
    std::fflush(stdout);

    std::vector<float> logits(16 * VOCAB);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd; iss >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "RESET") {
            state.seq_len = 0;
            dstate.ctx_len = 0;
            std::printf("[OK] RESET\n"); std::fflush(stdout);
        } else if (cmd == "RUN") {
            int n_tok = 0, max_gen = 64;
            iss >> n_tok >> max_gen;
            std::vector<int32_t> toks(n_tok);
            for (int i = 0; i < n_tok; ++i) iss >> toks[i];
            std::vector<float> X_in((size_t)n_tok * HIDDEN);
            for (int i = 0; i < n_tok; ++i) mdl.lookup_embed(toks[i], X_in.data() + (size_t)i * HIDDEN);

            auto tp0 = Clock::now();
            for (int32_t off = 0; off < n_tok; off += state.max_M) {
                int32_t chunk = std::min(state.max_M, n_tok - off);
                int32_t need = (off + chunk >= n_tok) ? 1 : 0;
                forward_batch(mdl, state, X_in.data() + (size_t)off * HIDDEN, chunk, need ? logits.data() : nullptr, need);
                if (use_dspark) dspark_append_context(mdl, dspark, dstate, state.dspark_feat, chunk, off);
            }
            double pf_ms = ms_since(tp0);

            auto td0 = Clock::now();
            std::vector<int32_t> hist = toks;
            int32_t cur_tok = argmax_vocab(logits.data());
            std::printf("[TOK] %d\n", cur_tok); std::fflush(stdout);
            hist.push_back(cur_tok);
            int gen_cnt = 1, dr_acc = 0, dr_tot = 0, n_steps = 0;
            int ds_cooldown = 0, ds_win_emit = 0, ds_win_steps = 0;

            while (gen_cnt < max_gen && cur_tok != TOK_EOS1 && cur_tok != TOK_EOS2) {
                if (use_dspark) {
                    if (ds_cooldown > 0) {
                        ds_cooldown--;
                        float x1[HIDDEN];
                        mdl.lookup_embed(cur_tok, x1);
                        int32_t saved_seq = state.seq_len;
                        forward_batch(mdl, state, x1, 1, logits.data(), 1);
                        dspark_append_context(mdl, dspark, dstate, state.dspark_feat, 1, saved_seq);
                        cur_tok = argmax_vocab(logits.data());
                        std::printf("[TOK] %d\n", cur_tok); std::fflush(stdout);
                        hist.push_back(cur_tok);
                        gen_cnt++;
                        n_steps++;
                        continue;
                    }
                    static const float conf_th = []() {
                        const char* e = std::getenv("DSPARK_CONF_TH");
                        return e ? (float)std::atof(e) : 0.62f;
                    }();
                    static const float bypass_th = []() {
                        const char* e = std::getenv("DSPARK_BYPASS_TH");
                        return e ? (float)std::atof(e) : 0.50f;
                    }();
                    static const int prof_ds = (std::getenv("PROF") != nullptr);
                    auto t_ds0 = Clock::now();
                    DSparkProposal prop{};
                    dspark_propose(mdl, dspark, dstate, cur_tok, state.seq_len, prop, bypass_th);
                    double ms_prop = ms_since(t_ds0);

                    if (prop.k_prop == 0) {
                        // Low root confidence: skip M>1 MoE verification completely and run fast M=1 target!
                        float x1[HIDDEN];
                        mdl.lookup_embed(cur_tok, x1);
                        int32_t saved_seq = state.seq_len;
                        forward_batch(mdl, state, x1, 1, logits.data(), 1);
                        dspark_append_context(mdl, dspark, dstate, state.dspark_feat, 1, saved_seq);
                        cur_tok = argmax_vocab(logits.data());
                        std::printf("[TOK] %d\n", cur_tok); std::fflush(stdout);
                        hist.push_back(cur_tok);
                        gen_cnt++;
                        n_steps++;
                        ds_win_emit += 1; ds_win_steps += 1;
                        if (ds_win_steps >= 10) {
                            if (ds_win_emit * 10 < ds_win_steps * 16) ds_cooldown = 16;
                            ds_win_emit = 0; ds_win_steps = 0;
                        }
                        continue;
                    }

                    // Confidence-Scheduled Dynamic K: stop drafting when confidence drops (huge MoE bandwidth win!)
                    int rem = max_gen - gen_cnt;
                    int max_lin = std::min(6, rem);
                    int dyn_k = 1;
                    for (int s = 0; s < max_lin; ++s) {
                        if (prop.conf[s] >= conf_th) dyn_k = s + 1;
                        else break;
                    }
                    TreeSpec tree{};
                    if (use_dspark_tree && rem >= 2 && prop.conf[0] >= 0.48f) {
                        // Adaptive Tree: main chain of dyn_k (capped at 5) + high-value top-2 branch only when worthwhile
                        int main_k = std::min(dyn_k, std::min(5, rem));
                        tree.M = 1 + main_k;
                        tree.tok[0] = cur_tok; tree.depth[0] = 0; tree.parent[0] = -1; tree.anc_mask[0] = 1;
                        for (int i = 1; i <= main_k; ++i) {
                            tree.tok[i] = prop.top1[i - 1];
                            tree.depth[i] = i;
                            tree.parent[i] = i - 1;
                            tree.anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1);
                        }
                        // Add top-2 branch at depth 1 only if root is moderately uncertain (0.48 <= conf[0] < 0.80)
                        if (prop.conf[0] < 0.80f && tree.M < 8) {
                            int b0 = tree.M++;
                            tree.tok[b0] = prop.top2[0]; tree.depth[b0] = 1; tree.parent[b0] = 0;
                            tree.anc_mask[b0] = (uint16_t)((1u << 0) | (1u << b0));
                            if (prop.conf[0] < 0.62f && rem >= 2 && tree.M < 8) {
                                int b1 = tree.M++;
                                tree.tok[b1] = prop.top2_child0; tree.depth[b1] = 2; tree.parent[b1] = b0;
                                tree.anc_mask[b1] = (uint16_t)((1u << 0) | (1u << b0) | (1u << b1));
                            }
                        }
                    } else {
                        tree.M = dyn_k + 1;
                        tree.tok[0] = cur_tok; tree.depth[0] = 0; tree.parent[0] = -1; tree.anc_mask[0] = 1;
                        for (int i = 1; i <= dyn_k; ++i) {
                            tree.tok[i] = prop.top1[i - 1];
                            tree.depth[i] = i;
                            tree.parent[i] = i - 1;
                            tree.anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1);
                        }
                    }
                    int32_t saved_seq = state.seq_len;
                    float X_tree[16 * HIDDEN];
                    for (int i = 0; i < tree.M; ++i) mdl.lookup_embed(tree.tok[i], X_tree + (size_t)i * HIDDEN);
                    auto t_v0 = Clock::now();
                    forward_batch(mdl, state, X_tree, tree.M, logits.data(), tree.M, &tree);
                    double ms_ver = ms_since(t_v0);

                    int acc_nodes[16], n_acc_nodes = 1;
                    acc_nodes[0] = 0;
                    int32_t emit[16]; int n_emit = 0;
                    int cur_node = 0;
                    dr_tot += dyn_k;
                    n_steps++;
                    while (true) {
                        int32_t ti = argmax_vocab(logits.data() + (size_t)cur_node * VOCAB);
                        emit[n_emit++] = ti;
                        if (ti == TOK_EOS1 || ti == TOK_EOS2 || gen_cnt + n_emit >= max_gen) break;
                        int matched_child = -1;
                        for (int c = 1; c < tree.M; ++c) {
                            if (tree.parent[c] == cur_node && tree.tok[c] == ti) { matched_child = c; break; }
                        }
                        if (matched_child >= 0) {
                            acc_nodes[n_acc_nodes++] = matched_child;
                            cur_node = matched_child;
                            dr_acc++;
                        } else break;
                    }
                    // Compact accepted path KV-cache & DSpark features in place (zero corruption!)
                    for (int i = 0; i < n_acc_nodes; ++i) {
                        int src = acc_nodes[i];
                        if (src != i) {
                            for (int l = 0; l < N_LAYERS; ++l) {
                                std::memcpy(state.k_cache[l].data() + (size_t)(saved_seq + i) * KV_DIM,
                                            state.k_cache[l].data() + (size_t)(saved_seq + src) * KV_DIM, KV_DIM * sizeof(float));
                                std::memcpy(state.v_cache[l].data() + (size_t)(saved_seq + i) * KV_DIM,
                                            state.v_cache[l].data() + (size_t)(saved_seq + src) * KV_DIM, KV_DIM * sizeof(float));
                            }
                            for (int s = 0; s < 5; ++s) {
                                std::memcpy(state.dspark_feat[s].data() + (size_t)i * HIDDEN,
                                            state.dspark_feat[s].data() + (size_t)src * HIDDEN, HIDDEN * sizeof(float));
                            }
                        }
                    }
                    state.seq_len = saved_seq + n_acc_nodes;
                    auto t_c0 = Clock::now();
                    dspark_append_context(mdl, dspark, dstate, state.dspark_feat, n_acc_nodes, saved_seq);
                    double ms_ctx = ms_since(t_c0);
                    if (prof_ds && n_steps <= 5) {
                        std::fprintf(stderr, "[DSPARK step=%d M=%d dyn_k=%d emit=%d] prop=%.1f ver=%.1f ctx=%.1f ms | conf=%.2f,%.2f,%.2f,%.2f\n",
                                     n_steps, tree.M, dyn_k, n_emit, ms_prop, ms_ver, ms_ctx,
                                     prop.conf[0], prop.conf[1], prop.conf[2], prop.conf[3]);
                    }

                    ds_win_emit += n_emit; ds_win_steps += 1;
                    if (ds_win_steps >= 10) {
                        if (ds_win_emit * 10 < ds_win_steps * 16) ds_cooldown = 16;
                        ds_win_emit = 0; ds_win_steps = 0;
                    }
                    for (int i = 0; i < n_emit && gen_cnt < max_gen; ++i) {
                        cur_tok = emit[i];
                        std::printf("[TOK] %d\n", cur_tok);
                        hist.push_back(cur_tok);
                        gen_cnt++;
                        if (cur_tok == TOK_EOS1 || cur_tok == TOK_EOS2) break;
                    }
                    std::fflush(stdout);
                    continue;
                }
                int32_t d_toks[3];
                int k = use_draft ? propose_ngram_draft(hist, std::min(3, max_gen - gen_cnt), d_toks) : 0;
                if (k == 0) {
                    float x1[HIDDEN];
                    mdl.lookup_embed(cur_tok, x1);
                    forward_batch(mdl, state, x1, 1, logits.data(), 1);
                    cur_tok = argmax_vocab(logits.data());
                    std::printf("[TOK] %d\n", cur_tok); std::fflush(stdout);
                    hist.push_back(cur_tok);
                    gen_cnt++;
            } else {
                    int32_t saved_seq = state.seq_len;
                    int32_t Mv = k + 1;
                    float X_ver[4 * HIDDEN];
                    mdl.lookup_embed(cur_tok, X_ver);
                    for (int i = 0; i < k; ++i) mdl.lookup_embed(d_toks[i], X_ver + (size_t)(i + 1) * HIDDEN);
                    forward_batch(mdl, state, X_ver, Mv, logits.data(), Mv);

                    int acc = 0;
                    int32_t emit[4];
                    int n_emit = 0;
                    dr_tot += k;
                    for (int i = 0; i < k; ++i) {
                        int32_t ti = argmax_vocab(logits.data() + (size_t)i * VOCAB);
                        emit[n_emit++] = ti;
                        if (ti == d_toks[i]) { acc++; dr_acc++; }
                        else break;
                    }
                    if (acc == k) emit[n_emit++] = argmax_vocab(logits.data() + (size_t)k * VOCAB);

                    // Zero-cost KV-cache rollback
                    state.seq_len = saved_seq + acc + 1;
                    for (int i = 0; i < n_emit && gen_cnt < max_gen; ++i) {
                        cur_tok = emit[i];
                        std::printf("[TOK] %d\n", cur_tok);
                        hist.push_back(cur_tok);
                        gen_cnt++;
                        if (cur_tok == TOK_EOS1 || cur_tok == TOK_EOS2) break;
                    }
                    std::fflush(stdout);
                }
            }
            double dec_ms = ms_since(td0);
            double avg_len = (n_steps > 0) ? ((double)(gen_cnt - 1) / (double)n_steps) : 1.0;
            std::printf("[METRICS] pf_tok=%d pf_ms=%.1f dec_tok=%d dec_ms=%.1f draft_acc=%d/%d steps=%d avg_len=%.2f\n",
                        n_tok, pf_ms, gen_cnt, dec_ms, dr_acc, dr_tot, n_steps, avg_len);
            std::fflush(stdout);
        }
    }
    return 0;
}
