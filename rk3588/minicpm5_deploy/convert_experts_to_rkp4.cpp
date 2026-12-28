// Fast offline converter: minicpm5_experts_q4.bin (RME4) -> minicpm5_experts_rkp4.bin (RMP4)
// Repacks row-major INT4 experts into 3-Core RK3588 NPU INT4 NATIVE layout with zero re-quantization.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>

static void repack_matrix(const uint8_t* src, uint8_t* dst, int N, int K, int N_npu) {
    const int sn = N_npu / 3;
    const int nb_cnt = sn / 64;
    const int kb_cnt = K / 32;
    const int row_bytes = K / 2;
    const size_t shard_bytes = (size_t)sn * K / 2;
    std::memset(dst, 0, 3 * shard_bytes);
    for (int sh = 0; sh < 3; ++sh) {
        uint8_t* d_sh = dst + (size_t)sh * shard_bytes;
        for (int nb = 0; nb < nb_cnt; ++nb) {
            for (int kb = 0; kb < kb_cnt; ++kb) {
                uint8_t* d_blk = d_sh + ((size_t)nb * kb_cnt + kb) * (64 * 16);
                for (int nl = 0; nl < 64; ++nl) {
                    int row = sh * sn + nb * 64 + nl;
                    if (row < N) {
                        std::memcpy(d_blk + nl * 16, src + (size_t)row * row_bytes + kb * 16, 16);
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <in_experts_q4.bin> <out_experts_rkp4.bin>\n", argv[0]);
        return 1;
    }
    FILE* fi = std::fopen(argv[1], "rb");
    FILE* fo = std::fopen(argv[2], "wb");
    if (!fi || !fo) { std::fprintf(stderr, "Failed to open files\n"); return 2; }

    char mag[4]; uint32_t hdr[4];
    if (std::fread(mag, 1, 4, fi) != 4 || std::fread(hdr, 4, 4, fi) != 4) return 3;
    if (std::memcmp(mag, "RME4", 4) != 0) { std::fprintf(stderr, "Bad magic\n"); return 4; }
    std::fwrite("RMP4", 1, 4, fo);
    std::fwrite(hdr, 4, 4, fo);

    const uint32_t n_layers = hdr[0], n_exp = hdr[1], H = hdr[2], I = hdr[3];
    const int GU_N = 2 * (int)I, GU_K = (int)H, GU_N_NPU = 1152;
    const int DN_N = (int)H, DN_K = (int)I, DN_N_NPU = 2304;

    std::vector<float> gu_sc_in(GU_N), gu_sc_out(GU_N_NPU, 0.0f);
    std::vector<uint8_t> gu_in((size_t)GU_N * GU_K / 2), gu_out((size_t)GU_N_NPU * GU_K / 2);
    std::vector<float> dn_sc_in(DN_N), dn_sc_out(DN_N_NPU, 0.0f);
    std::vector<uint8_t> dn_in((size_t)DN_N * DN_K / 2), dn_out((size_t)DN_N_NPU * DN_K / 2);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_exp; ++e) {
            if (std::fread(gu_sc_in.data(), 4, GU_N, fi) != (size_t)GU_N) return 5;
            if (std::fread(gu_in.data(), 1, gu_in.size(), fi) != gu_in.size()) return 6;
            if (std::fread(dn_sc_in.data(), 4, DN_N, fi) != (size_t)DN_N) return 7;
            if (std::fread(dn_in.data(), 1, dn_in.size(), fi) != dn_in.size()) return 8;

            std::memcpy(gu_sc_out.data(), gu_sc_in.data(), GU_N * 4);
            repack_matrix(gu_in.data(), gu_out.data(), GU_N, GU_K, GU_N_NPU);
            std::memcpy(dn_sc_out.data(), dn_sc_in.data(), DN_N * 4);
            repack_matrix(dn_in.data(), dn_out.data(), DN_N, DN_K, DN_N_NPU);

            std::fwrite(gu_sc_out.data(), 4, GU_N_NPU, fo);
            std::fwrite(gu_out.data(), 1, gu_out.size(), fo);
            std::fwrite(dn_sc_out.data(), 4, DN_N_NPU, fo);
            std::fwrite(dn_out.data(), 1, dn_out.size(), fo);
        }
        if ((l + 1) % 9 == 0 || l + 1 == n_layers) {
            double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            std::printf("Layer %u/%u converted (%.1fs)\n", l + 1, n_layers, dt);
            std::fflush(stdout);
        }
    }
    std::fclose(fi);
    std::fclose(fo);
    double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    std::printf("DONE in %.1fs\n", dt);
    return 0;
}
