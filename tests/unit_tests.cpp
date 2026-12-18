#define PTX_PROFILER_NO_MAIN
#include "../ptx_profiler.cpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_EQ(actual, expected)                                        \
    do {                                                                   \
        auto _a = (actual);                                                \
        auto _e = (expected);                                              \
        if (_a != _e) {                                                    \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__          \
                      << " | Expected: " << _e << ", Got: " << _a << "\n"; \
            g_failed++;                                                    \
            return;                                                        \
        }                                                                  \
    } while (0)

#define ASSERT_NEAR(actual, expected, eps)                                 \
    do {                                                                   \
        double _a = static_cast<double>(actual);                           \
        double _e = static_cast<double>(expected);                         \
        if (std::fabs(_a - _e) > (eps)) {                                  \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__          \
                      << " | Expected: " << _e << ", Got: " << _a << "\n"; \
            g_failed++;                                                    \
            return;                                                        \
        }                                                                  \
    } while (0)

#define RUN_TEST(fn)                                                       \
    do {                                                                   \
        int before = g_failed;                                             \
        fn();                                                              \
        if (g_failed == before) {                                          \
            g_passed++;                                                    \
            std::cout << "[PASS] " << #fn << "\n";                         \
        }                                                                  \
    } while (0)

static void test_comments_loc_and_double_colon() {
    const std::string ptx = R"(
        // Fake op in comment: fma.rn.f32 %f0, %f1, %f2, %f3;
        .version 8.4
        .target sm_90, texmode_independent
        .address_size 64
        .file 1 "test.cu"

        .visible .entry k_edge(.param .u64 p0) {
            .reg .f32 %f<4>;
            .loc 1 42 5
            ld.global.L1::evict_first.f32 %f0, [%rd0];
            /* Block comment: add.f64 %fd0, %fd1, %fd2; */
            st.shared::cta.f32 [%r0], %f0;
            fma.rn.f32 %f1, %f0, %f2, %f3;
            ret;
        }
    )";

    PtxFileMeta meta;
    std::vector<KernelStats> res;
    parse_ptx_file(ptx, meta, res);

    ASSERT_EQ(meta.target, "sm_90");
    ASSERT_EQ(res.size(), size_t(1));
    ASSERT_EQ(res[0].global_load_bytes, 4ULL);
    ASSERT_EQ(res[0].shared_store_bytes, 4ULL);
    ASSERT_EQ(res[0].fp32_flops, 2ULL);
    ASSERT_EQ(res[0].fp64_flops, 0ULL);
    ASSERT_EQ(res[0].unknown_ops.empty(), true);
}

static void test_tensor_cores_and_precisions() {
    const std::string ptx = R"(
        .visible .entry k_tensor() {
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};
            wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 %f0, %d0, %d1;
            fma.rn.bf16x2 %r0, %r1, %r2, %r3;
            testp.finite.f32 %p0, %f0;
            ret;
        }
    )";

    PtxFileMeta meta;
    std::vector<KernelStats> res;
    parse_ptx_file(ptx, meta, res);

    ASSERT_EQ(res.size(), size_t(1));
    ASSERT_EQ(res[0].tensor_insts, 2ULL);
    ASSERT_EQ(res[0].tensor_flops_per_thread, 128ULL + 1024ULL);
    ASSERT_EQ(res[0].fp16_bf16_flops, 4ULL);
    ASSERT_EQ(res[0].bit_cmp_ops, 1ULL); // testp
}

static void test_funcs_loops_and_unknowns() {
    const std::string ptx = R"(
        .func helper() {
            add.s32 %r0, %r1, %r2;
            ret;
        }
        .visible .entry k_loop() {
            mov.u32 %r0, 0;
        L_TOP:
            add.f32 %f0, %f0, %f1;
            @%p0 bra L_TOP;
            future_experimental_op.f32 %f0, %f1;
            ret;
        }
    )";

    PtxFileMeta meta;
    std::vector<KernelStats> res;
    parse_ptx_file(ptx, meta, res);

    ASSERT_EQ(res.size(), size_t(2));
    ASSERT_EQ(res[0].is_entry, false);
    ASSERT_EQ(res[1].is_entry, true);
    ASSERT_EQ(res[1].loop_count, 1ULL);
    ASSERT_EQ(res[1].insts_in_loops, 2ULL);
    ASSERT_EQ(res[1].unknown_ops.count("future_experimental_op.f32"), size_t(1));
}

static void test_sample_fixture_file() {
    std::ifstream file("tests/fixtures/sample_kernels.ptx");
    if (!file) file.open("fixtures/sample_kernels.ptx");
    ASSERT_EQ(file.is_open(), true);

    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    PtxFileMeta meta;
    std::vector<KernelStats> res;
    parse_ptx_file(content, meta, res);

    ASSERT_EQ(meta.ptx_version, "8.4");
    ASSERT_EQ(meta.target, "sm_89");
    ASSERT_EQ(res.size(), size_t(3));

    // 1. saxpy_f32
    ASSERT_EQ(res[0].name, "saxpy_f32");
    ASSERT_EQ(res[0].total_insts, 18ULL);
    ASSERT_EQ(res[0].total_flops(), 2ULL);
    ASSERT_EQ(res[0].int_ops, 5ULL);
    ASSERT_EQ(res[0].total_global_bytes(), 12ULL);
    ASSERT_EQ(res[0].vreg_32bit_equiv, 24ULL);
    ASSERT_EQ(res[0].loop_count, 0ULL);
    ASSERT_EQ(res[0].unknown_ops.empty(), true);

    // 2. gemm_mma_f16
    ASSERT_EQ(res[1].name, "gemm_mma_f16");
    ASSERT_EQ(res[1].total_insts, 17ULL);
    ASSERT_EQ(res[1].tensor_flops_per_thread, 128ULL);
    ASSERT_EQ(res[1].total_global_bytes(), 32ULL);
    ASSERT_EQ(res[1].total_shared_bytes(), 40ULL);
    ASSERT_EQ(res[1].static_shared_bytes, 8192ULL);
    ASSERT_EQ(res[1].loop_count, 1ULL);
    ASSERT_EQ(res[1].insts_in_loops, 10ULL);
    ASSERT_NEAR(res[1].arithmetic_intensity(), 4.0, 1e-6);
    ASSERT_EQ(res[1].unknown_ops.empty(), true);

    // 3. softmax_spill_demo
    ASSERT_EQ(res[2].name, "softmax_spill_demo");
    ASSERT_EQ(res[2].total_insts, 11ULL);
    ASSERT_EQ(res[2].fp32_flops, 2ULL);
    ASSERT_EQ(res[2].sfu_ops, 2ULL);
    ASSERT_EQ(res[2].total_local_bytes(), 8ULL);
    ASSERT_EQ(res[2].static_local_bytes, 16ULL);
    ASSERT_EQ(res[2].sync_warp_insts, 1ULL);
    ASSERT_NEAR(res[2].arithmetic_intensity(), 0.5, 1e-6);
    ASSERT_EQ(res[2].unknown_ops.empty(), true);
}

int main() {
    RUN_TEST(test_comments_loc_and_double_colon);
    RUN_TEST(test_tensor_cores_and_precisions);
    RUN_TEST(test_funcs_loops_and_unknowns);
    RUN_TEST(test_sample_fixture_file);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
