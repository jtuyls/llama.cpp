// PROTOTYPE end-to-end test: dispatch objectFifo-authored matmul PDIs through the
// ggml-hrx backend on the NPU, no IREE compiler/VM.
//
// We hand-build an i32/i8 GGML_OP_MUL_MAT node (ggml_mul_mat is float-only), run it
// through ggml_backend_graph_compute -> ggml-hrx graph_compute -> the pdi provider.
// a=[K,M], b=[N,K], dst=[N,M]; a=fill(1), b=fill(2) => 2*K everywhere (transpose-agnostic).
//
// Usage:
//   test_matmul_pdi [M N K [i8]]     # one kernel
//   test_matmul_pdi multi            # all catalogued kernels in ONE process/device
// Run (NPU single/shared — serialize). Proper shutdown is clean, so DO NOT set
// HRX_SKIP_SHUTDOWN (it leaks the hwctx and contaminates back-to-back runs). Use a
// fixed device geometry, e.g. HRX_XRT_LITE_N_CORE_ROWS=4 HRX_XRT_LITE_N_CORE_COLS=8.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-hrx.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

// Returns mismatch count (0 == PASS). Uses its own ggml context so many kernels
// can run on one backend/device (the real-model scenario).
static int run_one(ggml_backend_t backend, int M, int Nn, int K, bool i8) {
    const int32_t expected = 2 * K;
    ggml_init_params ip = { 16u*1024*1024, nullptr, /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);

    const ggml_type in_t = i8 ? GGML_TYPE_I8 : GGML_TYPE_I32;  // i8 in -> i32 acc
    ggml_tensor * a   = ggml_new_tensor_2d(ctx, in_t, K, M);
    ggml_tensor * b   = ggml_new_tensor_2d(ctx, in_t, Nn, K);
    ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Nn, M);
    dst->op = GGML_OP_MUL_MAT; dst->src[0] = a; dst->src[1] = b;  // hand-wired i32/i8 MUL_MAT

    // ggml packs a/b/dst into ONE backend buffer at different offsets (exercises the
    // xrt-lite per-binding-offset path). GGML_HRX_TEST_SEPARATE_BUFS=1 -> one buf each.
    if (std::getenv("GGML_HRX_TEST_SEPARATE_BUFS")) {
        ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(backend);
        ggml_tensor * tens[3] = { a, b, dst };
        for (int i = 0; i < 3; ++i) {
            ggml_backend_buffer_t bb = ggml_backend_buft_alloc_buffer(bt, ggml_nbytes(tens[i]));
            tens[i]->buffer = bb; tens[i]->data = ggml_backend_buffer_get_base(bb);
        }
    } else if (!ggml_backend_alloc_ctx_tensors(ctx, backend)) {
        fprintf(stderr, "FAIL: alloc_ctx_tensors\n"); ggml_free(ctx); return -1;
    }

    auto set_fill = [&](ggml_tensor * t, int32_t v) {
        const size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> b8(nb);
        if (i8) { for (size_t i = 0; i < nb; ++i) b8[i] = (uint8_t)(int8_t)v; }
        else    { int32_t * p = (int32_t *)b8.data(); for (size_t i = 0; i < nb/4; ++i) p[i] = v; }
        ggml_backend_tensor_set(t, b8.data(), 0, nb);
    };
    set_fill(a, 1); set_fill(b, 2);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph_compute\n"); ggml_free(ctx); return -1;
    }
    ggml_backend_synchronize(backend);

    const int nout = (int)ggml_nelements(dst);
    std::vector<int32_t> out(nout, -1);
    ggml_backend_tensor_get(dst, out.data(), 0, out.size()*sizeof(int32_t));
    int bad = 0; for (int i = 0; i < nout; ++i) if (out[i] != expected) ++bad;
    printf("  MUL_MAT %-7s M=%d N=%d K=%d -> out[0]=%d expected=%d  %s (mism %d/%d)\n",
           i8 ? "i8->i32" : "i32", M, Nn, K, out.empty()?-1:out[0], expected,
           bad == 0 ? "PASS" : "FAIL", bad, nout);
    ggml_free(ctx);
    return bad;
}

int main(int argc, char ** argv) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    if (!backend) { fprintf(stderr, "FAIL: ggml_backend_hrx_init\n"); return 2; }

    int bad = 0;
    if (argc > 1 && std::strcmp(argv[1], "multi") == 0) {
        // All catalogued kernels on ONE device (the real-model scenario).
        printf("multi-kernel on one ggml-hrx device:\n");
        bad += run_one(backend, 64, 64, 64, false);    // i32 1-col -> 128
        bad += run_one(backend, 64, 64, 128, true);    // i8  1-col -> 256 (peano ukernel)
        bad += run_one(backend, 64, 64, 64, false);    // i32 1-col -> 128 (repeat)
        bad += run_one(backend, 128, 128, 256, false); // i32 2-col -> 512 (col change last)
    } else {
        const int M  = argc > 1 ? atoi(argv[1]) : 64;
        const int Nn = argc > 2 ? atoi(argv[2]) : 64;
        const int K  = argc > 3 ? atoi(argv[3]) : 64;
        const bool i8 = argc > 4 && std::strcmp(argv[4], "i8") == 0;
        bad = run_one(backend, M, Nn, K, i8);
    }
    ggml_backend_free(backend);  // proper shutdown (no HRX_SKIP_SHUTDOWN needed)
    printf(bad == 0 ? "ALL PASS\n" : "FAILED\n");
    return bad == 0 ? 0 : 1;
}
