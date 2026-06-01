# PROTOTYPE: `pdi` provider-kind + single-entry NPU catalog

Goal: dispatch an **iree-amd-aie PDIR** (objectFifo-authored NPU kernel) through `ggml-hrx`'s existing
HRX dispatch path, with **no IREE compiler/VM** — proving the catalog socket is format-agnostic
(HSACO → PDI). See `iree-amd-aie-workspace/.knowledge/design/llama-cpp-integration.md`.

## What this prototype adds (done)
- `ggml_backend_hrx_provider_kind::pdi` (enum value) in `ggml-hrx.cpp`.
- `ggml_backend_hrx_load_pdi_provider()` — loads a PDI via `hrx_executable_load_data(..., "amdaie-pdi-fb")`,
  dispatches by **ordinal 0**, and **synthesizes `export_info` from the catalog ABI** instead of calling
  `hrx_executable_lookup_export_by_name` / `export_info` (the xrt-lite HAL executable implements only
  `.destroy`, so reflection crashes — this routes around that gap).
- `ggml_backend_hrx_load_catalog_provider()` now consults the **PDI catalog first** when the gfx target
  starts with `npu` (no HSACO fallback on NPU).
- `GGML_HRX_GFX_TARGET` env override (set `npu4`) so we target the NPU without GPU-arch detection.
- `hrx_pdi_catalog_npu4.cpp` — single-entry catalog: the embedded 64×64×64 i32 matmul PDI
  (`hrx_matmul_64x64_i32`, npu4, format `amdaie-pdi-fb`, 3 bindings, 0 constants, workgroup 1×1×1),
  built by `iree-amd-aie-workspace/tools/aie_ll_compile` from `examples/matmul_64x64_64x64_i32.mlir`.

The PDI itself is **already proven runnable** standalone over HRX+xrt-lite via
`iree-amd-aie-workspace/tools/aie_ll.py` (matmul → 256). This prototype is the wiring that lets
`ggml-hrx` (and hence llama.cpp's `graph_compute`) be the dispatcher instead of a standalone runner.

## STATUS: end-to-end PASS on NPU (2026-05-21)
A 64×64 i32 MUL_MAT dispatched **through `ggml_backend_graph_compute` → ggml-hrx → the PDI** on the real
NPU returned 128 everywhere (mismatches 0/4096), IREE compiler/VM bypassed. Build: `libggml-base` (top-level
cmake, `GGML_HRX=OFF`) + g++-compile `ggml-hrx.cpp` + `prototype/*.cpp` (incl. the HSACO stub) linked
against `hrx/build-xrtlite/src/libhrx/libhrx.so`; run with
`HRX_GPU_DRIVER=xrt-lite HRX_XRT_LITE_N_CORE_ROWS=4 GGML_HRX_GFX_TARGET=npu4 HRX_SKIP_SHUTDOWN=1`.
Two fixes were needed beyond the load path: (1) **explicit `hrx_stream_flush`** after the dispatch (a single
dispatch never hits the batch-submit threshold, and `ggml_backend_hrx_synchronize` only waits, doesn't
flush); (2) **separate backend buffer per binding** — see the offset gap below.

## UPDATE 3 (2026-05-22): HRX teardown fixed → multi-kernel on one device works
- **The teardown abort the design doc flagged no longer reproduces** (clean shutdown, repeated
  device create/destroy via `hrx-ll-run --iters=5` is clean). `HRX_SKIP_SHUTDOWN` is **not needed** and
  is harmful (it leaks the hwctx → back-to-back runs contaminate).
- **Real bug found + FIXED — hwctx leak on kernel switch.** `iree_hal_xrt_lite_executable` is raw-allocated
  (`iree_allocator_malloc`, zeroed) but holds a `std::unique_ptr<shim_xdna::hw_ctx> context` (the device hw
  context, created lazily on first dispatch). `iree_hal_xrt_lite_native_executable_destroy` did
  `iree_allocator_free` **without running the C++ destructor**, so `~hw_ctx → delete_ctx_on_device` never
  ran → every kernel switch leaked its hwctx and the next hwctx conflicted (zeros). Fix (one line):
  `executable->context.reset();` before the free in `executable.cc`. Rebuild libhrx.
- **Result:** with the fix + **no `HRX_SKIP_SHUTDOWN`**, 4 kernels run back-to-back in ONE process on ONE
  device — i32 64×64→128, i8 64×64×128→256, i32 64×64→128, i32 128×128×256→512 — **ALL PASS**, clean exit.
  `test_matmul_pdi multi` exercises this.
- **Remaining (separate, deeper): column-count change between hwctxs.** A 2-col kernel after 1-col kernels
  (or vice-versa) on the same device gives wrong results (firmware column-partition not reconfigured).
  **Workaround = compile every kernel for one consistent core grid** (a real model picks one grid anyway):
  recompiling the 128×128×256 matmul at `--rows=1 --cols=1` made the full multi pass. Run all kernels at a
  fixed `HRX_XRT_LITE_N_CORE_COLS`.

## UPDATE 2 (2026-05-22): low-level authoring loop + i8 ukernels through ggml-hrx
- **Low-level authoring loop VERIFIED.** Edited the captured placed IR (core output-init constant
  `dense<0>` → `dense<5>`), recompiled via `iree-amd-aie-workspace/tools/compile_placed_objectfifo.py`
  (wrap in hal.executable + `--compile-from=executable-sources --iree-amdaie-lower-to-aie-pipeline=placed-objectfifo`),
  ran on NPU → every result shifted `128 → 133`. So genuine hand/LLM edits to placed IR round-trip to a
  PDI with verifiable behavior change. (The earlier "pattern-iteration bug" was a misdiagnosis — it was
  the front-end running because bare IR entered at `--compile-from=start`.)
- **i8 (aie2p's throughput dtype) now runs through ggml-hrx.** On npu4, i8/bf16 matmul needs the **peano
  ukernel** (i32 is the only pure-vectorization path). The bundled `Target/uKernels/npu4/peano/matmul.cc`
  instantiates i8 tiles `(M,N,K)` = (32,32,32),(32,32,64),(64,32,128),(32,32,128),**(64,64,128)** — NOT
  (64,64,64). So a 64×64×**128** i8 matmul hits the bundled `(64,64,128)` ukernel (no compiler rebuild):
  `aie_ll_compile … -- --iree-amdaie-enable-ukernels=all --iree-amd-aie-enable-chess-for-ukernel=0`
  (chess needs Vitis; `=0` selects peano). Catalog now has 3 entries; the gate accepts i8 inputs/i32
  output. **All three PASS on NPU run-in-isolation:** i32 64×64×64→128, i32 128×128×256 (2×2)→512,
  **i8 64×64×128→256**.
- **OPERATIONAL CAVEAT — `HRX_SKIP_SHUTDOWN=1` leaks the hwctx → back-to-back runs contaminate** (esp.
  with a different `HRX_XRT_LITE_N_CORE_COLS`): the first run passes, later ones get zeros. Run each
  kernel in a **fresh, isolated process** (or fix the HRX teardown so shutdown is clean). This is why a
  3-kernel batch showed 1 PASS + 2 FAIL while each passes alone.

## UPDATE (offset gap FIXED; multi-core PASS; flow eval)
- **Per-binding offset gap FIXED in the iree-amd-aie xrt-lite HAL** (see below) — packed-buffer matmul
  through ggml-hrx now PASSes (default `pipeline` path = `reconfigure + normal_run`; fix added the binding
  offset in `kernel::add_arg_bo_offset` + `direct_command_buffer.cc`, both normal_run and chained_run).
- **Multi-core works**: a 128×128×256 i32 GEMM compiled at a 2×2 core grid (`aie_ll_compile --rows=2
  --cols=2`) PASSes through ggml-hrx on the NPU (512, 0/16384) with `HRX_XRT_LITE_N_CORE_COLS=2`. The
  catalog is now multi-entry and the gate is shape-driven (by element counts). Test takes `M N K` argv.
- **Flow-evaluation blockers found (worked around):**
  - *bf16/i8 on npu4 need the ukernel path* (pure vectorization is i32-only; `run.py:1788`). `--iree-amdaie-enable-ukernels=all`
    defaults to **chess** (needs Vitis, absent) → use `--iree-amd-aie-enable-chess-for-ukernel=0` for peano,
    but then the per-tile **peano ukernel object is undefined** (`matmul_i8_i8_i32_64x64x64_8x8x8`) — needs
    the ukernel-object build set up. So i32 is the only no-extra-toolchain dtype today.
  - *placed-objectFifo direct-compile entry exists* (`--iree-amdaie-lower-to-aie-pipeline=placed-objectfifo`
    in the newer `iree-build` iree-compile, not the older `iree-install`) but **fails on our captured IR**
    with "failed to apply patterns ... infinite fixed point iteration" — a compiler-pass bug to debug
    before authoring/compiling truly from placed IR. Today the working path is linalg→objectFifo→PDI.

## NEW GAP FOUND: xrt-lite PDI dispatch ignores per-binding buffer offsets
`ggml_backend_alloc_ctx_tensors` packs a/b/dst into ONE buffer at offsets 0/16384/32768; the bindings are
`{same buffer, offset}`. The PDI path patches device *base* addresses into the control code and does **not**
add `hrx_buffer_ref_t.offset`, so all three aliased offset 0 → dst (offset 32768) stayed zero. Giving each
tensor its own buffer (offset 0) → correct 128. **Real models pack tensors into shared buffers, so this
must be fixed in the iree-amd-aie xrt-lite HAL (apply the binding offset in the DDR_PATCH address) before
anything beyond toy single-op tests.** The HSACO path is unaffected (HIP kernels add the offset in userspace).

## Remaining wiring (not done — the honest gaps)
1. **Op dispatch path.** A generic `GGML_OP_MUL_MAT` (M=64) does not map to any existing HSACO catalog
   kernel (those are `mul_mat_vec_*`, M=1). To dispatch this matmul end-to-end through `graph_compute`,
   add a MUL_MAT→pdi-provider dispatch that builds the 3 buffer bindings (lhs/rhs/out) and calls
   `hrx_stream_dispatch(stream, exe, 0, &cfg, /*constants*/nullptr, 0, bindings, 3, flags)`.
2. **Accept `kind == pdi` in op gating.** The `supports_op`-style readiness checks test
   `provider.kind == hsaco`; add `|| kind == pdi` (or a `provider.loaded()` helper) where a PDI provider
   should count.
3. **Build.** `ggml-hrx`'s `CMakeLists.txt` requires ROCm clang to build the HSACO kernels and
   `find_package(hrx)`. For an NPU-only build, point `hrx` at the **xrt-lite HRX** (no ROCm) and skip the
   HSACO kernel compile (the PDI catalog needs no `clang -x hip`). Add `prototype/hrx_pdi_catalog_npu4.cpp`
   to the `ggml-add_backend_library(ggml-hrx ...)` sources.
4. **num_tiles ABI / device create.** On amdxdna ≥0.15.0 the xrt-lite device wants
   `num_tiles = cols × core_rows`; create the HRX device for npu4 with `n_core_rows=4` (else
   CREATE_HWCTX → EINVAL). HRX teardown aborts → run with `HRX_SKIP_SHUTDOWN=1`.

## Run (once 1–3 are wired, on the NPU — serialize, never 2nd concurrent run)
```
GGML_HRX_GFX_TARGET=npu4 HRX_GPU_DRIVER=xrt-lite HRX_SKIP_SHUTDOWN=1 \
  ./test-backend-hrx   # or a one-op MUL_MAT 64x64 test vs CPU reference
```
