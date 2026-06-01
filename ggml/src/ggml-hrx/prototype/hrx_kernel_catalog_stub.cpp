// PROTOTYPE stub: satisfies the HSACO-catalog symbols that ggml-hrx.cpp expects
// from the generated hrx_kernel_catalog.cpp, for an NPU-only build that has no
// ROCm toolchain to compile the HSACO kernels. On an NPU target (gfx "npu*")
// ggml-hrx consults the PDI catalog instead, so an empty HSACO catalog is fine.
#include "kernels/hrx_kernel_catalog.h"

const ggml_hrx_kernel_entry * ggml_hrx_kernel_catalog_entries(size_t * count) {
    if (count) *count = 0;
    return nullptr;
}

const ggml_hrx_kernel_entry * ggml_hrx_kernel_catalog_find(const char *, const char *) {
    return nullptr;
}
