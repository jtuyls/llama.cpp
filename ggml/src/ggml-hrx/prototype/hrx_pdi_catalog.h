#pragma once
// Prototype: a single-entry PDI catalog for the NPU, mirroring the HSACO
// catalog shape exactly. The only differences from a gfx1100 entry are
// gfx_target="npu4" and format="amdaie-pdi-fb"; the bytes are an
// iree-amd-aie PDIR (objectFifo-authored), not an AMD GCN HSACO.
#include <cstring>
#include "kernels/hrx_kernel_catalog.h"  // reuse struct ggml_hrx_kernel_entry

const ggml_hrx_kernel_entry * ggml_hrx_pdi_catalog_find(const char * name, const char * gfx_target);
