// SPDX-License-Identifier: MIT
// Capability control for test processes only. CPU tests exercise the fallback
// lifecycle without removing the only backend that can execute the reserve graph.
#include <llama.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

extern "C" bool ggml_backend_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor *op) {
    static auto next = reinterpret_cast<decltype(&ggml_backend_dev_supports_op)>(
        dlsym(RTLD_NEXT, "ggml_backend_dev_supports_op"));
    if (!next) {
        std::fprintf(stderr, "missing symbol: ggml_backend_dev_supports_op\n");
        std::_Exit(1);
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT && std::getenv("FOVEA_TEST_FLASH_FALLBACK") &&
        ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) return false;
    return next(dev, op);
}

extern "C" llama_context *llama_init_from_model(llama_model *model, llama_context_params cp) {
    static auto next = reinterpret_cast<decltype(&llama_init_from_model)>(
        dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (!next) {
        std::fprintf(stderr, "missing symbol: llama_init_from_model\n");
        std::_Exit(1);
    }
    const char *mode = std::getenv("FOVEA_TEST_FLASH_FALLBACK");
    if (mode && !std::strcmp(mode, "cpu") && cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO)
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return next(model, cp);
}
