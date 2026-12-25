// SPDX-License-Identifier: MIT
// Test-only LD_PRELOAD guard for a process that loads one hybrid GGUF.
#include <llama.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>

static std::atomic<unsigned long> copies{0};

extern "C" void llama_memory_seq_cp(llama_memory_t mem, llama_seq_id src, llama_seq_id dst,
                                    llama_pos begin, llama_pos end) {
    if (begin != -1 || end != -1) {
        std::fprintf(stderr, "partial hybrid sequence copy [%d, %d)\n", begin, end);
        std::_Exit(71);
    }
    static const auto forward = reinterpret_cast<decltype(&llama_memory_seq_cp)>(
        dlsym(RTLD_NEXT, "llama_memory_seq_cp"));
    if (!forward) std::_Exit(72);
    ++copies;
    forward(mem, src, dst, begin, end);
}

extern "C" int32_t llama_process(llama_context *ctx, llama_process_type type, llama_batch_ext *batch) {
    if (std::getenv("FOVEA_TEST_NO_FORWARD")) {
        std::fputs("unexpected model forward during warm restore\n", stderr);
        std::_Exit(74);
    }
    static const auto forward = reinterpret_cast<decltype(&llama_process)>(dlsym(RTLD_NEXT, "llama_process"));
    if (!forward) std::_Exit(72);
    return forward(ctx, type, batch);
}

__attribute__((destructor)) static void report() {
    std::fprintf(stderr, "whole hybrid sequence copies: %lu\n", copies.load());
    if (!copies.load()) std::_Exit(73);
}
