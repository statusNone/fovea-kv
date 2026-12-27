// SPDX-License-Identifier: MIT
#include "../examples/dory_backend_adapter.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CALL(call)                                                                                      \
    do {                                                                                                \
        if ((call) != FOVEA_KV_OK) {                                                                    \
            fprintf(stderr, "%s: %s\n", #call, fovea_kv_last_error(h));                                 \
            goto fail;                                                                                  \
        }                                                                                               \
    } while (0)
static const char *sink = "<|im_start|>system\nAnswer concisely with the single value word "
                          "only.<|im_end|>\n<|im_start|>user\nReference entries:\n";
static const char *query = "Question: What is the hull plating of vessel Kestrel-7? Answer with the "
                           "single value word only.<|im_end|>\n<|im_start|>assistant\n<think></think>";
int main(void) {
    const char *lib = getenv("FOVEA_DORY_LIB"), *model = getenv("FOVEA_DORY_GGUF");
    if (!lib)
        lib = getenv("DORY_BAREMETAL_LIB");
    if (!model)
        model = getenv("DORY_MODEL_GGUF");
    if (!lib && !model)
        return 77;
    fovea_kv_backend_v1_t table;
    fovea_kv_t *h = NULL;
    void *ctx = NULL;
    if (dory_adapter_open(lib, model, &table, &ctx))
        return 1;
    fovea_kv_config_t cfg;
    fovea_kv_config_default(&cfg);
    if (fovea_kv_create_with_backend(&table, ctx, &cfg, &h)) {
        table.destroy(ctx);
        return 1;
    }
    fovea_kv_model_info_t info;
    CALL(fovea_kv_model_info(h, &info));
    if (info.open_nvidia_fds)
        goto fail;
    puts("open_nvidia_fds=0");
    float vec[3072];
    for (uint32_t l = 12; l <= 26; l += 14) {
        const int32_t id = 17;
        CALL(fovea_kv_read_wsig(h, &id, 1, l, true, 1, vec, 3072));
        double norm = 0;
        for (size_t i = 0; i < 3072; ++i)
            norm += vec[i] * vec[i];
        if (!isfinite(norm) || norm <= 0)
            goto fail;
        printf("L%u tap norm=%f\n", l, sqrt(norm));
    }
    CALL(fovea_kv_set_sinks_text(h, sink, NULL));
    CALL(fovea_kv_pool_encode_page(h, "a", "Entry: The hull plating of vessel Kestrel-7 is Wave.\n",
                                   NULL));
    CALL(fovea_kv_pool_encode_page(h, "b", "Entry: The hull plating of vessel Kestrel-7 is Steel.\n",
                                   NULL));
    size_t nq = 0, nwave = 0, nsteel = 0;
    CALL(fovea_kv_tokenize(h, query, false, NULL, 0, &nq));
    CALL(fovea_kv_tokenize(h, " Wave.", false, NULL, 0, &nwave));
    CALL(fovea_kv_tokenize(h, " Steel.", false, NULL, 0, &nsteel));
    fovea_kv_gen_cfg_t gen;
    fovea_kv_gen_cfg_default(&gen);
    gen.max_tokens = (uint32_t)(nwave > nsteel ? nwave : nsteel) + 16;
    for (int arm = 0; arm < 4; ++arm) {
        CALL(fovea_kv_pool_set_state(h, "a", FOVEA_KV_PAGE_INACTIVE, 0));
        CALL(fovea_kv_pool_set_state(h, "b", FOVEA_KV_PAGE_INACTIVE, 0));
        CALL(fovea_kv_stream_begin(h, "", NULL));
        if (arm)
            CALL(fovea_kv_pool_set_beta(h, "a", arm == 3 ? 1 : 0));
        if (arm >= 2)
            CALL(fovea_kv_pool_set_beta(h, "b", arm == 2 ? 1 : 0));
        CALL(fovea_kv_stream_append(h, query, NULL, NULL));
        fovea_kv_stats_t stats;
        CALL(fovea_kv_pool_stats(h, &stats));
        if (stats.band2_tokens != nq)
            goto fail;
        if (arm) {
            float mass;
            CALL(fovea_kv_page_gaze(h, "a", 26, &mass));
            printf("L26 gaze=%f\n", mass);
            if (!(mass > 0))
                goto fail;
        }
        fovea_kv_gen_result_t res = {0};
        CALL(fovea_kv_stream_generate(h, &gen, &res));
        char *first = res.text;
        while (*first && isspace((unsigned char)*first))
            ++first;
        size_t len = 0;
        while (isalpha((unsigned char)first[len]))
            ++len;
        printf("arm=%d first=%.*s excerpt_tokens=0\n", arm, (int)len, first);
        bool wave = len == 4 && !memcmp(first, "Wave", 4),
             steel = len == 5 && !memcmp(first, "Steel", 5);
        bool pass = arm == 0 ? !strstr(res.text, "Wave") && !strstr(res.text, "Steel")
                             : (arm == 3 ? steel : wave);
        fovea_kv_gen_result_free(&res);
        if (!pass)
            goto fail;
    }
    fovea_kv_close(h);
    return 0;
fail:
    fovea_kv_close(h);
    return 1;
}
