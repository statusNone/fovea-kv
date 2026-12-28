// SPDX-License-Identifier: MIT
#ifndef DORY_BACKEND_ADAPTER_H
#define DORY_BACKEND_ADAPTER_H
#include "fovea_kv.h"
/* Opens a single CPU model. The resulting table owns ctx after successful
 * fovea_kv_create_with_backend. Otherwise the caller must call destroy. */
int dory_adapter_open(const char *library, const char *gguf,
                      fovea_kv_backend_v1_t *table, void **ctx);
/* Set the same k with fovea_kv_set_backend_loops after attaching the table. */
int dory_adapter_open_loops(const char *library, const char *gguf, int loops,
                            fovea_kv_backend_v1_t *table, void **ctx);
#endif
