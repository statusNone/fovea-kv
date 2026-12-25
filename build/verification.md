# fovea-kv v2.1.0 verification

Gemma-2-2B-it Q6_K reached **24/24 first-value recall with SHARP** from **3/24 closed-book**. The full 26-layer KV payload is 106,496 bytes per token. The 13 global layers (odd indices 1 through 25) supply the gaze candidates. Local RTX 4050 greedy decoding used a strictly hash-checked profile. Colab usage was 0.00 CU.

## Gemma calibration and recall

The public GGUF has 2,151,393,120 bytes. Its local SHA-256 matched the publisher's LFS object ID. The CPU calibration profile selects gaze L1, signature L18 and BOKEH +2048 in a 4096-position window. SHA-256 of the JSON below is `f55079fb4366062f9155cee11c8e2371c6b1a4ae237f51a54341e7a48fb28326`. [GGUF](https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/blob/6b1e985736fb1ae6903e4837445a1db19a4a8f62/gemma-2-2b-it-Q6_K.gguf) · [Calibration profile](gemma-2-2b-it-Q6_K.fovea.json)

| Measurement | Result |
| --- | ---: |
| SHARP maximum absolute logit error against independent context | 0.000000 |
| +16 first post-gap token error | 0.000000 |
| +16 following token error after the cache update | 0.000000 |
| Maximum calibration attention conservation error | 1.645e-7 |
| Maximum live trial attention conservation error | 2.276e-7 |
| Greedy two-orientation conflict gate, SHARP → +2048 | 1/2 → 2/2 |
| Factual retrieval, closed-book → SHARP | 3/24 → 24/24 |
| Counterbalanced conflict recall, both SHARP → older page at +2048 | 21/32 → 32/32 |
| Gold values present in Band-2 queries | 0/56 |

The paired trials used the original plain-text queries, a BOS-prefixed sink, and separately tokenized pages. Each page attended to the base-model sinks during encoding. The mounted pool retained only its page rows. Generation allowed 24 tokens after measuring the longest gold answer at one token. The grader scored the first word of the first nonempty line and excluded the foil from the first six words. The benchmark input SHA-256 was `a7645e8730a8278250f73517822843c03b2ae3822256476a7b0aafb8d7d95eae`. [Reproduction harness](../tests/swa_recall.py)

The continuation test exposed a 1.2582686 logit error in the initial SWA bridge even though the first token matched. Upstream reused the shift input tensor address across the global and sliding cache updates. The driver now records the bridge cell and handles the shift input separately for each cache. Both logits match after the fix. A failed optical gate produces a SHARP-only profile. The CPU integration test also covers a cache round trip, null metadata output, rejected mount, prompt, append and generation overflows, atomic rollback, continued decoding and SHARP-only fallback. [SWA integration test](../tests/swa_test.py)

## CPU calibration controls

All five profiles passed with zero NVIDIA descriptors, zero SHARP error and conservation within 1e-6. The four previous models reproduced their v2.0.0 calibration JSON. Dory's zero +16 result measures NoPE gap invariance. The same release library was used with both llama backends.

| Model | GGUF SHA-256 | Global layers | Gaze / signature | Gap | Conservation error |
| --- | --- | ---: | --- | --- | ---: |
| Qwen3-0.6B Q8_0 | `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c` | 28/28 | L26 / L23 | 256 | 1.824e-7 |
| Qwen3-4B Instruct 2507 Q6_K | `cd7b21b38b3e71400587c184b6a9b04d3beb4d13fdae6464d4075dee4f1bc5ad` | 36/36 | L24 / L30 | 1024 | 1.851e-7 |
| Qwen3.5-4B Q6_K | `fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66` | 8/32 | L19 / L26 | 2048 | 1.658e-7 |
| Dory 2.0 4B Q6_K | `7abb2594ae1c919ce3d77db61412efee3bc1c7b6a87214c077bdc410a6de4356` | 6/52 | L26 / L43 | SHARP only | 1.493e-7 |
| Gemma-2-2B-it Q6_K | `f82c5c2230a8b452221706461eb93203443373625d96a05912d4f96c845c2775` | 13/26 | L1 / L18 | 2048 | 1.645e-7 |

Qwen and Gemma used the installed upstream `libllama.so.1` (build 12977, revision `1579b02545`, SHA-256 `5326fcd31b0fbe74b52b69da2cdf25e788965b31d96b80dde92fefbcd890ad59`). Upstream has not merged the `dory2` architecture. The stock loader rejected the Dory GGUF as an unknown architecture. The Dory regression selected the unpatched Dory public-ABI library from revision `c7a200958` through the dynamic loader (SHA-256 `7cfe345b657bdd9cef907579ad6bf6b40bb747c117d0d25e59f17d96c6adfaac`). Both installations have byte-identical public llama.h headers. The driver uses public llama and ggml/GGUF C interfaces. [Upstream architecture registry](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-arch.cpp)

## Flagship graph audit

The upstream source revision was `237d04487aef89b40e1b564bda5843308ac71b48`. The non-flash shared attention graph names probability tensors `kq_soft_max-<layer>` and value-weighted outputs `kqv_out-<layer>`. Gaze requires the probabilities. The common integer position input is `inp_pos`. These findings cover the graph contract. Live calibration and relocation on the two flagship GGUFs remain for the B200 run. [Shared graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-graph.cpp)

| Family | Attention and signature taps | Position and layout |
| --- | --- | --- |
| Pure GQA | Dense softmax and `l_out-<layer>` | Qwen3 controls have RoPE, no SWA and no recurrent layers. |
| GDP with NoPE | Full-attention softmax, last-loop `l_out` | Dory uses the existing recurrent hybrid path and SHARP pagination. |
| Interleaved SWA/global | Global softmax, `l_out` on either layer type | Gemma defaults to alternating layers and a 4096 window. Muse Glimmer 1.5 uses three SWA layers for each global layer, 52 layers and a 2048 window. Both report false for recurrent-hybrid detection. Muse reports model-level NORM RoPE but restricts rotation to SWA layers. Global NoPE disables BOKEH. |
| DeltaNet with full attention or QSA | Qwen3.5 uses the existing full-attention softmax and `l_out`. Qwen4 uses the non-flash QSA selection mask, softmax and `l_last-<layer>`. | Qwen4-35B-A3B maps to `qwen4exp`, reports hybrid and IMRoPE, and has 30 DeltaNet and 10 attention layers. The signature reader averages the residual streams at each token before pooling tokens. |

On Qwen4, the non-flash mask covers physical cache columns, including zeros in the probability row for unselected cells. The 2048-token indexer budget limits which cells receive attention. The grouped flash path can gather selected rows and omits the ordinary softmax tap. The driver disables flash attention. The QSA top-k scores and value-weighted outputs are unsuitable substitutes for gaze. Interleaved SWA also has two physical index tensors with the same name. The destination key-cache layer identifies which one supplied a row. [Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/qwen4exp.cpp) · [Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Muse graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/muse-glimmer.cpp) · [Muse configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json) · [Gemma graph](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/models/gemma2.cpp)

## Hybrid sequence copies

Upstream Qwen4 uses indexed hybrid memory. Its public sequence-copy implementation requires a whole-sequence range. The CPU regression guard stopped the previous release on its first partial Qwen3.5 copy, range `[0, 5)`, with exit status 71. The revised driver pins sink-only sequences across revision changes and keeps each relocated page in its own scratch sequence through commit or rollback. The multi-stream signature reader also validates the token dimension and contiguous float stride before fetching a row. [Upstream indexed memory](https://github.com/ggml-org/llama.cpp/blob/237d04487aef89b40e1b564bda5843308ac71b48/src/llama-memory-hybrid-idx.cpp#L206)

A test-only interposer observed the public copy calls in each CPU calibration and integration process. It exits on any arguments other than `(-1, -1)` or if it intercepts zero calls. With a hybrid model supplied in `FOVEA_KV_TEST_HYBRID` at configuration time, the optional fault-test build runs both programs under this guard through CTest. [Test runner](../tests/hybrid_copy_test.sh) · [Copy guard](../tests/hybrid_copy_guard.cpp)

| CPU model | Calibration copies | Integration copies | Partial copies |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 270 | 50 | 0 |
| Dory 2.0 4B | 208 | 52 | 0 |
| Total | 478 | 102 | 0 |

Both integration tests reproduced the continuation logits exactly after rollback. All five CPU calibration profiles reproduced their pre-fix JSON byte-for-byte. These checks exercise the Qwen4 copy contract on two smaller hybrid models. The Gemma recall trials above were measured before this CPU-only correction.

## Release checks

Two separate CMake Release binary trees used Ninja, GCC 16.2.1, CMake 4.5.2 and the optional fault tests. All eight binary artifacts matched byte for byte. The default build produced the same release library. ELF checks found zero RPATH/RUNPATH entries and zero exported C++ symbols. All 34 baseline C functions remain. The sole added export is `fovea_kv_swa_info`, bringing the total to **35**. Compiled C11 probes matched every field offset, size and alignment for the nine original structs and the v2.0 architecture-info struct. The ABI version remains 1. Source and binary checks found no runtime assertions or abort calls in the driver, no setrlimit references and no embedded workstation paths.

| Artifact | SHA-256 |
| --- | --- |
| `libfovea_kv.so` | `c567e235b14dca098b1dddafa7f69c79fe93ae50a540a1ee444a9a94b88ee7b4` |
| `libfovea_fault_core.a` | `f598dcff5d19e485933d90c86e61fdabcdc32df894cd190ee9c521271289a61d` |
| `fovea-kv-daemon` | `011ec24d9db49317329cbd2de2688a79feda3e2f226a02d43c4fffdb94aad65b` |
| `fovea-calibrate` | `1cc85fbb583da6de41aa8d7089f4148331eff9812786359b2aff95ae20200700` |
| `fovea_kv_selftest` | `4a61058f85168ea6d5f2697ec091a1a83c71017efbe3dfb65177df0fd600058f` |
| `fovea_kv_rollback_test` | `1d50900230a3caaaa96fc15061a72155ec575738d43fcb28f5abcbdd4382d19f` |
| `hybrid_test` | `4c44870a0f17ed48cec92527c2898cfde980ae6cbdf4939282b4781954de92f8` |
| `fovea_profile_test` | `48a3207f7d618c78f0c33ce216d153edffeda2dbc3e45038c5268f871e7feb71` |

| Suite | Result |
| --- | --- |
| C++ self-test and injected rollback | 12/12 and 12/12 |
| ASan + UBSan rollback, leak detection enabled | 12/12 |
| Architecture integration | Qwen3.5, Dory and Gemma passed |
| CTest with hybrid model configured | 2/2 (guarded hybrid and profile) |
| Python | Direct and daemon smoke passed, 5/5 unittest cases passed |
| Rust | 3/3 offline with warnings denied, external Gemma consumer passed |
| Unchanged anamnesis-v2 v1.5.0 | 86/86, including Dory against its public-ABI backend and the precomputed score replay |
| Unchanged fovea-os v1.0.1 | 29/29 |

CPU runs used a process namespace without NVIDIA devices. Downstream tests used exported copies of the pinned source trees. Optional dense, MaxSim, legacy JEPA, profile and replay fixtures were enabled. No release artifacts were pushed.
