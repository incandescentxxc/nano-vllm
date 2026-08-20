# GPU Benchmarking Report: TinyLlama-1.1B on RunPod

## Motivation

nano-vllm had only ever been run and tested on CPU. The goal here was to actually
measure GPU speedup and compare nano-vllm's two backends (PagedAttention vs the
legacy per-sequence KV cache) against a HuggingFace `transformers` baseline, using
a real cloud GPU instance.

## Setup

- **Provider:** RunPod, on-demand Community Cloud pod
- **GPU:** NVIDIA RTX 2000 Ada Generation, 16GB VRAM
- **Image:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (CUDA 12.8, torch 2.8.0 preinstalled)
- **Model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Benchmark harness:** the repo's existing `benchmarks/run_benchmark.sh` /
  `benchmarks/benchmark_comparison.py`, run in `--quick` mode (batch sizes 1 and 4,
  max_tokens 20 and 50, short/medium prompts), comparing three backends:
  - `huggingface` — vanilla `transformers.AutoModelForCausalLM.generate()`, a
    separate, independently-implemented code path unrelated to nano-vllm's engine
  - `nano_vllm_paged` — nano-vllm's `LLMEngine` with PagedAttention
  - `nano_vllm_legacy` — nano-vllm's `LLMEngine` with the simpler per-sequence
    KV cache (no block-based paging)

CPU numbers were collected the same way, on a local Mac laptop (CPU-only, fp32),
for the CPU-vs-GPU comparison.

## Bugs found while getting the GPU run working

The very first GPU run (`--device cuda --dtype float16`) crashed immediately.
Chasing that down surfaced two real, previously-latent bugs, both fixed in
[upstream PR #3](https://github.com/ovshake/nano-vllm/pull/3):

1. **Hardcoded `float32` attention mask dtype** (`nano_vllm/model/llama.py`) —
   `scaled_dot_product_attention` requires the additive mask's dtype to match the
   query's dtype. The mask was always built as `float32`, which happened to match
   on CPU (CPU runs default to fp32) but crashed the instant the model ran in fp16
   on GPU. Fixed by deriving the mask dtype from the model's actual weight dtype.

2. **Off-by-one in legacy batched decode KV gather** — `cache.seq_len` isn't
   committed until `end_forward()` runs after all layers, so mid-forward it still
   reflects the *pre-update* length. `_update_and_gather_kv_caches` used that stale
   length directly, silently dropping the just-written token and causing a shape
   mismatch against the (correctly-sized) attention mask. This bug was masked by
   bug #1 crashing first, and only surfaced once #1 was fixed.

Neither bug is GPU-specific in principle, but neither had ever been exercised by
CPU-only testing in a way that triggered a visible failure — see PR #3 for the
full writeup of why.

## Result 1: CPU vs GPU

Average throughput across the quick-mode sweep, TinyLlama-1.1B:

| Backend | CPU (fp32) | GPU (fp16) | Speedup |
|---|---|---|---|
| HuggingFace (naive) | 29.5 tok/s | 117.6 tok/s | 4.0x |
| nano-vllm (legacy) | 18.2 tok/s | 70.3 tok/s | 3.9x |
| nano-vllm (paged, pre-vectorization) | 17.8 tok/s | 25.4 tok/s | 1.4x |

GPU gave the expected ~4x speedup for HuggingFace and nano-vllm's legacy backend.
PagedAttention barely benefited — investigated next.

## Result 2: why HuggingFace beats nano-vllm outright

This is expected and not a bug. HF's `generate()` is a completely separate,
years-optimized code path (its own `DynamicCache`, its own attention dispatch) —
it never touches nano-vllm's `LLMEngine`. nano-vllm's backends do genuinely more
per-step work (explicit dense mask construction, block-table bookkeeping,
scheduler overhead) in service of continuous-batching/serving semantics that HF's
simple single-batch `generate()` doesn't need to pay for. Matching HF's raw speed
was never the goal here — the bugs worth fixing were nano-vllm being *needlessly*
slow relative to itself (GPU vs CPU, paged vs legacy), not the gap to HF.

## Result 3: why PagedAttention was slower than legacy on GPU

Root cause: `paged_attention()` and `write_to_paged_cache()`
(`nano_vllm/attention/paged_attention.py`) gathered/wrote KV cache data with a
**per-token, per-sequence Python `for` loop** — up to `batch_size x context_len`
individual tiny tensor-slice operations per call, times 22 layers, every decode
step. Each slice op is a separate CUDA kernel launch; GPU kernel launches carry
fixed dispatch overhead that doesn't shrink with data size, so this loop punished
GPU disproportionately harder than CPU.

Isolated profiling (batch=4, context_len=50, simulating 22 layers x 20 decode
steps) confirmed this directly:

| | Loop-based | Vectorized | Speedup |
|---|---|---|---|
| GPU (RTX 2000 Ada) | 9.68 ms/call | 0.17 ms/call | **55.5x** |
| CPU (reference) | 0.71 ms/call | 0.07 ms/call | 11.0x |

Replacing both loops with vectorized advanced-indexing gathers/writes is
[fork PR #1](https://github.com/ovshake/nano-vllm/pull/1) (opened against this
fork only, not upstream, since it's a performance change on top of the bug-fix
branch rather than a correctness fix).

### End-to-end effect of the vectorization

| Backend | Before | After | Change |
|---|---|---|---|
| nano-vllm (paged) avg tok/s | 25.4 | 48.1 | 1.9x |
| vs HuggingFace | 0.22x | 0.41x | gap halved |

## Result 4: paged vs legacy, head to head (post-vectorization)

Full per-config breakdown from the GPU run, RTX 2000 Ada, fp16:

**Throughput (tokens/sec):**

| batch | max_tokens | prompt | paged | legacy | legacy/paged |
|---|---|---|---|---|---|
| 1 | 20 | short | 38.0 | 53.2 | 1.40x |
| 1 | 20 | medium | 34.9 | 51.1 | 1.46x |
| 1 | 50 | short | 38.1 | 54.0 | 1.42x |
| 1 | 50 | medium | 34.9 | 51.2 | 1.47x |
| 4 | 20 | short | 82.5 | 114.9 | 1.39x |
| 4 | 20 | medium | 35.9 | 52.4 | 1.46x |
| 4 | 50 | short | 87.2 | 123.0 | 1.41x |
| 4 | 50 | medium | 33.3 | 52.1 | 1.56x |

Legacy is consistently **~1.4–1.5x faster** than paged, across every config —
a steady gap, not a batch-size or length artifact.

**Peak GPU memory (MB):**

| batch | max_tokens | prompt | paged | legacy | legacy/paged |
|---|---|---|---|---|---|
| 1 | 20 | short | 4395.9 | 6727.1 | 1.53x |
| 1 | 50 | medium | 4396.3 | 7387.5 | 1.68x |
| 4 | 20 | short | 4396.2 | 8267.4 | 1.88x |
| 4 | 50 | medium | 4396.3 | 10907.5 | 2.48x |

This is the interesting inversion: paged's memory is **flat (~4.4GB) regardless of
batch size or generation length** — it pre-allocates a fixed block pool (512
blocks x 16 tokens = 8192 token slots) once at startup. Legacy's memory **grows
with both batch size and tokens generated** (6.7GB to 10.9GB across these runs),
since each sequence owns its own dynamically-sized KV tensor.

### Takeaway

At this scale (TinyLlama-1.1B, batch <= 4, context <= ~100 tokens), legacy wins on
raw throughput, and paged wins decisively on memory scaling — which is exactly the
tradeoff PagedAttention is designed to make. The throughput gap likely wouldn't
matter in practice once batch size or context length grows large enough that
legacy's linear memory growth becomes the actual bottleneck (or OOMs), while
paged's stays flat.

## Open question / next step

Push the benchmark to larger batch sizes and longer contexts to find the
crossover point — where legacy either runs out of memory or its throughput
advantage disappears because paged can sustain a larger batch that legacy
can't fit in the same VRAM budget.
