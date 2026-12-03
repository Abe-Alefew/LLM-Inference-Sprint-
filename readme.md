# LLM Inference Sprint 2026 — High-Throughput Serving on 2× T4 GPUs

Optimizing [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/OpenVINO/Qwen2.5-1.5B-Instruct-int8-ov/blob/main/config.json) from a **29.4 tok/s** single-request Hugging Face baseline to **627.1 tok/s (`20.90×`, exact FP16)** and **768.0 tok/s (`25.60×`, AWQ Int4)** on Kaggle **2× NVIDIA Tesla T4 (16 GB)** while meeting strict latency (`p99 TTFT <= 1.5 s`) and accuracy guardrails.

## 1. Problem Statement

A support chatbot running `Qwen/Qwen2.5-1.5B-Instruct` via plain Hugging Face `generate()` handles one request at a time behind a global lock—no batching, no KV-cache paging, and no prefix reuse across requests. Every incoming request recomputes a shared **1,436-token system prompt** from scratch, yielding **29.4 tok/s** (`0.449 req/s`).

### Workload & Hardware Constraints
* **Workload (`workload.jsonl`):** 300 streaming chat requests at **`concurrency = 32`**, shared **1,436-token** system prompt, median **15-token** user turn (max 561), max prompt + output **2,445 tokens** (sized to `--max-model-len 2816`).
* **Evaluation:** 50 labeled DEV math questions (`dev.csv`, baseline `dev_acc = 0.48`) and 200 hidden test math questions (`test.csv`).
* **Hardware:** **2× NVIDIA Tesla T4** ([NVIDIA T4 Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf), [Product Page](https://www.nvidia.com/en-us/data-center/tesla-t4/)) — 16 GB GDDR6 each, **300–320 GB/s** memory bandwidth, **65 TFLOPS** FP16 Tensor Cores, PCIe Gen3 ×16 (no NVLink), Turing compute capability 7.5 (**no BF16, no FP8, no FlashAttention-2**).
* **Scoring & Hard Gates:**
  * `Score = output_tok_s ÷ 30.0` (Pass `>= 5×`, Good `>= 10×`, Excellent `>= 20×`).
  * **Score drops to `0`** if `ttft_p99_s > 1.5 s` **or** hidden test accuracy falls more than `0.04` below the FP16 baseline.
  * Integrity: `bench.py`, `workload.jsonl`, temperature `0`, and test prompts remain unmodified.

---

## 2. Solution Overview

We replaced Hugging Face `generate()` with pinned **`vllm==0.34.0`** (continuous batching, PagedAttention, `TRITON_ATTN` backend for Turing), tuned memory/scheduler flags one variable at a time, and scaled across both T4 GPUs.

| Submission Option | Serve Command Highlights | Output `tok/s` | Score (`÷ 30`) | `ttft_p99` (`<= 1.5 s`) | `tpot_p50` | Quality Profile |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Default (Exact FP16 `TP=2`)** | `--dtype half --enable-prefix-caching --max-num-batched-tokens 512 --max-num-seqs 32 --tensor-parallel-size 2` | **627.1** | **20.90×** | **1.477 s** (PASS) | `44.7 ms` | **Zero accuracy drift** (exact FP16 weights) |
| **High-Speed (`AWQ DP=2`)** | `Qwen2.5-1.5B-Instruct-AWQ --dtype half --gpu-memory-utilization 0.88 --enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 32 --data-parallel-size 2` | **768.0** | **25.60×** | **1.224 s** (PASS) | `35.2 ms` | `dev_acc = 0.50`; `0.510` exact agreement with FP16 on 200 test questions |

---

## 3. Optimization Ladder & Key Findings

Every experiment changed one lever at a time on the same `bench.py` harness:

| Step | Configuration | `c` | `tok/s` | `ttft_p50` | `ttft_p99` | `tpot_p50` | Peak VRAM | `dev_acc` | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | Baseline (HF `generate()`) | 1 | `29.4` | `0.292 s` | `0.433 s` | `29.5 ms` | `3,576 MiB` | `0.48` | Reference; Python/unbatched overhead (~3.3× below T4 bandwidth roof) |
| **2.1** | vLLM safe T4 (FP16, prefix ON) | 32 | `378.2` | `0.258 s` | `2.185 s` | `74.5 ms` | `12,441 MiB` | `0.48` | **12.9×** jump, 91.7–93.1% prefix hit rate, 309k KV tokens; fails 1.5 s TTFT |
| **2.2** | Prefix caching **OFF** | 32 | `110.5` | `1.209 s` | `16.808 s` | `268.7 ms` | `12,511 MiB` | — | **3.42× slower**; re-prefilling 1.4k tokens explodes `ttft_p99` **7.7×** |
| **2.3a** | `mbt` sweep (`512`–`8192`) | 32 | `359–363` | `0.28 s` | `2.21–2.31 s` | `78 ms` | `~12.4 GiB` | — | Flat because prefix caching shrinks uncached prefill to ~15 tokens |
| **2.3b** | `mbt=512, seqs=32` | 32 | `382.8` | `0.256 s` | `2.216 s` | `73.4 ms` | `12,421 MiB` | — | Matching `--max-num-seqs 32` to `c=32` trims scheduling overhead (+5%) |
| **2.4** | AWQ Int4 (`MarlinLinearKernel`) | 32 | `431.5` | `0.253 s` | `2.314 s` | `67.3 ms` | `12,425 MiB` | `0.50` | **+12.7%** decode speed & **+29%** KV (399k tok); TTFT flat (dequant compute) |
| **2.4** | GPTQ Int4 (`MarlinLinearKernel`) | 32 | `425.8` | `0.248 s` | `2.328 s` | `69.1 ms` | `12,425 MiB` | `0.50` | Similar speed to AWQ, but drifted on hidden 200-q math test (score = 0) |
| **2.5** | Speculative (`ngram` / `0.5B`) | 1 | `92.5 / 59.6` | `0.06 / 0.10 s` | `0.40 / 0.53 s` | `9.7 / 14.6 ms` | `~12.4 GiB` | — | Hurt even at `c=1` vs `99.7 tok/s` ref (low acceptance / oversized 0.5B draft) |
| **2.5** | Speculative (`ngram` / `0.5B`) | 32 | `212.6 / 244.5` | `0.52 / 0.92 s` | `2.44 / 3.88 s` | `143 / 110 ms` | `~13.1 GiB` | — | **−43% to −51%** throughput collapse on compute-busy GPU |
| **2.6a** | **2× T4 FP16 `TP=2`** | 32 | **626.0** | `0.201 s` | **1.436 s** | `44.5 ms` | `25,222 MiB` | — | **20.87×** & breaks `1.5 s` TTFT SLO; 770k KV tokens |
| **2.6b** | **2× T4 FP16 `DP=2`** | 32 | `584.7` | `0.195 s` | `1.457 s` | `43.5 ms` | `24,842 MiB` | `0.46` | **19.49×** & passes SLO; slightly behind FP16 `TP=2` at `mbt=512` |
| **2.7** | Concurrency sweep (`c=1→64`) | 1–64 | `97.5 → 607.7` | — | `0.246 → 4.896 s` | `8.9 → 46.7 ms` | `~25.1 GiB` | — | **Knee at `c=32`** (`606 tok/s, 1.419 s`); `c=64` adds +0.3% tok/s, 3.45× TTFT |

### Top Quantitative Findings
1. **Prefix caching is the single highest-ROI lever on shared-prompt workloads:** Turning it off dropped throughput **3.42×** (`378.2 → 110.5 tok/s`), inflated `ttft_p99` **7.7×** (`2.185 → 16.808 s`), and degraded `tpot_p50` **3.6×** (`74.5 → 268.7 ms`) because redundant 1,436-token prefills starved decode steps.
2. **Single-T4 cannot clear `ttft_p99 <= 1.5 s` at `c=32`:** Even after prefix caching, `--max-num-seqs 32`, and 4-bit AWQ, a single T4 stalled at `ttft_p99 = 2.16–2.31 s`. Scaling to **2× T4** was required to cross the `1.5 s` SLO (`1.22–1.48 s`).
3. **Throughput–latency knee sits cleanly at `c = 32`:** On FP16 `TP=2`, scaling `c=1 → 32` delivers **6.2×** higher throughput (`97.5 → 606.0 tok/s`) within SLO (`1.419 s`). Pushing to `c=64` gains only **+0.3%** throughput (`607.7 tok/s`) while blowing up `ttft_p99` **3.45×** (`4.896 s`).
4. **Hardware math matched reality closely:** Back-of-the-envelope predictions (`3.08 GB` FP16 weights, `28 KiB/tok` KV cache, `97–104 tok/s` batch-1 bandwidth ceiling, `~330–345k` KV tokens) aligned tightly with measured vLLM logs (`97.5–99.7 tok/s` at `c=1`, `309,248` FP16 KV tokens after ~1 GiB CUDA-graph/workspace overhead).

---

## 4. Key Engineering Decisions

* **Why Exact FP16 `TP=2` is the Safe Default (with an AWQ `DP=2` Toggle):**
  * Small math models (1.5B) are fragile under 4-bit quantization. Although both AWQ and GPTQ scored `0.50` on the 50-question DEV set, **GPTQ-Int4 drifted on arithmetic answers in the 200-question test set and scored `0` on the leaderboard**.
  * AWQ Int4 + `DP=2` + `mbt=2048` delivered our fastest verified run (**`768.0 tok/s = 25.60×`**, `ttft_p99 = 1.224 s`), but matched FP16 on `51.0%` of the 200 test questions. Keeping **FP16 `TP=2` (`20.90×`)** as the default eliminates accuracy-gate risk while providing a single boolean (`USE_AWQ = True`) to switch if AWQ clears the leaderboard accuracy check.
* **Why `TP=2` Won in FP16 (`mbt=512`), While `DP=2` Won in AWQ (`mbt=2048`):**
  * Under FP16 with `mbt=512`, `TP=2` unified all 32 requests into one balanced batch and halved per-request prefill latency (`626.0` vs `584.7 tok/s`).
  * Under AWQ with `mbt=2048`, 4-bit weights were already fast enough per GPU that removing PCIe Gen3 all-reduce overhead via `DP=2` (2 independent replicas handling ~16 reqs each) unlocked `768.0 tok/s` and cut `ttft_p99` to `1.224 s`.
* **Why Speculative Decoding Was Rejected:**
  * At `c=1`, `Qwen2.5-0.5B` is one-third the size of `1.5B` (and FP16 vs. AWQ target), so 3 draft passes cost more than they saved (`59.6` vs `99.7 tok/s`); n-gram matching only achieved `3–5%` acceptance on chat/math. At `c=32`, the GPU is already compute-saturated, cutting throughput by 43–51%.
* **Operational Hygiene on Shared Kaggle GPUs:**
  * Case-sensitive `pkill -f vllm` missed uppercase `VLLM::EngineCore` worker processes, leaving zombie VRAM allocations that caused OOMs across consecutive runs. Every multi-GPU and submission cell now runs `!pkill -9 -i -f "vllm" || true` before server startup.

---

## 5. Production Scaling (70B at 100× Traffic) & Incident Response

The notebook also documents two production-readiness designs grounded in our benchmark measurements:

* **70B Scaling Memo ([`Llama-3.1-70B-Instruct`](https://huggingface.co/nvidia/Llama-3.1-Nemotron-70B-Instruct-HF/blob/main/config.json) on [NVIDIA H100 80 GB SXM](https://getdeploying.com/gpus/nvidia-h100-vs-nvidia-t4g)):**
  * **Per-replica design:** **2× H100 80 GB SXM (`TP=2` over 900 GB/s NVLink)** with **FP8 weights (`70.6 GB`) + FP8 KV cache (`160 KiB/tok`)**, leaving `~60 GB` for KV (~136 full-context sequences worst-case, **750–1,200+** with prefix caching).
  * **Fleet sizing for 100× traffic (`~40,000–60,000 tok/s`):** Bandwidth-scaled to `~400 tok/s` per 2× H100 replica → **125 base / 150 provisioned replicas (300 H100 GPUs)** with 20% headroom, costing **`~$5.40–$7.70 / 1M output tokens`** at `$3.81–$3.94 /GPU/hr` on-demand.
  * **Architecture & alerts:** Prefix-aware L7 routing, autoscaling on KV usage (`>75%`) and waiting queue depth (`>8`), and paging alerts on `ttft_p99 > 1.4 s`, `kv_cache_usage_perc > 90%`, `num_preemptions_total > 5/min`, and `prefix_cache_hit_rate < 60%`.
* **Incident Drill (`p99 TTFT` Tripled After Deploy, GPU Utilization Looks Normal):**
  * **Root cause pattern:** GPU utilization stays 90%+ during wasted work—most commonly **prefix-cache busting** (dynamic timestamp/ID injected into the system prompt or prefix-unaware routing), scheduler head-of-line blocking, or silent KV preemptions.
  * **Playbook:** Check `vllm:prefix_cache_hit_rate`, `vllm:time_in_queue_seconds` vs. `vllm:request_prefill_time_seconds`, and `vllm:num_preemptions_total` in the first 5 minutes → roll back the deploy / shed excess load (`429`) → enforce CI canary latency + prefix-hit-rate gates.

---

## 6. How to Reproduce (Kaggle)

1. Upload `llm-inference-sprint-2026-final.ipynb` to Kaggle with **Accelerator → GPU T4 ×2** and **Internet → On**.
2. Attach dataset `natnaelyohanes/llm-inference-sprint-2026-data`.
3. In **Section 3**, leave `USE_AWQ = False` for guaranteed-accuracy FP16 `TP=2` (`20.90×`) or set `USE_AWQ = True` for AWQ `DP=2` (`25.60×`).
4. Click **Save & Run All** to execute Sections 0–3 end-to-end and generate `submission.csv`.
