# Qwen3.8-Flash-Next IQ3_XXS: RTX 3090, RTX 4090 and one MI100

MI100: one AMD Instinct MI100 (gfx908, 32 GB, PCIe 3.0, power cap 290 W), Xeon Silver 4210, ROCm 7.2, branch
`mi100-opt`, engine settings in `engine-iq3xxs.sh` (opt-in environment variables), server config in
`strata-mi100-iq3xxs.json`. Measured 2026-11-28. Numbers from different methods are not comparable with each other:
compare only within one table.

## 1. strata-bench (the harness of the 3090 results)

| Card | Prompt 1k | Prompt 4k | Prompt 32k | Decode 1k | Decode 4k | Decode 32k |
|---|---|---|---|---|---|---|
| RTX 3090 (`2026-09-29-rtx3090-epyc-milan`) | 870 | 1772 | 2160 | 93.0 | 89.2 | 90.6 |
| MI100, run 1 (5 reps, medians) | 1096 | 1886 | 2220 | 96.9 | 97.8 | 91.8 |
| MI100, run 2 (5 reps, medians) | 1107 | 1868 | 2210 | 103.3 | 99.4 | 98.2 |

## 2. Code sweep of the 2026-10-04 RTX 4090 report (reconstructed)

The 4090 report's `benchmark.py` is no longer in the repository; `bench4090.py` rebuilds it from the published method
(synthetic repeated code text, temperature 0, reasoning off, 256-token cap, 3 runs, engine timings). The filler text
is ours, so the drafts are accepted at another rate (MI100 83 %, 4090 73 %). Raw: `b4090-a.json`.

| Card | Prompt 4k | Prompt 32k | Decode 4k | Decode 32k | Decode, generation only |
|---|---|---|---|---|---|
| RTX 4090 (`2026-10-04-community-rtx4090-iq3xxs-200k-code`, engine 0.1.39) | 1966 | 2974 | 123.6 | 134.9 | 135.8 |
| MI100 | 1847 | 2240 | 110.4 | 112.5 | 116.2 |

## 3. standard-v1 (`strata bench run`)

| Card | Prompt 4k | Prompt 16k | Decode short | Decode 4k | Decode 16k | Sanity |
|---|---|---|---|---|---|---|
| RTX 4090 (PR #5227, engine 0.1.56, Windows, DFlash2 drafter) | 2868 | 4906 | 164.2 | 134.8 | 153.6 | - |
| MI100 (MTP drafter, `standard-v1/`) | 1924 | 2210 | 92.5 | 86.9 | 81.5 | 12/12 |

The RTX 3090 has no standard-v1 run.

## What limits the MI100

- Decode: a verify window costs ~17 ms at one token (about 1545 kernels; launch and latency bound) plus ~3.7 ms a
  token. The 4090 runs a window in ~16 ms.
- Prompt: at 16k, expert GEMMs take 32 % of the time (int8 MFMA with per-32 float scaling, bound by vector ALU),
  attention 20 %, and refilling lent cache slots over PCIe 3.0 8 %.
- The DFlash2 drafter was slower than the MTP on the MI100 (standard-v1 decode 78 / 71 / 71, 1.6-1.9 tokens a window).
- `kernel.numa_balancing=1` made the GPU driver stop the engine's queues for 50-740 ms; the engine now sets the
  local memory policy that avoids it by itself on the MI100 (`engine-iq3xxs.sh` still shows the earlier `localalloc` wrapper).

Setup on an MI100: [docs/AMD_HIP.md](../../AMD_HIP.md#instinct-mi100-gfx908-this-fork). The MI100 switches are on by
default only on gfx908 (the engine's arch defaults); other cards keep their defaults, but this was not checked byte for byte.
Not built or tested: the CUDA, SYCL and Metal backends.
