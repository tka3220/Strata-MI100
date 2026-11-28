#!/bin/bash
# MI100 (0000:14:00.0) only, IQ3_XXS; the quant-independent opt-ins (Q20X/Q20H are Q2_0-only).
export HIP_VISIBLE_DEVICES=0
export STRATA_MMVX=1 STRATA_FUSE_WAIT=1 STRATA_GR_X=1 STRATA_EXP_FALLBACK=0 STRATA_EXP_LDS_DOWN20=0 STRATA_DEQUANT_WIDE=1
# decode (2026-11-27): MMVX_FMT=15 adds the Q6_K MMVX kernel (output-changing, KL mean 3.6e-4 vs exact, same as MMVX), LDS_NTMAX=2 exact
export STRATA_MMVX_FMT=15 STRATA_LDS_NTMAX=2
# decode (2026-11-27 b): MMVX_RETUNE=1 (Q4_K/Q5_K lane table after the scratch-spill fix) and IQ3S_X=1 (IQ3_S dense GEMV, LDS grid): both output-changing, KL mean 4.3e-4 vs exact
export STRATA_MMVX_RETUNE=1 STRATA_IQ3S_X=1
# decode (2026-11-27 c): GR_X2=1 + GX2_HEAP=1 (HC down/up kernels, activations in registers) and MMVX_Q6R=1 (Q6_K K=6144 GEMV, rolled row loop): output-changing, KL mean 3.9e-4 vs exact; T4 window 32.85 -> 32.54 ms (3 runs each)
export STRATA_GR_X2=1 STRATA_GX2_HEAP=1 STRATA_MMVX_Q6R=1
# decode (2026-11-27 d): NO_PCIE_PASS=1: no PCIe expert share (every miss is a CPU row) and the PCIe pass left out of the verify graph (7 launches a layer). run-iq long.tok 256: 85.3 -> 91.5 tok/s, T4 window 32.55 -> 31.5 ms; KL mean 3.6e-4 vs exact
export STRATA_NO_PCIE_PASS=1
# decode (2026-11-27 e): DOWN_L10=1 / DOWN_L20=1: expert down rows (Q2_0 / IQ4_NL, n_ff 640) with ten / twenty lanes a row (iq_kernels.cu): 49.6 -> 27.3 / 46.7 -> 40.0 us a T4 layer; T4 window 31.97 -> 30.61 ms (3 runs each, 256K --kv-grow); KL mean 3.9e-4 vs exact
export STRATA_DOWN_L10=1 STRATA_DOWN_L20=1
# decode (2026-11-27 f): DRAFT_PICK=1 / VERIFY_PICK=1: the argmax (+ the draft top probability) over 128 blocks a row in one launch (verify_kernels.cu pick_rows), mtp_select over many blocks: draft step 110 -> 16 us, verify pick 115 -> ~13 us; same picks (md5 unchanged), mtp 2.57 -> 2.29 ms/round
export STRATA_DRAFT_PICK=1 STRATA_VERIFY_PICK=1
# prefill (MI100, 2026-11-26): exact I8_TILE8=0 GDN_PP=1 I8_SB=1; ATTN_MFMA=1 changes bits (KL checked, same class as MMVX)
export STRATA_I8_TILE8=0 STRATA_GDN_PP=1 STRATA_I8_SB=1 STRATA_ATTN_MFMA=1
# every chunk stages only its routed experts, and each layer's likely ones are copied ahead under its attention half
# (STRATA_PF_PREFETCH, new 2026-11-27; exact: 1.1K +14%, 2K +15%, 4K +16%, 6K +11%, 32K in one chunk +3.5%)
export STRATA_PREFILL_STREAM_MIN=65536 STRATA_PF_PREFETCH=448
# exact: the batched-load merge (+0.7% at 4K).  SELECT_SIMT=1: the FP32 tiled block scorer (32K -3% time; another summation
# order: first-token KL 0.0016 at 32K, as ATTN_MFMA's 0.0012; at 4K every block is selected, so the same output)
export STRATA_ATTN_MERGE_V2=1 STRATA_SELECT_SIMT=1
# serve (2026-11-28): PARK_ASYNC=1 + PARK_NOFILL=1 (the conversation cache parks off the request's path), ADAPT_PROMPT_W=300
# (the prompt's routing seeds the VRAM tier: 32K CPU experts 0.86 -> 0.46 a layer), TOPK_WIDE_SCAN=1 (exact, 84 -> 51 us a
# call at 32K), TOPK_REG_MIN_BLOCKS=0 (exact), GDN_AB_LDS=1 (exact, GDN a/b 1.17 -> 0.92 ms a window)
export STRATA_PARK_ASYNC=1 STRATA_PARK_NOFILL=1 STRATA_ADAPT_PROMPT_W=300 STRATA_TOPK_WIDE_SCAN=1 STRATA_TOPK_REG_MIN_BLOCKS=0 STRATA_GDN_AB_LDS=1 STRATA_ROUTE_FAST=1   # router arg-max by DPP (exact, T4 -0.2..0.4 ms)
# tools/localalloc: a local-allocation memory policy without MPOL_F_MOF, so kernel.numa_balancing leaves this process alone.
# Its PTE scans invalidated the GPU driver's userptr ranges and the KFD stopped the GPU queues 50-740 ms at a time
# (/sys/class/kfd/kfd/proc/PID/stats_*/evicted_ms +1530 ms over three 32K requests; with the wrapper +0).  Same pages, same output.
exec ~/mi100-work/tools/localalloc ~/Strata-mi100/build-908/strata "$@"
