# Benchmarks on the Radeon 880M (Vivobook S14)

Ryzen AI 9 365, Radeon 880M (gfx1150, 12 CUs), 30.5 GiB LPDDR5X-7500, kernel 7.3, Mesa RADV.
**Power profile: "balanced"** for every run in this file (`/sys/firmware/acpi/platform_profile`,
checked before each session); compare only numbers taken in the same profile. Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, drafter `DFlash2-Q8_0`.
Outputs are in `build/iterate/<label>.txt` (not committed). Run-to-run noise is a few percent.

Common setup (fish):

```fish
set -x CITRON_ANY_GPU 1
set dest /path/to/models
set model $dest/Qwen4-GSQ/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
set draft $dest/DFlash/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
```

| Label | Command |
|---|---|
| ord | `bin/citron-bench ordinary --model $model --prompt examples/summary-prompt.txt --context-size 32768 --temperature 0 --limit 256 --profile decode` |
| dflash | `bin/citron-bench dflash --model $model --draft $draft --prompt examples/summary-prompt.txt --context-size 32768 --temperature 0 --limit 512` |
| code | `bin/citron-bench ordinary --model $model --prompt code.prompt --context-size 32768 --temperature 0 --limit 256` (a 53-token chat prompt asking for a Ruby HTTP request parser with minitest tests) |
| rfc | `bin/citron-bench ordinary --model $model --prompt rfc.prompt --context-size 65536 --temperature 0 --limit 32` (`ruby examples/rfc-summary-prompt rfc9113.txt`, 49,299 tokens) |

## 2026-12-13 — goal 0: per-group GPU jobs, prefill pacer, device-loss recovery

Before: `8ef7c95` (APU port), `CITRON_MAX_PREFILL_BATCH=256`. After: `31e6533`.

| Test | Before (8ef7c95) | After (31e6533) | Output |
|---|---|---|---|
| ord decode (cap 256) | 31.16 tok/s | 30.99 tok/s | identical |
| dflash, confidence 0.35 (cap 256) | 54.13 tok/s, 4.13 tokens/round | 52.79 tok/s, 4.13 tokens/round | identical |
| code decode (cap 256) | 30.73 tok/s | 30.54 tok/s | identical |
| rfc prefill, cap 256 | 257.0 tok/s (192/192 batches of 256) | — | — |
| rfc prefill, cap 512 (no pacer yet, `df07bfb`) | — | 326.7 tok/s | identical |
| rfc prefill, cap 512 (pacer) | — | 308.8 tok/s (2×256, 95×512) | identical |
| rfc prefill, **no cap** (CLI, `2b17458`) | resets the GPU (batch 4096, one ~11 s job) | **393.3 tok/s** (2×256, 23×2048, tails) | identical |
| rfc via server, **no cap**, 65K context, drafter loaded | resets the GPU | **424.1 tok/s** prefill | same text as the reset test |
| GPU memory (GTT used), server above | — | 16.12 GiB total | |

Decode and DFlash2 differences are within noise: their submission path is unchanged (one
`vkQueueSubmit` per step), and the short prompts only use 32-token batches.

Per-submission wall times for the RFC prompt (whole batch, all groups):

| Width | Groups (largest, layers) | Whole batch | Slowest job, estimated |
|---|---|---|---|
| 256 | 5 (8) | 0.62–0.78 s | 0.16 s |
| 512 | 5 (8) | 0.97–1.25 s | 0.25 s |
| 2048 | 12 (4) | 4.3–5.1 s | ~0.5 s |

Recovery tests:
- Simulated (`CITRON_DEBUG_LOSE_DEVICE=2`, server, 2.5K-token prompt): loss logged, rebuild 14.6 s,
  retry answered, `/health` 200 with `device_losses: 1`, GTT unchanged (15.28 GiB) after the next request.
- Real (`CITRON_DEBUG_LOSE_DEVICE=real`, server, no cap, RFC prompt): kernel `ring gfx_0.0.0 timeout`
  and ring reset at 20:11:40; Citron got `Vulkan returned -4`, rebuilt in 14.1 s, retried and answered
  (3 min 44 s in all); `/health` 200, `device_losses: 1`; the process stayed up.

## 2026-12-13 — goal 0b: DFlash2 governor (sampled decoding)

Before: `6d4509e`. After: `a6da2d4`. Power profile: balanced.

Server as launched by `llm` (context 32768, `--cache-ram 2048 --cache-sessions 2`,
`CITRON_DFLASH2_CONFIDENCE=0.25`, no prefill cap), on port 8090, driven by a client that sends chat
requests with `enable_thinking: false` and reads `timings.predicted_per_second`:
- prose: three ~500-word writing prompts, temperature 1.0, `max_tokens` 700, seeds 1000×round+i,
  two rounds (6 requests);
- math: one step-by-step train problem, temperature 0, `max_tokens` 1500.

| Server | Prose, temperature 1.0 | Math, temperature 0 |
|---|---|---|
| no drafter | 30.04 tok/s | 32.12 tok/s |
| drafter, before (always drafts) | 21.67 tok/s | 66.93 tok/s |
| drafter, governor, probe every 12 segments | 28.51 tok/s | 66.69 tok/s |
| drafter, governor, probes back off 12→24→48 (committed) | **29.28 tok/s** (second round alone 29.6 vs 30.0 without drafter) | **68.15 tok/s** |

The prose total includes the one drafting segment a fresh server always starts with and its probes.
In plain mode the governor measured 29.9–30.2 tok/s, so the per-token drafter injection costs little;
the remaining ~1% is probing. Per-request spread is ±2%.

Greedy path unchanged: `bin/citron-bench dflash` (summary prompt, temperature 0) output matches the
baseline, 53.74 tok/s (baseline 54.13), 45 rounds, 4.133 tokens/round.
