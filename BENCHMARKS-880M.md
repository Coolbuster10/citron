# Benchmarks on the Radeon 880M (Vivobook S14)

Ryzen AI 9 365, Radeon 880M (gfx1150, 12 CUs), 30.5 GiB LPDDR5X-7500, kernel 7.3 (7.4 from 2026-12-22), Mesa RADV.
**Power profile: "balanced"** for every run in this file unless a section says otherwise (`/sys/firmware/acpi/platform_profile`).
Since 2026-12-14 `bin/citron-bench` and `diagnostics/sweep-tuning` write the profile as the first line of
each run and refuse to run in any other profile (`lib/citron/power_profile.rb`); `diagnostics/check-880m`
(outputs only) states it without requiring it. Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, drafter `DFlash2-Q8_0`.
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

## 2026-12-13 — goal 1: images (vision)

Before: `c6cb911`. After: `7d03743`. Power profile: balanced. Projector:
`Qwen4-GSQ/mmproj-Qwen4-35B-A3B-BF16.gguf` (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, 902,822,048 bytes,
SHA-256 `93d26db1…d69a`). Encoder on the CPU (10 threads).

Text-only, CLI benchmarks as in the first section (labels `rope-*`), outputs **identical** to the baseline:

| Test | Before | After |
|---|---|---|
| ord decode | 31.16 tok/s | 32.06 tok/s |
| dflash | 54.13 tok/s | 53.31 tok/s |
| code decode | 30.73 tok/s | 31.01 tok/s |
| rfc prefill, no cap | see note | 296–303 tok/s |

Prefill wall time is dominated by host-side noise here: on a 10K-token RFC slice the same build measured
276–421 tok/s across runs, while GPU time per 768-token batch stayed 1.6–1.7 s on both `c6cb911` and
`7d03743` (A/B, alternating builds). The n-gram table is read from the ntfs-3g partition and its page cache
state varies between runs. Compare prefill only with GPU timestamps (`CITRON_PROFILE_PROMPT=1`).

Server as `llm` runs it (32K context, drafter) plus `--mmproj`, `test-1.jpeg` (640×488, a newspaper page):

| | |
|---|---|
| image | 300 rows (20×15 grid), 20 text positions; prompt 342 tokens, same as llama.cpp |
| encoder load / encode | 0.46 s / 1.26–1.32 s (CPU) |
| GPU memory (GTT), 32K context | 15.95 GiB text-only, 15.95 GiB after images: **+0** |
| server process memory (RSS) | 0.32 GiB text-only → 1.37 GiB after the first image (encoder +865 MiB) → 1.51 GiB |

Agreement with llama.cpp (`~/llama.cpp/current` `cbd157412`, llama-server with the same projector, CPU
encoder, the same rendered prompt), teacher-forced over llama.cpp's greedy answer, per position:

| Prompt | Top-1 agreement | Mean total variation (llama top-10) |
|---|---|---|
| text-only t1 (sky) | 60/64 | 0.081 |
| text-only t2 (newspaper description) | 61/64 | 0.088 |
| image Q0 (headline and date), IMROPE | **62/64** | **0.042** |
| image Q0, control: text positions | 61/64 | 0.046 |
| image Q1 (photograph), IMROPE | **43/46** | **0.076** |
| image Q1, control: text positions | 42/46 | 0.095 |

Image prompts agree with llama.cpp as well as text prompts do. llama.cpp's own first token for Q0 depends
on where its encoder runs ("The" 0.81 on the GPU, "Based" 0.57 on the CPU); Citron gives "Based" 0.79.

Answers (Q0: "What is the main headline of this newspaper, and what date is printed on it?"):
- base: "MEN WALK ON MOON" … Monday, July 20 (llama.cpp gives July 20 as well; the paper says 21)
- Swift: "MEN WALK ON MOON" … Monday, July 21, 1969
- SC117: "MEN WALK ON MOON" … Monday, July 21

## 2026-12-13 — goal 2: several models, one resident

Commit `04ed08f`. Power profile: balanced. `bin/citron --listen 127.0.0.1:8090 --config examples/models.json
--cache-ram 2048 --cache-sessions 2`, `CITRON_ANY_GPU=1 CITRON_DFLASH2_CONFIDENCE=0.25`.

| Step | Time | GTT after |
|---|---|---|
| start (nothing loaded) | — | 0.87 GiB |
| first request, load `qwen4` | 10.1 s (10.4, 12.4 in later runs) | 15.93 GiB |
| swap `qwen4` → `qwen4-swift` | 17.8 s (16.1 s later) | 15.67 GiB |
| swap `qwen4-swift` → `qwen4-sc117` (image request; encoder +0.66 s load, 1.28 s encode) | 16.7 s | 15.95 GiB |
| swap `qwen4-sc117` → `qwen4` (by alias `qwen4-base`) | 14.8 s (10.5 s later) | 15.95 GiB |
| idle unload after 1 minute (test config) | at 81 s idle | 0.88 GiB |

Swap time is mostly reading ~13.5 GiB of weights (page cache permitting) and rebuilding the graph.

Same request (step-by-step math, temperature 0, 990 tokens) in single `--model` mode and as `qwen4` in config
mode: identical answers, 64.7 and 65.5 tok/s.

DFlash2 governor per model: after `qwen4` turned drafting off (drafting 18.2 vs plain 29.1 tok/s for sampled
prose), a swap to `qwen4-swift` and back resumed `qwen4` in plain mode without re-measuring (28.7 tok/s).

## 2026-12-13 — goal 3, steps 0–1: n-gram reads and prefetch

Power profile: balanced. Prompt: `ruby examples/rfc-summary-prompt` on the first 190,000 bytes of RFC 9110
(45,117 tokens), `bin/citron --raw-prompt --context-size 65536 --temperature 0`, no prefill cap. Host time
measured with a probe around `Qwen4Embedding#write_inputs` and its row gathers.

Drive cost: on ntfs-3g every run reads the n-gram rows cold (FUSE drops a file's page cache when a process
opens it, so a second run is no faster; `posix_fadvise(DONTNEED)` changes nothing). Before prefetch, prefill
spent 42–65 s of 155–167 s waiting for n-gram rows (~30 µs per row, ~720K rows); the GPU's own time was
102–105 s (≈ 430–440 tok/s if inputs were free). Hashing and the token-embedding gather cost <1 s.

Prefetch (`ba31747`), alternating runs, identical output:

| Run | Prefill | Waiting for n-gram rows |
|---|---|---|
| off | 280.7 tok/s | 57.2 s |
| on | 366.4 tok/s | 0.1 s |
| off | 307.7 tok/s | 42.4 s |
| on | 378.7 tok/s | 15.1 s |

Drafter per round (summary prompt, temperature 0, one profiled round, `--profile draft`): layers 0–2 0.85 ms each
(~61 GB/s), layers 3–4 1.51 and 1.74 ms, vocabulary projection 4.44 ms (398 MiB shared head, ~94 GB/s: at the
ceiling), candidate selection 0.16 ms; 10.4 ms in all. Verification is 67 ms per round.

Decode per token (`--profile decode`, summary prompt): dense weights 1825 MiB in 25.9 ms (~74 GB/s), routed
experts 361 MiB in 6.4 ms (~59 GB/s); 30.9 tok/s.

## 2026-12-13 — goal 3, step 2: decode and verification kernels

Power profile: balanced. `diagnostics/sweep-tuning` (commits `e89e71a`, and the verify_lanes commit), summary
prompt, temperature 0, compared with the baseline outputs (`build/iterate/base-ord.txt`, `base-dflash.txt`).

Decode (`--profile decode`, projection = dense weights, 1825 MiB per token):

| CITRON_TUNE | projection per token | output |
|---|---|---|
| default (wave32, 32 lanes per row) | 24.3–24.6 ms (~79 GB/s) | same |
| matvec_wave=64,matvec_lanes=32 | 24.3 ms | same |
| matvec_wave=64,matvec_lanes=64 | 23.4 ms (−4%) | different |
| 8 or 16 lanes | refused (rows not divisible) | — |

Without profiling, alternating: default 29.9 / 30.8 tok/s, wave64 + 64 lanes 31.0 / 31.2 tok/s (+2.3%).
An earlier sweep that also varied the workgroup size (spec-constant `local_size_x_id`) produced wrong
output on RADV for every setting and is void; the workgroup size stays 128.

DFlash2 verification (8 rows: `tile_prompt` 31.5 ms of 59.5 ms, ~61 GB/s; routed experts 22 ms; mixing 7.3 ms):

| CITRON_TUNE | DFlash2 | verify per round | output |
|---|---|---|---|
| default | 54.1 / 55.2 tok/s | 65.9 / 64.4 ms | same |
| verify_lanes=64 | 55.3 tok/s | 61.4 ms | different |
| matvec_wave=64,matvec_lanes=64,verify_lanes=64 | 57.2 tok/s (+3.6%) | — (different text) | different from token 2 |

DFlash2 round, host side (probe around the native GPU calls, summary prompt, 44 rounds, temperature 0): 77.6 ms
per round, 65.2 ms in GPU calls, 12.4 ms outside: n-gram rows for the verified tokens 11.25 ms (128 rows through
ntfs-3g), token embeddings 0.47 ms, sampling 0.28 ms, other Ruby ~0.4 ms (~1%, so nothing moved to C).

## 2026-12-13 — goal 3, steps 3–4: prefill and drafter; final check

Power profile: balanced. Prefill GPU time per op, last 2048-token batch of the 49K RFC 9113 prompt (pacer rung of
the 4096 graph, `CITRON_PROFILE_PROMPT_MODE=28`, commit `e4aafb6`):

| delta_tokens | delta_wave | whole batch | GPU-bound |
|---|---|---|---|
| 0 (one scan) | 1037 ms | 5015 ms | 408 tok/s |
| 1024 | 512 ms | 4580 ms | 447 tok/s |
| 512 | 264 ms | 4422 ms | 463 tok/s |
| **256 (880M default)** | **251 ms** | **4242 ms** | **483 tok/s** |

Same-session wall clock, 49K RFC prompt, 32 output tokens, outputs identical to `base-rfc`: delta_tokens 0
340.4, 1024 384.8, 512 343.3, 256 381.9 tok/s; final run 339.7 tok/s. Wall time still varies ±10–15% between
runs here (n-gram reads through ntfs-3g); compare GPU times.

Drafter, `CITRON_PROFILE_DRAFT=1`: round 1 layers 0.83–0.85 ms each, round 20 0.86–1.19 ms; vocabulary projection
4.4 ms; 8.8–9.3 ms per round. The earlier 1.5–1.7 ms for layers 3–4 did not reproduce.

Final check (labels `goal3-*`, commit `37cda74`), outputs identical to the baselines:

| Test | Baseline | Goal 3 |
|---|---|---|
| ord decode | 31.16 tok/s | 31.01 tok/s |
| dflash | 54.13 tok/s | 53.01 tok/s |
| code decode | 30.73 tok/s | 30.56 tok/s |
| rfc prefill, no cap | 257.0 tok/s (cap 256) | 339.7 tok/s (GPU-bound 483) |

## 2026-12-14 — final check before publishing

Power profile: balanced (recorded by `bin/citron-bench`). 880M default: decode 64 lanes (wave64 required),
delta_tokens 256; verification 32 lanes (`verify_lanes=64` made DFlash2 output vary, see NOTES-880M.md).

| Test | Result | Output |
|---|---|---|
| ord decode | 31.13 tok/s | same as test/reference-880m/base/ord.txt |
| dflash | 58.73 tok/s, 40 rounds, 141/203 accepted | same as base/dflash.txt (re-saved) |
| code decode | 30.71 tok/s | same as base/code.txt |
| rfc prefill, no cap | 326.9 tok/s | same as base/rfc.txt |

`diagnostics/check-880m`: base (default and exact), Swift and SC117 all match; DFlash2 references
re-saved for all three models and reproduced twice each.

## 2026-12-14 — models drive on ntfs3 (was ntfs-3g)

Commit `66c0d46` plus no code change; clean rebuild; balanced profile; after a reboot. The models partition
is now mounted with the ntfs3 kernel driver. Same commands as the sections above.

| Test | ntfs-3g | ntfs3 |
|---|---:|---:|
| RFC 9113 prefill (49,298 tokens, no cap), cold (table evicted) | 327 tok/s (n-gram reads always cold) | 497 / 471 tok/s |
| RFC prefill, warm (table pages cached by the previous run) | — (ntfs-3g dropped the cache) | 487 / 496 tok/s |
| Time waiting for n-gram rows during that prefill | up to 15 s with prefetch (42–65 s without) | 1.8 s cold, 0.1 s warm |
| DFlash2, summary prompt, temperature 0 | 58.7 tok/s | 66.8 / 66.9 tok/s (output = reference) |
| DFlash2 round: host time outside GPU calls | 12.4 ms of 77.6 (16%), 11.3 ms n-gram rows | 2.3 ms of 66.6 (3.5%), 1.4 ms n-gram rows |
| DFlash2 round, temperature 1.0 | 14.8 ms of 85.9 outside GPU | 2.6 ms of 72.6 outside GPU (60.7 tok/s) |
| Decode, summary prompt, 880M default (64 lanes) | 31.1 tok/s | 32.5 / 33.3 tok/s |
| Decode, summary prompt, `CITRON_TUNE=exact` | ~30.4 tok/s (−2.3%) | 33.8 / 33.8 tok/s |
| Decode, code prompt, default / exact | 30.7 / — tok/s | 33.7, 33.3 / 27.5, 32.6 tok/s |

All RFC outputs match `test/reference-880m/base/rfc.txt`; `exact` decode outputs match the upstream
references. Prefill is now at the GPU-bound rate measured earlier (483 tok/s for 2048-token batches;
4096-token pacer batches are a little faster). Ruby-side work in a DFlash2 round stays ~1%.

**Reproducibility problem:** after the reboot, the 880M default (64-lane decode) produces different
temperature-0 text for the summary and code prompts than the references saved yesterday with the same
commit, build, Mesa and kernel (summary: token 19 now " on" instead of " (~"). It is stable within a boot
(three runs identical) and `exact` reproduces upstream across boots. See NOTES-880M.md.

## 2026-12-14 — 880M default back to upstream kernel shapes; prose on ntfs3

`lib/citron/tuning.rb`: the 880M entry is now only `delta_tokens: 256` (bit-identical); 64 lanes per row is an
unsupported opt-in. `diagnostics/check-880m`, balanced profile:

- base: references re-saved from the default path, reproduced; they are byte-identical to the upstream
  (`exact`) references for all four tests; `--exact` passes.
- Swift and SC117: not run. Their `-00002-of-00002` n-gram files are ntfs-3g "Interix" symlinks (`IntxLNK`),
  which the ntfs3 driver shows as 228-byte regular files, so the models cannot load. Their references are
  still yesterday's (64-lane default) and must be re-saved once the links are replaced.

Server prose, temperature 1.0 (same client, prompts and seeds as goal 0b), ntfs3:

| Server | Prose | ntfs-3g |
|---|---:|---:|
| drafter loaded (governor) | 31.38 tok/s | 29.28 tok/s |
| no drafter | 32.39 tok/s | 30.04 tok/s |

## 2026-12-14 — Swift and SC117 references on the default path

After the user replaced the two `-00002-of-00002` ntfs-3g symlinks with real symlinks to the base n-gram table,
`diagnostics/check-880m --model swift|sc117 --save`, then without `--save` (balanced profile): all four tests
saved and reproduced for both models.

One reproduction run (Swift, RFC prompt) failed once: greedy decoding returned token id 0xFFFFFFFF, i.e. the
argmax found no valid logit (likely NaN). Two immediate reruns matched the saved reference. The laptop had
suspended and resumed about 30 minutes earlier in the same session; no GPU reset was logged. Open issue.

## 2026-12-14 — desktop stutter: compute queue and job budget

Balanced profile, models on ntfs3. Each configuration: the 49K-token RFC prefill (32 output tokens) and an
800-token DFlash2 decode (temperature 0, a 600-word story prompt), each with `diagnostics/frame-probe`
running alongside (60 Hz desktop); plain decode of the summary prompt; and, in a separate run with
`CITRON_DEBUG_JOB_TIMES=1` (jobs serialized), the longest GPU job of the prefill. "Today" is commit
`7b2dca5` built separately (graphics queue, one job per layer group). All RFC outputs match the reference.
Frame columns: late = interval > 1.5x the 16.7 ms median.

| Configuration | Prefill tok/s | vs today | Decode | DFlash2 story | Longest job | Prefill frames | Decode frames |
|---|---:|---:|---:|---:|---:|---|---|
| today | 507.6 | — | 33.8 | 36.0 | ~0.8 s (GPU timestamps) | 7–8 s freeze every ~8 s | frozen (9 frames in 22 s) |
| graphics, 150 ms | 498.5 | −1.8% | 34.1 | 35.3 | 197 ms | frozen (145 frames in 100 s) | 33 ms median, 11% late |
| graphics, 80 ms | 455.4 | −10.3% | 31.7 | 35.9 | 112 ms | one 97 s freeze | frozen |
| graphics, 50 ms | 461.8 | −9.0% | 31.6 | 36.6 | 70 ms | frozen (no frames) | frozen |
| graphics, 33 ms | 429.4 | −15.4% | 33.3 | 36.0 | 50 ms | 64 ms median, 22 s freeze | frozen |
| graphics, 80 ms, one job in flight | 440.4 | −13.2% | 33.5 | 35.7 | 115 ms | 67 ms median (~15 fps), max 121 ms | 33 ms median, 13% late |
| compute, 80 ms | 450.9 | −11.2% | 33.2 | 35.6 | 114 ms | 0.4% late (probe partial) | 0.2% late, max 65 ms |
| compute, LOW, 80 ms | 436.0 | −14.1% | 33.8 | 37.1 | 112 ms | 0.4% late, max 1.0 s | 0.5% late (partial) |
| compute, LOW, 1000 ms | 486.1 | −4.2% | 33.6 | 36.1 | 1.08 s | 0.7% late, max 0.65 s | 0.3% late, max 152 ms |
| compute, LOW, 150 ms | 449.1 | −11.5% | 32.4 | 32.7 | 201 ms | 0.6% late, max 1.0 s | 0.1% late, max 67 ms |
| **compute, 150 ms (default)** | **470.4** | **−7.3%** | 33.5 | 35.6 | 210 ms | **0.6% late, max 71 ms** | **0.2% late, max 67 ms** |

Two compute probes (marked partial) stopped receiving frames partway (window covered); the last three rows
were re-measured with the window kept visible.

Standard benchmarks, graphics queue (`CITRON_QUEUE=graphics`) vs the new default, alternating, outputs equal
to `test/reference-880m/base`:

| | graphics | compute (default) |
|---|---:|---:|
| `citron-bench dflash`, summary, temperature 0 | 62.60 / 62.05 tok/s | 61.38 / 60.55 tok/s |
| `citron-bench ordinary`, summary, decode | 33.76 / 33.91 tok/s | 33.90 / 33.25 tok/s |

(The 66.9 tok/s DFlash2 figure of the ntfs3 section was a different session; both queues measure lower today.)

## 2026-12-19 — rebuild on upstream `ad5f81d` (branch radeon-igpu-next)

New: this branch on upstream `ad5f81d` (benchmarks at `43dc9cb`; later commits change only docs, references and
diagnostics). Old: the previous port, `40638a0` (`~/citron`), built separately. Kernel 7.3.9-2-cachyos, Mesa
RADV, models on ntfs3, plugged in, both profiles measured the same evening. Each profile: two rounds
alternating new/old of ord, dflash, code, rfc (commands above; ord without `--profile decode`), then the
server as the `llm` launcher starts it (context 32768, `--cache-size 2048 --cache-sessions 2`,
`CITRON_DFLASH2_CONFIDENCE=0.25`, no prefill cap) with and without the drafter, with the goal-0b client
(prose: three prompts × two rounds, temperature 1.0, 700 tokens; math: temperature 0, 1500-token cap,
reasoning off). The old build's bench refuses non-balanced profiles; for its performance runs a preloaded
file (`RUBYOPT=-r`) set the accepted profile, without changing that tree. Temperatures: 63–70 °C (balanced),
46–70 °C (performance). Every output equals `test/reference-880m/base`.

| Test | balanced, new | balanced, old | performance, new | performance, old |
|---|---|---|---|---|
| ord decode, tok/s | 33.80 / 33.54 | 32.69 / 32.63 | 33.24 / 33.63 | 33.41 / 33.84 |
| dflash, tok/s | 63.30 / 60.58 | 60.73 / 59.43 | 61.60 / 59.84 | 61.81 / 62.35 |
| code decode, tok/s | 33.56 / 33.36 | 33.58 / 33.09 | 32.93 / 33.53 | 33.47 / 33.13 |
| rfc prefill, 49,299 tokens, no cap, tok/s | 475.7 / 463.8 | 456.5 / 446.6 | 500.4 / 490.8 | 509.6 / 495.7 |
| rfc batch plan | 2x256 23x2048 1x1024 1x512 1x128 1x18 | same | same | same |
| load to ready at 64K context, s | 12.1 / 14.6 | 12.3 / 14.6 | 12.4 / 14.1 | 11.5 / 14.3 |
| peak RAM in use during load (64K), GiB | 20.1 / 20.4 | 20.1 / 20.9 | 21.8 / 20.1 | 20.5 / 21.0 |
| peak RAM in use, prefill + decode at 64K, GiB | 21.4 / 20.8 | 21.0 / 21.2 | 21.5 / 20.6 | 20.5 / 21.3 |
| peak GTT (GPU memory), GiB | 16.8 / 15.8 | 15.7 / 15.7 | 16.9 / 16.0 | 16.8 / 16.7 |
| server prose t=1.0, no drafter, tok/s | 32.49 | 32.76 | 32.84 | 33.18 |
| server prose t=1.0, drafter + governor, tok/s | 32.05 | 31.96 | 31.88 | 31.88 |
| server math t=0, no drafter / drafter, tok/s | 32.75 / 71.28 | 33.05 / 71.62 | 33.16 / 72.16 | 28.94 / 73.60 |
| server start + first request (32K), s | 15.3 | 13.4–15.5 | 15.9–16.5 | 15.3–16.9 |

"RAM in use" is MemTotal − MemAvailable sampled every 0.5 s, including 5.0–6.4 GiB already in use by the
desktop before each run; the process's own RSS stays under 1.8 GiB (weights live in GTT and the page cache).
The old build's no-drafter math run at 28.94 is a one-off (no other run of it was below 32.6).

Findings: same outputs, same batch plans; decode within ±2% between builds in both profiles; prefill
+4% (balanced) and −1 to −2% (performance), within run-to-run spread. Performance profile: prefill +5%,
decode unchanged (memory-bound). Phase-3 runs the day before measured 496.8 (new) vs 473.8 (old) tok/s on
the RFC prompt in balanced.

check-880m (balanced): base, base `--exact`, SC117 and Swift ord/dflash/code reproduced; Swift rfc changed at
the first token and was re-saved (NOTES-880M.md, "Long-prompt references and the batch plan"); rerun in
performance: same as the new reference.

Desktop during the 49K prefill, `diagnostics/frame-probe` (60 Hz, window kept on top, balanced, one run per
build). **Recomputed from the frame logs over the prefill window** (from model ready to the end of the run,
the window start reconstructed from the bench log; ±2 s changes nothing), not measured end to end by the
script, whose window was wrong in that run:

| Build | late (>1.5× median) | p50 | p99 | max | >50 ms | >100 ms | prefill |
|---|---|---|---|---|---|---|---|
| new | 0.5% (33/6,102) | 16.7 ms | 17.0 ms | 64.9 ms | 3 | 0 | 472.3 tok/s |
| old | 0.7% (42/5,957) | 16.7 ms | 17.1 ms | 51.1 ms | 2 | 0 | 482.7 tok/s |
| old, 2026-12-14 (above) | 0.6% | — | — | 71 ms | — | — | 470.4 tok/s |

Recovery (server): a simulated device loss is retried (200); invalid GPU output after tokens were streamed ends
the stream with an error event and `[DONE]` (non-streaming: HTTP 500), the same in the old build; a real ring
reset (`CITRON_DEBUG_LOSE_DEVICE=real`) is rebuilt in 14.7 s and retried.

## 2026-12-22 — kernel 7.4.0-1-cachyos

Same build as the previous section (`f643b79`, no rebuild), kernel 7.4.0-1-cachyos (was 7.3.9-2-cachyos), Mesa
RADV, models on ntfs3, plugged in, laptop on its stand throughout. Three runs per test, one after another per round
(ord, dflash, rfc, math), ord without `--profile decode`. Math: the goal-0b math request on a fresh server per run
(`llm`-style as above, with the drafter), after a short warm-up request. Temperatures 58–69 °C (balanced), 47–64 °C
(performance). Change = mean of today's runs vs mean of the 7.3.9 runs (new build, previous section); spread =
lowest–highest of the three runs.

| Test | 7.3.9 | 7.4.0 runs | 7.4.0 mean (spread) | Change |
|---|---|---|---:|---:|
| ord decode, balanced, tok/s | 33.80 / 33.54 | 33.17 / 33.80 / 33.78 | 33.58 (±1.0%) | −0.4% |
| dflash, balanced, tok/s | 63.30 / 60.58 | 61.31 / 61.22 / 62.47 | 61.67 (±1.0%) | −0.6% |
| server math t=0, drafter, balanced, tok/s | 71.28 (one run, after prose) | 73.27 / 72.94 / 73.17 | 73.13 (±0.2%) | +2.6% |
| rfc prefill, 49,299 tokens, no cap, balanced, tok/s | 475.7 / 463.8 | 510.7 / 508.9 / 496.9 | 505.5 (±1.4%) | **+7.6%** |
| rfc prefill, performance, tok/s | 500.4 / 490.8 | 491.1 / 506.1 / 495.2 | 497.5 (±1.5%) | +0.4% |
| rfc batch plan | 2x256 23x2048 1x1024 1x512 1x128 1x18 | same | | |

Every output equals `test/reference-880m/base`; the three math answers are identical. Decode and DFlash2 are
unchanged within noise. Balanced prefill is ~7.6% faster on 7.4 (the slowest run beats 7.3.9's best) and now
matches performance: on 7.3.9 performance gave prefill +5% over balanced, on 7.4 nothing (−1.6%, within spread).

check-880m (balanced, 7.4): base, Swift and SC117, all four tests each, equal their references (12/12), every rfc
run with the plan above. The RFC text for `--rfc` was recovered from the saved `build/iterate/check-880m-rfc.prompt`
(it regenerates that prompt byte for byte).

## 2026-12-22 — upstream ports: keepalive and power-of-two server tails

Before: `24d4cab`. After: `a06d428` (merge of hand ports of upstream `4dd3d65` and `f1b739e`). Kernel 7.4.0,
balanced, plugged in, laptop on its stand. Server as the `llm` launcher starts it but with a 64K context
(`--cache-size 2048 --cache-sessions 2`, drafter, `CITRON_DFLASH2_CONFIDENCE=0.25`): first request the 49K RFC
prompt streamed through `/v1/completions` (model load included), then nine short chat prompts
(`cache_prompt: false`, reasoning off; server `timings.prompt_ms`). CLI decode and DFlash2: summary prompt,
three runs each.

| Measurement | Before | After | Change |
|---|---|---|---|
| Streamed 49K prompt, longest gap without a byte | 107 / 114 / 116 s | 1.60 / 1.60 s | keepalive comment every second |
| Streamed 49K prompt, server prefill, tok/s | 487.3 / 493.5 / 497.0 (mean 492.6) | 503.1 / 492.4 (mean 497.8) | +1%, within spread |
| Short prompts ~20 tokens (28–31), mean prefill | 565 ms (445–793) | 397 ms (358–439) | −30% |
| Short prompts ~50 tokens (47–49), mean prefill | 689 ms (642–718) | 505 ms (429–579) | −27% |
| Short prompts ~200 tokens (189–260), mean prefill | 1056 ms (829–1381) | 867 ms (813–965) | −18% |
| 28-token prompt (worst case before) | 760 / 793 ms | 375 / 358 ms | −52% |
| Decode, tok/s | 32.92 / 33.34 / 33.26 (mean 33.17) | 33.57 / 33.65 / 33.11 (mean 33.44) | +0.8% |
| DFlash2, tok/s | 58.47 / 61.13 / 61.44 (mean 60.35) | 61.26 / 61.90 / 61.26 (mean 61.47) | +1.8% |

The 49K stream's text and every decode and DFlash2 output equal the references; `check-880m` passes 12/12
(base, Swift, SC117, all four tests) after the merge. Five of the nine short chat answers are worded
differently after a few tokens, the same in two after-runs: the prompt is split into other widths (see
NOTES-880M.md, "Block prefill vs token-by-token prefill").

Upstream `bdc717e` (packed Q8 mixer-down for prompt tails up to 2048 rows) was ported and tested, then left
out: on the 49K prefill, alternating runs, 490.4 / 493.4 / 515.1 tok/s without it (mean 499.6) and 502.7 /
503.9 / 495.9 with it (mean 500.8), +0.2%, below the 2% bar (outputs equal to the reference both ways).

## 2026-12-23 — n-gram read-ahead overlaps prompt batches

Before: `bd8628a`. After: `b1649aa` (merge of `0ca965f`). Kernel 7.4.0, balanced, plugged in, laptop on its
stand. Server with a 64K context (`--cache-size 2048 --cache-sessions 2`, 150 ms budget) and the DBlaze-FT
drafter, a fresh server per run, before and after alternating. The 49K RFC prompt (49,303 tokens) as one chat
request, then three uncached short prompts and a 256-token greedy DFlash2 decode. GPU idle comes from the
server process's amdgpu fdinfo compute counter (sampled every ~1 ms) between the first prompt batch and the
end of the last prompt submission.

| Measurement | Before | After | Change |
|---|---|---|---|
| 49K server prefill, tok/s | 478.2 / 499.6 / 482.4 (mean 486.7) | 501.5 / 507.2 / 507.4 (mean 505.4) | **+3.8%** |
| GPU idle during the prefill | 6.3% (8.4 / 5.8 / 4.8) | 3.5% (4.0 / 3.4 / 3.3) | −2.8 points |
| – between submissions | 4.3% | 1.5% | read-ahead overlapped |
| – inside submissions (between 150 ms jobs) | 2.0% | 2.1% | unchanged |
| Short prompts, 46 / 79 / 245 tokens, mean prefill | 450 / 490 / 1019 ms | 456 / 485 / 1028 ms | within noise |
| Server DFlash2, alone on a fresh server (6 requests each) | 79.99 tok/s | 80.21 tok/s | +0.3% |
| CLI decode, summary prompt, tok/s | 33.01 / 33.74 / 34.00 (mean 33.58) | 33.91 / 34.33 / 34.09 (mean 34.11) | +1.6% |
| CLI DFlash2 (DBlaze), tok/s | 61.55 / 62.73 / 61.21 (mean 61.83) | 63.74 / 59.61 / 61.98 (mean 61.78) | −0.1% |
| Frame probe during the 49K prefill, late frames | 1.1% (66/6231), max 115.7 ms, 10 > 50 ms, 1 > 100 ms | 1.0% (62/5982), max 97.6 ms, 10 > 50 ms, 0 > 100 ms | unchanged |

The slowest after-run (501.5) beats all three before-runs (best 499.6). Server DFlash2 right after the long
prefill measured 79.89 → 79.06 tok/s with identical acceptance (211/284 every run); alone, with the after-run
first, it is 79.99 → 80.21, so that difference was run order. Prefill under the frame probe is lower (469.4 →
488.0 tok/s) because the probe window draws on the same GPU.

What the GPU waited for before, from a host trace of one prefill: before each 2,048-token batch the host asked
the kernel to read the next batch's n-gram rows (one madvise per row on the ntfs3 table, 0.1–0.2 s), which gave
the clock and power dips every ~4 s. The first batch of each 8,192-token slice read its rows cold (0.3–0.6 s),
which gave the deeper dips every ~17 s. Checkpoints cost 20–40 ms.

check-880m (balanced): base, Swift and SC117, all four tests each, equal their references (12/12) with the
read-ahead, rfc batch plan unchanged (2x256 23x2048 1x1024 1x512 1x128 1x18). `rake test` passes (103 runs).
