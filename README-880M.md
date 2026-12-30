# Citron on Ryzen AI 300 integrated GPUs

> **Upstream has been renamed:** Citron is now [Citri](https://github.com/kazuho/citri), and kazuho/citron
> became its Qwen4/RX 7900 XTX engine. This port is based on upstream commit `ad5f81d`, before the rename, and
> includes hand-ported versions of two later upstream commits: `4dd3d65` (server streams kept alive while the
> model loads or a prompt fills) and `f1b739e` (server prompt remainders split into powers of two).

This branch runs [Citron](https://github.com/kazuho/citron) (Kazuho Oku's Ruby + Vulkan inference engine
for Qwen4-35B-A3B) on the Radeon 880M/890M integrated GPUs of AMD Ryzen AI 300 laptops. All credit for the
engine, its kernels and DFlash2 goes to the upstream project; this branch adds what a 12-CU iGPU sharing
LPDDR5X with the CPU needs, plus a few server features. It is rebuilt on upstream commit `ad5f81d`
(December 2026): where upstream now has a feature (images, message tokenization), upstream's version is used.

Tested on one machine: an ASUS Vivobook S14 (Ryzen AI 9 365, Radeon 880M, 32 GB LPDDR5X-7500), Linux 7.4,
Mesa RADV. **Discrete GPUs, including the RX 7900 XTX that upstream targets, are untested on this
branch**: their GPU-specific behaviour is meant to stay upstream's (see "What changes on which GPU").

## What this branch adds

- **Runs on the iGPU**: `CITRON_ANY_GPU=1` accepts any AMD GPU; large buffers come from GTT memory
  (the BIOS carve-out is tiny).
- **No GPU timeouts, no frozen desktop**: amdgpu resets a ring after 2 s per job, and GNOME's compositor
  runs on the same iGPU. Citron runs on a compute-only queue (a separate hardware ring, so the desktop's
  graphics work is not queued behind it), records prompt schedules in short segments, measures each one,
  and submits jobs of at most `CITRON_MAX_JOB_MS` (150 ms by default). A prefill pacer picks the widest
  batch whose segments fit. Long prompts prefill without any batch cap while the desktop stays smooth.
- **Survives GPU faults**: on `VK_ERROR_DEVICE_LOST`, or when the GPU returns unusable candidates (a token
  id outside the vocabulary, NaN logits), the server logs it, rebuilds its Vulkan state and retries the
  request once if nothing was sent yet; otherwise the request ends with an error naming the GPU fault.
  `/health` counts device losses and invalid outputs and returns 503 if a rebuild failed.
- **DFlash2 governor**: with sampling, drafting is often slower than plain decode. The server measures
  both per 64 decoded tokens and uses the faster, re-probing now and then; greedy requests always draft.
  Greedy DFlash2 output is not bit-identical to plain greedy decoding (a few percent of tokens differ, mostly
  near-ties; NOTES-880M.md, "Greedy DFlash2 vs plain decoding").
- **Images**: upstream's `--mmproj` support (data URLs, llama.cpp's mtmd encoder on the CPU). This branch
  adds http(s) image URLs (public addresses only), a per-model `mmproj` in the config, and a note instead
  of an error when a model without a projector receives an image.
- **Several models in one server** (`--config`), one resident at a time, swapped on request.
- **Prefill speed on the iGPU**: n-gram rows are prefetched while the GPU works; long DeltaNet scans
  are split.
- **APIs**: a per-request log line, reasoning effort per request, streaming tool calls, and the
  Anthropic Messages API (`/v1/messages`), usable by Claude Code.

## Build

You need Ruby (3.4 tested), CMake, a C/C++ compiler, `glslc`, the Vulkan headers and Mesa RADV.

```sh
git submodule update --init
rake
```

## Models

The Qwen4-35B-A3B GSQ-RCO-IQ3_XXS GGUF and its n-gram table, from
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
the `-00001-of-00002` model file, the `-00002-of-00002` n-gram table (or a table from `ngram/`), and for
images `mmproj-Qwen4-35B-A3B-BF16.gguf`. For speculative decoding, a DFlash2 Q8 drafter.

### DFlash2 drafter for coding agents: DBlaze-FT

For coding agents, use [nxtlvltech/DBlaze-FT-Qwen4-35B-A3B](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B)
(Apache-2.0) instead of RadixArk's drafter. It is RadixArk's drafter retrained on Qwen4 answers, with the same
architecture. Measured on the 880M (NOTES-880M.md, "Greedy DFlash2 vs plain decoding"):

- **Overall:** +6.7% vs RadixArk, weighting coding 75% and English 25%.
- **Coding agent with tool calls:** +27.2%. With sampling it keeps drafting where RadixArk falls back to
  plain decode.
- **Write and edit code, English, 30K-token context:** within −1.0% to +1.2%.
- **Quality:** 40/40 on the 40-question maths and code check, against 39/40 for RadixArk and 40/40 for plain
  decoding.

Convert its BF16 GGUF ([download](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B/resolve/211e9b5a21aa77accf2c200ba6d6e2d3d7e330ee/DBlaze-FT-Qwen4-35B-A3B-bf16.gguf))
like RadixArk's. It records its feature tap as `dflash.target_feature_tap = "attn_input"`, which is the same
features as Citron's `hc_mixed`. Citron requires `dflash.target_feature`, so set that key while quantizing:

```sh
llama-quantize --tensor-type 'selector_.*=bf16' --override-kv dflash.target_feature=str:hc_mixed \
  DBlaze-FT-Qwen4-35B-A3B-bf16.gguf DBlaze-FT-Qwen4-35B-A3B-Q8_0.gguf q8_0
```

Without the override, Citron stops with "unsupported DFlash2 architecture". The result has the same tensors as
a conversion from the repository's `model.safetensors` and gives the same greedy output.

## Run

One model (as upstream, plus `--mmproj`):

```sh
CITRON_ANY_GPU=1 bin/citron --listen 127.0.0.1:8080 \
  --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --context-size 32768 \
  --draft /path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --cache-size 2048 --cache-sessions 2
```

The n-gram table may be the second shard, inside the model's only file, or a file of its own that `--ngram FILE` names.
`--check` says whether Citron can run the files (exit status 0) or why not, without loading them. Citron writes the chats
itself, so it compares its text with what the file's own chat template writes for conversations of every kind, and refuses a
file where they differ. How much the model thinks by default is taken from the file.

`--model-id NAME` sets the name a single `--model` server reports (it serves any requested name unless
`CITRON_STRICT_MODEL=1`). `--cache-ram` is still accepted as an alias of upstream's `--cache-size`.

Several models: `bin/citron --listen 127.0.0.1:8080 --config models.json [--cache-size ...]`. The
weights load on the first request (about 10–20 s); with 32K context the GPU holds about 16 GiB.

### Config file

```json
{
  "models_dir": "/path/to/models",
  "idle_unload_minutes": 0,
  "models": [
    {"name": "qwen4", "aliases": ["qwen4-base"],
     "model": "Qwen4-GSQ/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
     "draft": "DFlash/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
     "mmproj": "Qwen4-GSQ/mmproj-Qwen4-35B-A3B-BF16.gguf",
     "reasoning": "high", "context_size": 32768},
    {"name": "qwen4-variant", "model": "Variant/Variant-IQ3_XXS-00001-of-00002.gguf",
     "ngram": "Qwen4-GSQ/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"}
  ]
}
```

- `name` and `model` are required; `aliases` are extra names; `ngram` defaults to the model's
  `-00002-of-00002` file; `draft` and `mmproj` are optional; `reasoning` is off, low, high or xhigh
  (default high); `context_size` defaults to 32768.
- Relative paths resolve against `models_dir` (itself relative to the file). Unknown keys, duplicate
  names and missing files are rejected at startup.
- A request naming another model waits for the current request, unloads that model and loads the
  new one (about 10–18 s, logged). Unknown names get 404; no name means the resident model.
  `idle_unload_minutes` > 0 unloads the model after that long without requests.
- `examples/models.json` is a template.

## Images

With `--mmproj` (or `mmproj` in the config), chat messages may contain OpenAI `image_url` parts with
data URLs (upstream) or http(s) URLs (this branch: up to 20 MB, 15 s, at most three redirects, no proxy;
like llama-server, the host name is resolved and refused if any address is loopback, private, link-local,
carrier-grade NAT, unique-local, multicast or another non-public range, and every redirect is checked the
same way). The encoder is upstream's (llama.cpp mtmd, CPU). `/props` and `/v1/models` report vision
support. Without a projector, image parts become a short note to the model instead of an error.

## APIs

- OpenAI chat and text completions (`/v1/chat/completions`, `/v1/completions`) with tools and streaming,
  as upstream. Reasoning effort: the request's `reasoning_effort`, then
  `chat_template_kwargs.reasoning_effort`, then `chat_template_kwargs.enable_thinking`, then the model's
  default; `none`/`minimal` mean off and `medium` means high.
- **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`): system prompts, text and image
  blocks, tool_use/tool_result, thinking blocks from the reasoning, streaming events. With Claude Code:

  ```sh
  ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local \
  ANTHROPIC_MODEL=qwen4 ANTHROPIC_SMALL_FAST_MODEL=qwen4 claude
  ```

  Give that model a 64K context (Claude Code's own prompt is about 17.5K tokens). Turns after the first
  reuse the whole conversation from the prompt cache. `tool_choice` any/tool behave like auto.
- One log line per request, in FastFlowLM's format:
  `Request done: prompt N tokens (X cached) (prefill S s, T tok/s), generated G tokens (decode S s, T tok/s),
  kv U/M, model NAME, draft on, accepted A/P (Q%), id ID`.

## Environment variables

| Variable | Effect |
|---|---|
| `CITRON_ANY_GPU=1` | Accept any AMD GPU, not only the RX 7900 XTX |
| `CITRON_STRICT_MODEL=1` | Single-model server: 404 for other model names |
| `CITRON_DFLASH2_CONFIDENCE` | Server draft confidence cutoff (default 0.35; the CLI has `--dflash2-confidence`) |
| `CITRON_MAX_PREFILL_BATCH` | Optional cap on the prompt batch (smaller prompt workspace) |
| `CITRON_TUNE` | GPU kernel shapes, e.g. `exact` (upstream shapes and output) or `matvec_lanes=32,...` |
| `CITRON_DEBUG_LOSE_DEVICE` | Recovery tests: `N` simulates a lost device at prompt batch N; `real` causes one |
| `CITRON_MAX_JOB_MS` | Integrated GPUs: longest GPU job in a prompt batch, 1–1000 ms (default 150) |
| `CITRON_QUEUE` | Integrated GPUs: `graphics` runs on the graphics queue instead of the compute-only one |
| `CITRON_QUEUE_PRIORITY` | Integrated GPUs: `low` requests a low global queue priority (measured: no benefit) |
| `CITRON_DEBUG_JOB_TIMES` | Waits for every GPU job and reports the longest (slower; measurement only) |
| `CITRON_DEBUG_INVALID_OUTPUT` | Recovery tests: `N` corrupts the Nth generated-token output (id 0xFFFFFFFF, NaN) |
| `CITRON_PROFILE_PROMPT_MODE` | Time one prompt schedule (e.g. 28 for 2048-token pacer batches) |
| `CITRON_PROFILE_DRAFT_ROUND` | With `CITRON_PROFILE_DRAFT=1`, time draft round N |
| `CITRON_BENCH_PROFILE` | Power profile `bin/citron-bench` and `sweep-tuning` accept (default `balanced`) |

## What changes on which GPU

- **All GPUs**: device-loss recovery, the server features and n-gram prefetch.
- **Discrete GPUs**: upstream's prompt schedules, prefill loop and single submissions, unchanged. Server
  (cached) graphs record the powers of two from 2048 down to 2 rows below the batch (upstream `f1b739e`);
  one-shot generation fits its tails to its prompt.
- **Integrated GPUs** (Vulkan device type, probed before any context exists): the compute-only queue
  (`CITRON_QUEUE=graphics` to opt out), every tail width below the batch recorded (one-shot generation:
  upstream's slots 25–30, batch−128, 2048, 1024, 512, 256, 128, plus its prompt-fitted tails; server graphs:
  the powers of two from 2048 down to 2), segmented prompt schedules, jobs of at most `CITRON_MAX_JOB_MS`, and
  the prefill pacer choosing among those widths. The largest
  token-parallel dispatches are split into 512-token pieces on the 880M (bit-identical).
- **Radeon 880M/890M** (`lib/citron/tuning.rb`): 256-token DeltaNet prefill scans, bit-identical to
  upstream. Temperature-0 output matches upstream; `CITRON_TUNE=exact` also drops the scan split.
- **Unsupported opt-in**: 64 lanes per row in the matrix-vector kernels
  (`CITRON_TUNE=matvec_wave=64,matvec_lanes=64`, `verify_lanes=64`). Its temperature-0 output is not
  reproducible (it changed across reboots; with verification, between runs) and on ntfs3 it is no
  faster. Do not use it for anything you need to repeat.

## Checks and tuning

- `rake test` runs the unit tests (minitest 5 or 6).
- `diagnostics/check-880m --models-dir DIR --rfc rfc9113.txt [--model base|swift|sc117] [--exact]`
  compares temperature-0 outputs (summary, DFlash2, code, 49K-token RFC prompt) with
  `test/reference-880m/` and prints each test's prefill batch plan; `--save` records new references after
  an intended change. Long-prompt references can change at a near-tie token when the batch plan changes
  (NOTES-880M.md).
- `diagnostics/sweep-tuning --model M --expect build/iterate/...` re-measures the GPU-specific kernel
  shapes (`--draft` for verification, `--prefill PROMPT` for DeltaNet scans), e.g. after driver or kernel
  updates. `bin/citron-bench` and `sweep-tuning` record the platform power profile and refuse to run
  unless it is `balanced` (or the one named by `CITRON_BENCH_PROFILE`).
- `diagnostics/frame-probe SECONDS OUT.tsv` opens a small animated window and records every frame
  interval the compositor delivers; `diagnostics/frame-stats OUT.tsv [FROM TO]` summarizes a time
  window (late frames, longest gap). Keep the window visible: GNOME stops sending frames to hidden ones.

## Benchmarks

Radeon 880M, balanced power profile, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, temperature 0 unless noted, on the
`ad5f81d` rebuild: kernel 7.4 rows measured on 2026-12-22 (three runs each, plugged in), the rest on 2026-12-19
(kernel 7.3). Details, the performance profile and methods in
[BENCHMARKS-880M.md](BENCHMARKS-880M.md), design notes in [NOTES-880M.md](NOTES-880M.md).

| Test | APU port before this work | This branch |
|---|---:|---:|
| Decode, summary prompt (256 tokens), kernel 7.4 | 31.2 tok/s | 33.1–33.8 tok/s (same output as upstream) |
| DFlash2 decode, summary prompt, kernel 7.4 | 54.1 tok/s | 61.2–62.5 tok/s |
| Prefill, 49K-token RFC prompt, no batch cap, kernel 7.4 | GPU reset (257 tok/s with a 256 cap) | 497–511 tok/s (491–506 in the performance profile) |
| Server, math at temperature 0, drafter, kernel 7.4 | 66.9 tok/s | 72.9–73.3 tok/s |
| Server, streamed 49K prompt: longest gap without a byte, kernel 7.4 | — | 1.6 s (keepalive; was 107–116 s) |
| Server, prefill of a 28-token chat prompt, kernel 7.4 | — | 0.36–0.38 s (was 0.76–0.79 s) |
| Server, prose at temperature 1.0, drafter loaded | 21.7 tok/s | 32.0 tok/s (32.5 without drafter) |
| Load at 64K context / peak RAM in use | — | 12–15 s / about 21.4 GiB of 30.5, incl. ~5.5 GiB desktop |
| Model swap in one server | — | 13–16 s |
| Claude Code, prefill of later turns | — | under 1 s (whole conversation cached; measured on the previous port) |
| Desktop during a 49K-token prefill (60 Hz) | froze 7–8 s every ~8 s | 0.5% late frames, longest 65 ms* |

\* Recomputed from the frame-probe log over the prefill window (one run), not measured end to end.

Models on an NTFS partition mounted with the ntfs3 kernel driver; with ntfs-3g (FUSE) prefill was about a
third slower and DFlash2 about 12% slower, because ntfs-3g drops the n-gram table's page cache whenever a
process opens it. Keep the n-gram table on a filesystem with a kernel driver. Decode is at the memory
bandwidth: dense weights at 86.7 GB/s and experts at 84 GB/s against a measured 88.5 GB/s read ceiling
(kernel 7.4).

For comparison, llama.cpp (Vulkan, UD-IQ4_XS) on the same laptop: about 25 tok/s decode, 440 tok/s
prefill at pp4096.

## Acknowledgements

- The engine is [Citron](https://github.com/kazuho/citron) by Kazuho Oku; this branch only adapts it.
- The GSQ-RCO quantization of Qwen4-35B-A3B is by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab).
- The DFlash2 drafter is by RadixArk, in the GGUF conversion by [gufo-org](https://huggingface.co/gufo-org).
  The DBlaze-FT drafter is by [nxtlvltech](https://huggingface.co/nxtlvltech).
- The port and tuning were built with [Claude Code](https://claude.com/claude-code) (Anthropic).
