# Notes on the Radeon 880M port

## GPU timeout (goal 0)

- The amdgpu `lockup_timeout` default on this kernel is **2000 ms** (`modinfo amdgpu`), not ~10 s.
  It applies per kernel job. On reset the ring recovers ("Ring gfx_0.0.0 reset succeeded"); only the
  guilty context sees `VK_ERROR_DEVICE_LOST`.
- Before goal 0, one prompt batch was a single `vkQueueSubmit` of every group's command buffer, i.e.
  one job: 256 tokens ≈ 0.7 s, 1024 ≈ 3 s. That is why batch 1024 and 4096 reset the GPU.
- Prompt batches are now one `vkQueueSubmit` call per layer group (`run_sequence(..., separate)`).
  Separate calls, not several `VkSubmitInfo`s in one call: Mesa's common queue code may merge
  those into one driver submission. Decode and verification still use one submit: the extra
  ioctls would cost decode time for nothing.
- Cost per token hardly depends on position here: +15% at token 48K vs token 0 (hybrid model,
  few full-attention layers). Attention tiling was not needed.
- Batch width matters: 257 tok/s at 256, ~310–327 at 512, ~393–424 at 2048 on the RFC prompt.
- Wide graphs are split for buffer limits: batch 256 → 5 groups of 8 layers; batch 4096 → 12 groups
  of 1–4 layers. So job length depends on the layer split, not just the group count.

### PrefillPacer

**On the `ad5f81d` rebuild** the ladder moved onto upstream's reusable tail slots 25–30 (batch−128, 1024, 256,
2048, 512, 128). Upstream records 25–27 for a known 4096 batch and 28–30 only for cached graphs; with
`ladder: true` (integrated GPUs, from `Compute.integrated_gpu?`, a native probe that answers before any
context exists) every slot narrower than the batch is recorded, and the pacer chooses among them. Discrete
GPUs keep upstream's tail modes, prefill loop and single submissions. On the 49K RFC prompt the pacer runs
`2x256 23x2048 1x1024 1x512 1x128 1x18`, the same plan as before for the base model. The notes below are from
the first version (`LADDER_MODES`, slots 25–29).

- Every graph records full schedules at 256…4096 below its widest batch (`LADDER_MODES`, extra
  command slots 25–29; `EXTRA_COMMANDS` 23 → 28). The tails (aligned bulk, 32, short) remain.
- The pacer starts at 256, times every batch (wall time of the submission), and picks the widest
  schedule with `seconds_per_token × width × largest_group_share × 1.25 ≤ 1 s`. It re-decides every
  batch with the latest measurement, so slow growth with position is tracked.
- On this laptop with no cap it settles at 2048 (slowest job ≈ 0.5 s). A fast GPU climbs to the full
  width after one 256 batch, so upstream behaviour on the 7900 XTX is kept apart from that batch.
- The server keeps one pacer for the process. After a lost device it caps widths at half the
  last chosen width, permanently (until restart). With the `real` fault switch the last chosen
  width is 256, so after that test the server stays at 256: restart it after testing.
- `CITRON_MAX_PREFILL_BATCH` is now only a memory cap (smaller prompt workspace).

### Device loss

- `Compute.check` raises `Compute::DeviceLost` for -4. `PromptCache#generate` frees every context,
  rebuilds at once (`bind`, ~14 s: weights re-upload from the page cache) and retries if nothing was
  emitted; otherwise the request fails and the next one runs on the rebuilt state. Parked sessions are
  host copies and survive; live checkpoints are dropped.
- `/health`: 200 `{status: ok, device_losses: n}`; 503 when the rebuild itself failed, until a request
  succeeds.
- Freeing contexts on a lost device is safe (`vkDeviceWaitIdle` just returns an error).
- Fault switches: `CITRON_DEBUG_LOSE_DEVICE=N` (simulated loss at the Nth prompt batch),
  `=real` (runs the widest schedule as one job once; needs a prompt longer than the widest batch).

## DFlash2 governor (goal 0b)

- At temperature 1.0 drafts are mostly rejected (prose: drafting ~20 tok/s vs plain ~30), at 0 they
  pay twice over. Acceptance alone doesn't capture the round cost, so the governor compares measured
  tok/s of each mode.
- `DFlash2::Governor` (one per server, in `PromptCache`; not used when sampling is greedy throughout,
  nor by the CLI): decides per 64 decoded tokens. Fresh server: one drafting segment, one plain
  segment, then the faster mode (EWMA, weight 0.3). Probes the other mode after 12 segments,
  backing off to 24 and 48 while probes confirm the choice, back to 12 after a flip. Logs every
  change: `citron: dflash2 drafting off (faster; drafting 20.1 tok/s, plain 30.2 tok/s)`.
- Plain mode reuses DFlash2's existing near-capacity path: target `step`, then `inject(pos,1)` so the
  drafter's 2048-token window has every position when drafting resumes. Injections can't be batched
  later: the target's feature tap holds only the last forward's rows.
- Dead end: probing every 12 segments cost ~5% (each 64-token probe at 20 instead of 30 tok/s is ~1 s).

## Images (goal 1)

**Superseded on the rebuild over upstream `ad5f81d` (2026-12-19):** upstream now has images (its `Images` class,
negative image ids, `RotaryPositions`, mtmd on the CPU), so this port's own path (vision.c, vision.rb,
rope_positions.rb, the shader RoPE change) was dropped. Still this branch's: http(s) image URLs, a per-model
`mmproj` in `--config`, and the note for image parts sent to a model without a projector. Old vs new on the
same two newspaper questions (greedy, same projector): identical answers; teacher-forcing llama.cpp's answers
(4897f0762) gives the same agreement for both (q0 59/64 top-1, TV 0.062; q1 31/38, TV 0.129); logits are
bit-identical except `<|image_pad|>`, 1.5 lower on upstream's path, which puts image rows into the presence
penalty history as 248056. The notes below describe the dropped implementation.

- Projector `qwen3vl_merger`, 27 ViT layers, 2×2 merge, output 2048 wide = the text embedding; no deepstack
  (all `is_deepstack_layers` are 0). llama.cpp's `mtmd` (static, `LLAMA_BUILD_MTMD`, video off) encodes on
  the CPU: 1.3 s for a 640×488 image, +865 MiB RSS, no GPU memory. Loaded on the first image.
- What llama.cpp does, and Citron now copies:
  - chunks: text `<|vision_start|>` (248053), the image rows, text `<|vision_end|>` (248054);
  - each image row's four hyper-connection streams start as its embedding;
  - n-gram (PLE) table input at image rows: `qwen4exp.ple.image_token_id` (248056);
  - RoPE: `IMROPE`, sections [11,11,10]: pair i takes h if i%3==1 && i<33, w if i%3==2 && i<30, else t.
    Image rows (p, p+row, p+col); text after the image continues at p+max(rows, cols);
  - pooled index keys rotate to their first member's (t, h, w);
  - causal mask inside an image is raster order (`is_2d_gt`), i.e. Citron's sequential order.
- Citron: row position (KV row, causal bound, sparse selection) unchanged; a six-word per-row input
  holds the row's (t, h, w) and its pool's, read by op 5 (`p.g`), ops 29/45 (`p.j`) and the batched pool
  kernel. Sections word 0 = one position, so the generic graph and text are bit-identical.
- Image rows are negative ids: -((sha256[0,48 bits] << 12) | row) - 1. The prompt cache compares them like
  tokens. Mapped to 248056 for the embedding gather and n-gram table; never put in the penalty history.
- Encoded images are cached (512 MiB) for later turns; a request's own images are never evicted.
- http(s) image URLs (`lib/citron/image_fetch.rb`, kept on the rebuild): like llama-server without
  `--media-allow-private-urls`. The host is resolved and refused if any address is in a non-public range
  (this network, RFC 1918, carrier-grade NAT 100.64/10 as used by Tailscale, loopback, link-local, IETF
  assignments, benchmarking, multicast, reserved; IPv6 unspecified/IPv4-compatible, loopback, NAT64, 6to4,
  discard, ULA, link-local, site-local, multicast; IPv4-mapped checked as IPv4). The connection goes to the
  checked address, never through an environment proxy; each redirect (at most three) is checked the same
  way. `test/image_fetch_test.rb` covers each range and redirects to private, loopback and mapped addresses.
- Verification: llama.cpp's own top-1 for a borderline first token flips with its encoder device, so
  first-token comparisons are not decisive. Teacher forcing llama.cpp's answer through Citron
  (`audit_logits` per step) is; see BENCHMARKS-880M.md.

## Several models (goal 2)

- `ServedModel` (one per config entry) lives for the whole process: files, request defaults, tokenizer,
  vision encoder object, DFlash2 governor. The server keeps at most one `PromptCache` (the GPU state).
  Tokenizers stay open (small), so request validation and tokenization stay outside the request lock.
- Swap = under the request lock: close the PromptCache (frees every Vulkan context), close the vision
  encoder (its images go with it), build the new cache and `prepare` it (bind = load weights) before
  generating, so the logged time is the whole swap. Requests queue behind a swap (Mutex, FIFO).
- The prefill pacer is shared by all models (same architecture, same GPU); the governor is per model.
- Idle unload: a thread checks every 30 s under the request lock.
- Not done: keeping the drafter resident across swaps. Its Vulkan context is a child of the target's device
  and binds the target's feature taps and output head, so it cannot outlive the target without reworking
  device ownership; the output heads of fine-tunes may differ, so the same drafter file is not enough for
  compatibility. Reloading it is ~0.5 GiB of ~13.5 GiB, about 4% of a swap.

## Clients and observability (goal 4)

- One log line per request, in FastFlowLM's format so `llm watch`'s `FLM_RE` parses it, then extras:
  `Request done: prompt N tokens (X cached) (prefill S s, T tok/s), generated G tokens (decode S s, T tok/s),
  kv U/M, model NAME, draft on, accepted A/P (Q%), id ID` (`draft off` without a drafter or when the
  governor kept it off). N is the whole prompt, prefill tok/s counts the uncached part; kv U = prompt +
  generated, M = context size.
- Reasoning effort precedence: request `reasoning_effort` > `chat_template_kwargs.reasoning_effort` >
  `chat_template_kwargs.enable_thinking` (high/off) > the model's default. OpenAI names map onto Qwen 4's
  levels: none/minimal -> off, medium -> high; unknown values are a 400.
- Streaming tool calls checked live (OpenCode-style tools): two parallel calls get indices 0 and 1 and
  their own ids; a 3,256-character argument streams as valid JSON; finish_reason tool_calls.
- Anthropic Messages API: `POST /v1/messages` (and `/v1/messages/count_tokens`), in `lib/citron/anthropic.rb`
  over the chat pipeline. System (string, blocks, and Claude Code's mid-conversation system messages),
  text and image blocks, tool_use / tool_result, thinking blocks from the reasoning, streaming events
  (message_start, content blocks with thinking/text/input_json deltas, message_delta, message_stop).
  Effort: thinking.enabled budget <= 2048 -> low else high; disabled -> off; adaptive keeps the model's
  default unless output_config.effort is given (max -> xhigh). tool_choice any/tool act like auto.
  - Prompt-cache fidelity for Claude Code (checked with Claude Code 2.1.316, `ANTHROPIC_BASE_URL`): its
    first system block, `x-anthropic-billing-header: ...cch=<hash>`, changes per request and is dropped;
    a thinking block's signature carries its text (`citron1:` + deflate/base64), so with
    `display: "omitted"` the client still returns the exact turn. Result: turns after the first reuse
    the whole conversation (19,871 of 19,944 tokens cached, prefill 0.9 s instead of ~21 s).
  - Claude Code needs `ANTHROPIC_MODEL` (and `ANTHROPIC_SMALL_FAST_MODEL`) set to a served name with a
    config; its system prompt and tools are ~17.5K tokens, so give that model a context of 64K.

## Tool calls straight from the reasoning (2026-12-14)

- Open WebUI (native function calling, qwen4, effort high): after a tool result, the follow-up request
  (2,543 tokens, 2,168 cached) generated only 64 tokens, the tool call itself, and the client got it as raw
  `<tool_call>…</tool_call>` text. The prompt opens the reasoning (`<think>`), and the model called the tool
  without writing `</think>`; the server recognized `<tool_call>` only after `</think>`, so the call went
  out as reasoning text. The parser itself was fine: the exact body parses with newlines, spaces or no
  whitespace between the tags, and with an object value (`__labels`).
- Fix: `<tool_call>` ends the reasoning like `</think>`. Also, a one-line parameter value is stripped of
  surrounding spaces (the spaced layout gave `" Local LLM essay "`); multi-line values keep their whitespace.
- Tests: three layouts (call from reasoning; after `</think>` with spaces; with newlines), each after a tool
  result with an object argument, through OpenAI chat and `/v1/messages`, streaming and not (12 cases).
  At temperature 0 the live repro reasons first and calls correctly; the failure needs sampling.

## Desktop stutter (2026-12-14)

- GNOME runs on the same iGPU. Measured with `diagnostics/frame-probe` (GTK 4 frame clock, 60 Hz) during
  the 49K-token prefill and an 800-token DFlash2 decode, balanced profile, table in BENCHMARKS-880M.md.
- Finding: on the graphics queue the compositor's work waits behind every job Citron has queued, not
  only the running one. Today's build froze the desktop for each whole 4096-token batch (7–8 s). Shorter
  jobs did not help there, because a batch's jobs are all queued at once (80 ms jobs: one 97 s freeze);
  one job in flight removed the freezes but left ~15 fps. A compute-only queue is a separate hardware
  ring: the compositor's graphics run alongside, ~60 fps even with ~1 s jobs.
- Default on integrated GPUs: compute-only queue, normal priority, jobs of at most 150 ms (prefill −7%,
  longest frame 71 ms). LOW global priority (`VK_KHR_global_priority`) is accepted by RADV but measured
  worse (a ~1 s hitch in both low-priority runs, prefill −11.5%, DFlash2 −8%), so it is opt-in only.
- Jobs: prompt schedules are recorded in segments (a new command buffer every 4 joined dispatches on the
  880M, `segment_dispatches`; +0.2 GiB of GTT), each with start/end timestamps. A submission packs
  consecutive segments up to the budget by their last measured durations; an unmeasured segment goes
  alone. Packing by segment count failed: segments vary 10x.
- Single dispatches set the floor: at 4096 tokens the PLE layer's half-plane projection took 193 ms and
  gated sparse attention up to 98 ms. They are split into 512-token pieces (`split_tokens`), like the
  DeltaNet scan: per-token base pointers move, results are bit-identical.
- The pacer now picks the widest schedule whose longest measured segment fits the budget (estimated from
  the longest segment per token for widths not yet run); it settles at 1024-token batches at 80–150 ms.
- Compute queue cost: plain decode none; DFlash2 summary benchmark about −2% (62.6/62.1 vs 61.4/60.6).

## Prefill timing noise

- Wall-clock prefill varies ±25% between identical runs; GPU time per batch varies ±5%. The difference is
  host-side (n-gram rows read from ntfs-3g, page cache). Goal 3: look at overlapping or prefetching the
  n-gram rows of batch k+1 while batch k runs, and at keeping the table on a faster filesystem.

## Speed (goal 3)

- Decode is near the memory ceiling: dense weights 1825 MiB per token in ~24.3 ms (~79 GB/s of ~90
  measured), routed experts 361 MiB in 6.4 ms. Verification (8 rows) runs its dense part at ~61 GB/s.
- `lib/citron/tuning.rb`: GPU-specific shapes (DEFAULTS = what the kernels were written for; per-device
  entries; `CITRON_TUNE=key=value,...` overrides). `diagnostics/sweep-tuning` measures them:
  - decode: `--model M --expect build/iterate/base-ord.txt` (matvec_wave, matvec_lanes);
  - verification: add `--draft D --limit 512 --expect build/iterate/base-dflash.txt` (verify_lanes);
  - prefill: `--prefill rfc.prompt` (delta_tokens; wall time, alternate runs).
  Re-run all three after the ntfs3 switch and on Linux 7.4 (AMD PerfOpt).
- Kept: `delta_tokens: 256` for the 880M. A DeltaNet prefill scan longer than ~1024 tokens stops fitting
  the caches (2048 tokens: 2.2x the per-token cost of 1024); split scans are bit-identical.
- 880M default from 2026-12-14 morning to evening (reverted, see the open issue below; the default is now
  upstream's shapes plus delta_tokens 256): 64 lanes per row in the decode matrix-vector kernel,
  wave64 required (+2.3% decode). The reduction order changes, so temperature-0 output differs from
  upstream wherever two tokens are nearly tied. First differing output token (re-tokenized outputs):
  summary prompt token 19 (upstream " on", 880M " (~"); DFlash2 summary token 58 (" via" vs " with");
  code prompt token 28 ("require" vs "class"); RFC 32-token answer identical.
- Open issue: 64 lanes in verification (`verify_lanes=64`, tile_prompt with 8 tokens per tile) makes
  DFlash2 output vary between runs (4 runs, 4 outputs), also with wave64 required; 32 lanes, and
  `exact`, are deterministic. Cause not found (the compact-format loaders index by block, no shuffles).
  It is not in the 880M default; its "+2.3% DFlash2" was measured on that faulty path. The first
  880M references saved DFlash2 outputs of it; they were re-saved and reproduce (3 models, twice each).
- Open issue (2026-12-14): the 64-lane decode kernel's temperature-0 output changes across reboots
  (stable within a boot; same commit, clean rebuild with byte-identical SPIR-V, same Mesa 26.3.2 and kernel).
  The summary and code references for the 880M default no longer reproduce; `exact` does. Together with
  the verify_lanes=64 nondeterminism this suggests undefined behaviour in tile_matvec with 64 lanes
  (wave64), not reduction order. On ntfs3 its speed gain is gone (decode 32.5–33.3 vs exact 33.8 tok/s).
- 2026-12-14: one temperature-0 run (Swift, 49K RFC prompt, default shapes) produced token id 0xFFFFFFFF
  (argmax over invalid logits) and crashed in `Vocab.eog?`; not reproduced in two reruns (the machine had
  suspended/resumed ~30 min before). The cause is open; the handling is fixed: candidates are checked where
  they are read (verifier head: server decode and DFlash2 verification; the drafter lattice; the CLI), and an
  invalid id, a NaN logit or a non-finite top logit raises `Compute::InvalidOutput`, a `DeviceLost`
  subclass: logged, GPU state rebuilt, the request retried once if nothing was sent, else ended with an
  error naming the fault. `/health` reports `invalid_outputs`. Checked live with
  `CITRON_DEBUG_INVALID_OUTPUT=1` (retried, answered) and `=8` (15 tokens streamed, then the error).
- Pipelines with 64 lanes per row now require subgroup size 64 (`add_wave64_variant`): without a
  required size Vulkan may pick one per dispatch.
  - References: `test/reference-880m/base/*.txt` (880M default) and `test/reference-880m/base/exact/*.txt`
    (upstream-identical). `diagnostics/check-880m --models-dir DIR --rfc rfc9113.txt [--exact]` runs the
    four checks; `--save` replaces the references after an intended change.
  - Opt out: `CITRON_TUNE=exact` (no device entry: upstream shapes and output; more keys may follow,
    e.g. `exact,delta_tokens=256`, which stays bit-identical).
- Dead ends: a specialization-constant workgroup size (`local_size_x_id`) gave wrong output on RADV
  (every row reduction broke); a `row >= p.rows` bound in tile_matvec broke the drafter and prefill (callers
  use that operand differently); wave64 alone, and 8/16 lanes per row, gained nothing.
- Prefill GPU profile, last 2048-token batch at ~47K tokens (`CITRON_PROFILE_PROMPT_MODE=28`): after the
  split, backbone_wmma 784 ms, routed_wmma 631, cutoff_prompt 406, sparse_gated 377, delta_wave 251; the
  dense WMMA reaches ~10 TFLOPS. IQ-format experts use matrix cores only in graphs of batch >= 4096.
- DFlash2 round: ~65 ms GPU (draft ~9 ms: vocabulary projection 4.4 ms at the ceiling), ~12 ms host, of
  which ~11 ms reading 128 n-gram rows through ntfs-3g (~1% Ruby). Re-measure on ntfs3.
- ntfs-3g drops a file's page cache whenever a process opens it: every run reads the n-gram table cold.

## Tooling

- `rake test`: upstream's tests use `minitest/mock`, which on Minitest 6 is the separate gem minitest-mock
  (plus drb). Neither is installed system-wide here; the rebuild used unpacked copies via `RUBYLIB`.

## Long-prompt references and the batch plan (2026-12-19)

- On the rebuild over upstream `ad5f81d`, `check-880m --model swift rfc` differed from its reference at the very
  first token: the reference starts `1. **Multiplexing.**`, the new build `**1. Multiplexing (Sections 2, 5, …`.
  The other 15 references (base, base `--exact`, Swift ord/dflash/code, SC117) matched.
- Cause: the first token of the 49K RFC prompt is a near-tie for Swift, and it flips with the prefill batch plan
  (prompt split into batches of different widths, so different floating-point accumulation). The old reference
  was saved by the previous port, whose pacer chose `1x256 63x768 1x512 1x128 1x18` for Swift. The new build
  paces over upstream's widths (2048/1024/512/256/128; there is no 768 slot) and runs
  `2x256 23x2048 1x1024 1x512 1x128 1x18`.
- Proof: with the same plan (`CITRON_MAX_PREFILL_BATCH=256`, `192x256 1x128 1x18`) the old and new builds are
  byte-identical (`**1.`), and the new build's uncapped output equals its capped one. Not caused by upstream's
  overlapping-temporaries fix (b88ec9e).
- `test/reference-880m/swift/rfc.txt` was re-saved from the new build's uncapped output; it now corresponds to the
  upstream width plan. `check-880m` prints each test's batch plan so a future mismatch can be told apart.

## Rebuild on upstream `ad5f81d` (2026-12-19)

- Rebuilt from upstream `ad5f81d` by replaying the `radeon-igpu` branch, not merged: native code by 3-way merge
  (compute.c: upstream's GPU ranking extended with STRIX/KRACKAN and the `CITRON_ANY_GPU` override; our
  heap-size fallback kept), Ruby ported onto upstream's structure.
- Taken from upstream instead of ours: images (above), the chat message tokenizer (`Chat.tokens`), the
  `--cache-size` name (`--cache-ram` kept as an alias), `--model-id` (replaces `CITRON_MODEL_ID`), test doubles
  (`minitest/mock` instead of test/stub.rb), and upstream's overlapping-temporaries fix (b88ec9e).
- Dropped: the old check that refused `<|image_pad|>` written as text (upstream's tokenizer never makes that
  token from text; a test covers it).
- Fixed upstream on the way: chat.rb required the base64 gem, not a default gem on Ruby 3.4 (the server did not
  load).
- Kept as ours: GTT allocation fallback, device-loss and invalid-output recovery, compute queue, segmented jobs
  and the pacer (now on upstream's slots), token splits (DeltaNet 256, PLE half-plane and gated sparse 512),
  n-gram prefetch, the DFlash2 governor, `--config` with hot swap, `/v1/messages`, the "Request done" log line,
  effort aliases, tool calls from the reasoning, http(s) image URLs.
- Outputs: every 880M reference reproduced except Swift's 49K RFC answer (see "Long-prompt references and the
  batch plan"). Speeds equal or slightly above the previous port; BENCHMARKS-880M.md has the comparison.

## Block prefill vs token-by-token prefill (2026-12-22)

Checked while porting upstream `f1b739e` (server remainders in powers of two), because short chat answers
changed wording after a few tokens. Harmless and upstream's design, not a bug.

- Measured: next-token logits of the full vocabulary (verifier head, `Qwen4Verifier#audit_logits`) after
  the same real-text prompt (12 slices of RFC 9113, 40–511 tokens) was prefilled three ways: A = the server's
  tail schedules (powers of two), B = 32-row steps then single tokens (the server before the port), C = token
  by token. Logits were turned into log-probabilities (removes any constant offset).
- Result, identical with `CITRON_TUNE=exact` (so not the 880M settings):

  | vs token by token | mean \|Δ log p\| over C's top 20 | mean KL(C‖X) | top-1 agrees | max \|Δ log p\| |
  |---|---:|---:|---:|---:|
  | A, powers of two | 0.49 | 0.052 nats | 9/12 | 5.2 |
  | B, 32-row steps | 0.51 | 0.076 nats | 9/12 | 5.2 |
  | A vs B | 0.50 | 0.097 nats | 11/12 | 4.5 |
  | C, run again | 0 | 0 | 12/12 | 0 |

  Every plan is deterministic; any two plans differ by about the same amount. (A first look reported "mean
  1.8 / max 4.3": that was the largest raw-logit difference over all 248,320 entries per prompt, without
  offset removal, averaged over prompt lengths, and not comparable to these numbers.)
- Where it starts (recurrent states and K/V caches after prefill, relative L2 vs C, 128-token prompt): layer
  0's DeltaNet state differs by 5.9e-4 for A (one 128-row block) and 9e-8 for B; by layer 3 both are at
  ~1e-2, by layer 12 ~5e-2. The 32-row schedule uses per-row FP32 kernels like decode (`tile_prompt`, the
  sequential `qwen4_delta_prompt`, `qwen4_expert_prompt`); schedules of 128 rows and more switch at layer 0's
  first matrix operations to the matrix-core kernels with FP16 operands (`*_wmma`), the int8-dot mixer-down and
  the chunked DeltaNet scan (`qwen4_delta_wave`). That first difference is FP16 rounding size (2^-11 ≈ 4.9e-4).
- Why it grows: 40 layers of recurrent state, K/V caches re-quantized to 8 bits, and discrete choices (8 of
  256 experts per token, the sparse indexer's top-k) turn small differences into different selections; B's
  1e-7 at layer 0 reaches 7e-3 by layer 2 the same way.
- Upstream: the same kernels and selection rules (this branch changes only `tile_matvec`'s lane count, whose
  default is upstream's), so upstream prefill output depends on the batch widths in the same way. The size is
  comparable to Citron vs llama.cpp under teacher forcing (top-1 59–62/64, see BENCHMARKS-880M.md).
- Consequence: temperature-0 output can change wherever a prompt is split differently (batch plan, server tail
  widths, cache reuse boundaries); check-880m's one-shot plans are unaffected by the port.

## Greedy DFlash2 vs plain decoding (2026-12-22)

Result: greedy DFlash2 output is not bit-identical to plain greedy decoding. About 3% of tokens differ, mostly
near-ties, with every drafter. The 40-question check below finds no large accuracy drop.

Diagnosis (RadixArk drafter, exact token ids): not a verification, rollback or commit bug. Re-verifying from a
clean state picks plain decoding's token, and rejected drafts leave no trace in the state. The verify rows and
the decode step agree to FP32 rounding (~1e-7), but those differences sometimes cross a discrete boundary (int8
activation rounding, the top-8 expert choice). The DeltaNet recurrent state then carries the difference forward.
Run-to-run variation comes from upstream's `DFlash2::AdaptiveWindow`, which picks greedy draft lengths from
wall-clock timings; `--no-dflash2-adaptive` makes runs repeatable. Making the output identical would need
verification kernels with the decode path's exact reduction order and quantization. Upstream's `benchmark.md`
reports byte-identical output on its GPU; that does not hold on the 880M.

Emitted token vs the top choice of a clean token-by-token replay (2,044 tokens, temperature 0, thinking on):

| Path | not the replay's top | by > 0.5 nats | by > 1.0 nats |
|---|---:|---:|---:|
| DFlash2, adaptive on | 3.4% | 0.7% | 0.3% |
| DFlash2, adaptive off | 3.4% | 1.2% | 0.4% |
| plain decoding | 0 | 0 | 0 |

Quality: 20 maths questions with exact answers and 20 small Python functions with tests. Temperature 0,
thinking on, 8,192-token limit, nothing truncated.

| Path | correct | maths | code | tok/s |
|---|---:|---:|---:|---:|
| plain decoding | 40/40 | 20/20 | 20/20 | 33.2 |
| DFlash2, RadixArk | 39/40 | 20/20 | 19/20 | 75.1 |
| DFlash2, DBlaze-FT | 40/40 | 20/20 | 20/20 | 74.4 |

Only `roman_to_int` changed (RadixArk mapped "IV" to 5). 40 questions can only reveal a large drop.

Drafters: tokens / decode time vs RadixArk. Each drafter and category got a fresh server, in rotated order.
Each category had 3 prompts, each run at temperature 0 and at 1.0 with seeds 11 and 22 (800 tokens, thinking
on). The score weights coding 75% and English 25%.

| Category | plain | RadixArk | incoai | DBlaze-FT |
|---|---:|---:|---:|---:|
| write code | −22.1% | 41.9 tok/s | −1.1% | +1.2% |
| edit code | −28.3% | 45.6 tok/s | −2.2% | −0.5% |
| coding agent (tool calls) | −16.3% | 39.8 tok/s | +1.0% | +27.2% |
| English | −6.3% | 34.8 tok/s | −1.6% | −1.0% |
| 30K-token code context (t=0 only) | −39.1% | 52.7 tok/s | −2.6% | −0.2% |
| score | −18.2% | 0 | −1.0% | **+6.7%** |

DBlaze-FT's agent gain comes from sampling: at temperature 1.0 the governor turned drafting off for 12% of its
agent tokens, against 85% for RadixArk and 88% for incoai. With sampling, no drafter beats plain decoding on
English (32.0–32.6 vs 32.7 tok/s).
