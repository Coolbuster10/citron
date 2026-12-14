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

## Tooling

- `rake test` needs minitest 5 (minitest 6 removed `stub`); it is not installed system-wide here.
  This session used an unpacked copy via `RUBYLIB`.
