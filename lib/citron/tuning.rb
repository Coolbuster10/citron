module Citron
  # Kernel shapes that depend on the GPU. DEFAULTS are the shapes the kernels were
  # written for (RX 7900 XTX); a device entry overrides some of them, and
  # CITRON_TUNE=key=value,... overrides both, which is how diagnostics/sweep-tuning
  # re-measures them after a kernel, driver or firmware update. CITRON_TUNE=exact
  # drops the device entry: the upstream shapes, whose output matches upstream bit
  # for bit (more keys may follow, e.g. exact,delta_tokens=256).
  module Tuning
    DEFAULTS = {
      matvec_wave: 32,     # subgroup size of the decode matrix-vector kernel (tile_matvec)
      matvec_lanes: 32,    # its lanes per row for rows longer than 512 columns
      verify_lanes: 32,    # the same for tile_prompt (8 tokens per tile: verification)
      delta_tokens: 0,     # most prompt tokens per DeltaNet scan dispatch (0: the whole batch)
      split_tokens: 0,     # most tokens per dispatch of the largest independent-token kernels (0: all)
      segment_dispatches: 16  # integrated GPUs: prompt schedules start a new command buffer every N dispatches
    }.freeze

    # Measured with diagnostics/sweep-tuning (see BENCHMARKS-880M.md).
    DEVICES = {
      # DeltaNet scans in 256-token dispatches: 2048-token prefill batches 5015 -> 4242 ms,
      # bit-identical. The matrix-vector kernels keep upstream's shapes: 64 lanes per row
      # (matvec_wave=64,matvec_lanes=64 / verify_lanes=64) is an unsupported opt-in whose
      # output is not reproducible (NOTES-880M.md).
      /Radeon (880M|890M)/ => {delta_tokens: 256, split_tokens: 512, segment_dispatches: 4}
    }.freeze

    def self.for(device)
      settings = ENV.fetch('CITRON_TUNE', '').split(',')
      exact = settings.delete('exact')
      device_entry = exact ? {} : DEVICES.find { |pattern,_| pattern.match?(device.to_s) }&.last || {}
      DEFAULTS.merge(device_entry).merge(overrides(settings)).tap { |t| validate(t) }
    end

    def self.overrides(settings)
      settings.to_h do |pair|
        key, value = pair.split('=', 2)
        raise ArgumentError, "CITRON_TUNE: unknown key #{key}" unless DEFAULTS.key?(key&.to_sym)
        [key.to_sym, Integer(value)]
      end
    end

    def self.validate(t)
      raise ArgumentError, 'matvec_wave must be 32 or 64' unless [32,64].include?(t[:matvec_wave])
      raise ArgumentError, 'matvec_lanes must be 8, 16, 32 or 64 and fit the wave' unless [8,16,32,64].include?(t[:matvec_lanes]) && t[:matvec_lanes] <= t[:matvec_wave]
      raise ArgumentError, 'verify_lanes must be 8, 16, 32 or 64' unless [8,16,32,64].include?(t[:verify_lanes])  # tile_prompt runs wave64
      raise ArgumentError, 'delta_tokens must be 0 or a positive multiple of 4' unless t[:delta_tokens] >= 0 && (t[:delta_tokens] % 4).zero?
      raise ArgumentError, 'segment_dispatches must be positive' unless t[:segment_dispatches].positive?
      raise ArgumentError, 'split_tokens must be 0 or a positive multiple of 8' unless t[:split_tokens] >= 0 && (t[:split_tokens] % 8).zero?
    end
  end
end
