module Citron
  # Chooses each prompt batch's width so that no GPU job runs near the kernel's
  # timeout (amdgpu lockup_timeout: 2 s by default), whatever the GPU's speed.
  # A prompt batch is one job per layer group. The pacer times every batch and
  # predicts the slowest job of a wider one from the latest cost per token and
  # the largest group's share of the layers: the cost hardly changes with
  # position, and wider batches are never costlier per token. It starts at 256
  # tokens and climbs from there.
  class PrefillPacer
    JOB_BUDGET = 1.0  # seconds per job: half the default timeout
    MARGIN = 1.25     # work outside the layers, uneven layer costs
    FLOOR = 256       # always allowed; the first measurement

    # The slowest job's fraction of a prompt batch, from the groups' layer counts.
    def self.share(graphs)
      counts = graphs.map(&:layer_count)
      counts.max.fdiv(counts.sum)
    end

    def initialize
      @seconds_per_token = @ceiling = @last = nil
    end

    # schedules: recorded [width, mode] pairs. Returns the widest one that fits in
    # the remaining tokens and the budget, or nil if none fits.
    def choose(schedules, remaining, share)
      fitting = schedules.select { |width,_| width <= remaining }
      @last = fitting.select { |width,_| allowed?(width, share) }.max_by(&:first) || fitting.min_by(&:first)
    end

    # Small widths carry fixed overheads that would overstate the cost per token.
    def record(width, seconds)
      @seconds_per_token = seconds / width if width >= FLOOR
    end

    # After a lost device, stay below the width that was running.
    def shrink
      @ceiling = [(@last&.first || FLOOR*2) / 2, FLOOR].max
    end

    private

    def allowed?(width, share)
      return true if width <= FLOOR
      return false if !@seconds_per_token || (@ceiling && width > @ceiling)
      @seconds_per_token * width * share * MARGIN <= JOB_BUDGET
    end
  end
end
