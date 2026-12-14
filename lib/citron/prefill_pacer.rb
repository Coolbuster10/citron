module Citron
  # Paces prompt batches on integrated GPUs, which share the GPU with the desktop
  # compositor: no GPU job should hold the GPU longer than a short budget (the
  # compositor waits behind it), and none may come near the kernel's 2 s timeout.
  #
  # Each width's prompt schedule is recorded in segments of a few dispatches, and
  # each segment's GPU time is measured every run. The native submission packs
  # consecutive segments into jobs of at most the budget. The pacer picks the
  # widest schedule whose longest segment fits the budget: measured once that
  # width has run, otherwise estimated from the longest segment per token seen so
  # far. Wide batches stay efficient; only the jobs are short. It starts at 256
  # tokens and climbs from there.
  class PrefillPacer
    DEFAULT_JOB_MS = 150   # measured on the 880M: prefill -7%, desktop smooth (compute queue)
    FLOOR = 256       # always allowed; the first measurement

    # CITRON_MAX_JOB_MS: the per-job budget in milliseconds.
    def self.budget
      ms = ENV.fetch('CITRON_MAX_JOB_MS', DEFAULT_JOB_MS).to_f
      raise ArgumentError, 'CITRON_MAX_JOB_MS must be between 1 and 1000' unless ms.between?(1, 1000)
      ms / 1000
    end

    attr_reader :budget

    def initialize(budget = PrefillPacer.budget)
      @budget = budget
      @segment_per_token = @ceiling = @last = nil
    end

    # schedules: recorded [width, mode] pairs; longest: mode => longest measured
    # segment in seconds (nil if that schedule has not run). Returns
    # [width, mode, job budget in ms] for the widest schedule that fits the
    # remaining tokens and the budget, or nil if none fits.
    def choose(schedules, remaining, longest)
      fitting = schedules.select { |width,_| width <= remaining }
      width, mode = fitting.select { |w,m| allowed?(w, longest.(m)) }.max_by(&:first) || fitting.min_by(&:first)
      return unless width
      @last = [width, mode]
      [width, mode, (@budget * 1000).ceil]
    end

    # longest: the longest segment of the batch just run, in seconds.
    def record(width, longest)
      return unless longest&.positive? && width >= FLOOR   # small widths carry fixed overheads
      rate = longest / width
      @segment_per_token = @segment_per_token ? [rate, @segment_per_token].max : rate
    end

    # After a fault, stay below the width that was running.
    def shrink
      @ceiling = [(@last&.first || FLOOR*2) / 2, FLOOR].max
    end

    private

    def allowed?(width, measured)
      return true if width <= FLOOR
      return false if @ceiling && width > @ceiling
      estimate = measured&.positive? ? measured : @segment_per_token && @segment_per_token * width
      estimate ? estimate <= @budget : false
    end
  end
end
