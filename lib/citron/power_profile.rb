module Citron
  # Benchmarks on the 880M are comparable only within one platform power profile
  # (BENCHMARKS-880M.md uses "balanced"). Tools that record numbers state the
  # profile first and refuse to run under another one; CITRON_BENCH_PROFILE names
  # another profile to record in on purpose (e.g. performance, plugged in).
  module PowerProfile
    PATH = '/sys/firmware/acpi/platform_profile'
    REQUIRED = ENV.fetch('CITRON_BENCH_PROFILE', 'balanced')

    def self.current = File.exist?(PATH) ? File.read(PATH).strip : nil

    # A line for the top of a log; aborts unless the profile is REQUIRED. Machines
    # without ACPI platform profiles are not checked.
    def self.check!
      profile = current
      if profile && profile != REQUIRED
        abort "Power profile is #{profile}; benchmarks are recorded only in #{REQUIRED} (BENCHMARKS-880M.md). " \
              "Switch it back and rerun (or set CITRON_BENCH_PROFILE=#{profile} to record in it on purpose)."
      end
      "power profile: #{profile || 'unknown (no ACPI platform profile)'}"
    end
  end
end
