module Citron
  # Benchmarks on the 880M are comparable only within one platform power profile
  # (BENCHMARKS-880M.md uses "balanced"). Tools that record numbers state the
  # profile first and refuse to run under another one.
  module PowerProfile
    PATH = '/sys/firmware/acpi/platform_profile'
    REQUIRED = 'balanced'

    def self.current = File.exist?(PATH) ? File.read(PATH).strip : nil

    # A line for the top of a log; aborts unless the profile is REQUIRED. Machines
    # without ACPI platform profiles are not checked.
    def self.check!
      profile = current
      if profile && profile != REQUIRED
        abort "Power profile is #{profile}; benchmarks are recorded only in #{REQUIRED} (BENCHMARKS-880M.md). " \
              "Switch it back and rerun."
      end
      "power profile: #{profile || 'unknown (no ACPI platform profile)'}"
    end
  end
end
