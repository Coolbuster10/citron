require 'minitest/autorun'
require_relative '../lib/citron/prefill_pacer'

class PrefillPacerTest < Minitest::Test
  SCHEDULES = [[4096,1],[3968,25],[2048,28],[1024,26],[512,29],[256,27],[128,30],[32,14],[1,0]].freeze   # upstream's slots
  UNMEASURED = ->(_) { nil }

  def test_starts_at_256_then_estimates_wider_schedules_from_the_longest_segment
    pacer = Citron::PrefillPacer.new(0.080)
    assert_equal [256,27,80], pacer.choose(SCHEDULES, 100_000, UNMEASURED)
    assert_in_delta 0.150, Citron::PrefillPacer.budget              # the default
    pacer.record(256, 0.004)                                      # 16 us per token
    assert_equal 4096, pacer.choose(SCHEDULES, 100_000, UNMEASURED).first   # 66 ms estimated
    pacer.record(4096, 0.12)                                      # but 120 ms measured
    measured = ->(mode) { mode == 1 ? 0.12 : nil }
    assert_equal 2048, pacer.choose(SCHEDULES, 100_000, measured).first     # 2048 estimated at 60 ms
  end

  def test_measured_segments_decide_once_a_schedule_has_run
    pacer = Citron::PrefillPacer.new(0.050)
    pacer.record(256, 0.004)
    measured = ->(mode) { {1=>0.07, 28=>0.04}[mode] }
    assert_equal [2048,28,50], pacer.choose(SCHEDULES, 100_000, measured)
  end

  def test_fits_the_remaining_tokens
    pacer = Citron::PrefillPacer.new(0.080)
    pacer.record(256, 0.001)
    assert_equal 3968, pacer.choose(SCHEDULES, 4000, UNMEASURED).first
    assert_equal 32, pacer.choose(SCHEDULES, 100, UNMEASURED).first
    assert_equal 1, pacer.choose(SCHEDULES, 31, UNMEASURED).first
    assert_nil pacer.choose([[4096,1]], 100, UNMEASURED)
  end

  def test_a_fault_halves_the_ceiling
    pacer = Citron::PrefillPacer.new(0.080)
    pacer.record(256, 0.001)
    assert_equal 4096, pacer.choose(SCHEDULES, 100_000, UNMEASURED).first
    pacer.shrink
    assert_equal 2048, pacer.choose(SCHEDULES, 100_000, UNMEASURED).first
    pacer.shrink
    assert_equal 1024, pacer.choose(SCHEDULES, 100_000, UNMEASURED).first
  end

  def test_budget_comes_from_the_environment
    ENV['CITRON_MAX_JOB_MS'] = '50'
    assert_in_delta 0.050, Citron::PrefillPacer.budget
    ENV['CITRON_MAX_JOB_MS'] = '0'
    assert_raises(ArgumentError) { Citron::PrefillPacer.budget }
  ensure
    ENV.delete('CITRON_MAX_JOB_MS')
  end
end
