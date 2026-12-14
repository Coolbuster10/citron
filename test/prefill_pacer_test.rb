require 'minitest/autorun'
require_relative '../lib/citron/prefill_pacer'

class PrefillPacerTest < Minitest::Test
  SCHEDULES = [[4096,1],[2048,28],[1024,27],[512,26],[256,25],[128,20],[32,14],[1,0]].freeze

  def width(pacer, remaining = 100_000) = pacer.choose(SCHEDULES,remaining,0.2).first

  def test_starts_at_256_and_climbs_to_the_widest_batch_within_budget
    pacer = Citron::PrefillPacer.new
    assert_equal 256,width(pacer)
    pacer.record(256,0.7)                  # 880M, five groups: 2.7 ms/token * 1024 * 0.2 * 1.25 = 0.7 s
    assert_equal 1024,width(pacer)
    pacer.record(256,0.02)                 # a fast GPU takes the full width
    assert_equal 4096,width(pacer)
  end

  def test_fits_the_remaining_tokens_and_ignores_small_batches
    pacer = Citron::PrefillPacer.new
    pacer.record(256,0.02)
    assert_equal 2048,width(pacer,4000)
    pacer.record(32,10.0)
    assert_equal 32,width(pacer,100)
    assert_equal 1,width(pacer,31)
    assert_nil Citron::PrefillPacer.new.choose([[4096,1]],100,0.2)
  end

  def test_share_is_the_largest_groups_fraction_of_the_layers
    groups = [8,4,4,8,16].map { |n| Struct.new(:layer_count).new(n) }
    assert_in_delta 0.4,Citron::PrefillPacer.share(groups)
  end

  def test_a_lost_device_halves_the_ceiling
    pacer = Citron::PrefillPacer.new
    pacer.record(256,0.02)
    assert_equal 4096,width(pacer)
    pacer.shrink
    assert_equal 2048,width(pacer)
    pacer.shrink
    assert_equal 1024,width(pacer)
  end
end
