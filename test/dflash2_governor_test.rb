require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class DFlash2GovernorTest < Minitest::Test
  SEGMENT = Citron::DFlash2::Governor::SEGMENT

  # Decode one segment at the given speed in whatever mode the governor picks.
  def segment(governor, draft:, plain:)
    drafting = governor.draft?
    governor.record(drafting, SEGMENT, SEGMENT/(drafting ? draft : plain))
    drafting
  end

  def modes(governor, n, **speeds) = Array.new(n) { segment(governor, **speeds) }

  def test_turns_drafting_off_when_plain_decode_is_faster_and_probes_back
    log = []
    governor = Citron::DFlash2::Governor.new(log: log.method(:<<))
    used = modes(governor, 26, draft: 22.0, plain: 30.0)
    assert_equal [true,false],used.first(2)
    assert_equal 2,used.count(true)                     # the first segment and one probe
    assert_match(/drafting off .*drafting 22\.0 tok\/s, plain 30\.0/,log.find { |m| m.include?('faster') })
  end

  def test_keeps_drafting_while_it_pays_and_recovers_after_a_slow_stretch
    governor = Citron::DFlash2::Governor.new(log: ->(_) {})
    used = modes(governor, 24, draft: 50.0, plain: 30.0)
    assert_equal 22,used.count(true)                    # one plain measurement, one probe
    used = modes(governor, 60, draft: 20.0, plain: 30.0)
    assert_operator used.count(false),:>=,50
    used = modes(governor, 60, draft: 60.0, plain: 30.0)
    assert_operator used.count(true),:>=,45
  end

  def test_probes_back_off_while_they_confirm_the_choice
    governor = Citron::DFlash2::Governor.new(log: ->(_) {})
    used = modes(governor, 300, draft: 22.0, plain: 30.0)
    probes = used.each_index.select { |i| i > 0 && used[i] }
    assert_equal [12,37,86,135,184,233,282],probes      # gaps 24, then 48
  end

  def test_ignores_steps_forced_by_the_context_limit
    governor = Citron::DFlash2::Governor.new(log: ->(_) {})
    governor.record(false, SEGMENT*4, 0.1)
    assert_equal({true=>nil,false=>nil},governor.rates)
    assert governor.draft?
  end
end
