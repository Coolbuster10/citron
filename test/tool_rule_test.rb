require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron'
require_relative '../lib/citron/chat'

# Which tokens may stand in a tool call. Tokens here: 1 <tool_call>, 2 </tool_call>, 3 the end, the others bytes.
class ToolRuleTest < Minitest::Test
  TOOLS = [{'type' => 'function', 'function' => {'name' => 'run', 'parameters' => {'type' => 'object', 'required' => ['script'], 'properties' => {
    'script' => {'type' => 'string'}, 'wait' => {'type' => 'integer'}, 'mode' => {'type' => 'string', 'enum' => %w[fast faster]},
    'list' => {'type' => 'array', 'items' => {'type' => 'object', 'properties' => {'a' => {'type' => 'boolean'}}, 'required' => ['a']}}}}}},
           {'type' => 'function', 'function' => {'name' => 'runs'}}].freeze

  def with_vocab(&) = Citron::Vocab.stub(:piece, ->(_, id) { id.chr }) { Citron::Vocab.stub(:eog?, ->(_, id) { id == 3 }, &) }
  def rule = Citron::Chat.new([{'role' => 'user', 'content' => 'x'}], TOOLS, 'auto').rule(nil, 1, 2)
  def after(text, from = rule) = [1, *text.bytes].reduce(from) { |r, id| r.after(id) || (return nil) }
  def call(*params, name: 'run') = "\n<function=#{name}>\n#{params.map { |k, v| "<parameter=#{k}>\n#{v}\n</parameter>\n" }.join}</function>\n"

  def test_calls_that_can_be_run
    script = "return [...document.querySelectorAll('.a')].map(s=>`\"${s}\\\\n\"`) < 3 </param> <b>\n\n  é😀"
    with_vocab do
      [call(['script', script]), call(['wait', 12], ['script', 'x']), call(['mode', 'fast'], ['script', '']), call(['mode', 'faster'], ['script', 'a']),
       call(['script', 'a'], ['list', '[{"a": true}, {"a":false}]']), call(['anything', 'x'], name: 'runs'), call(name: 'runs'),
       ' <function=run> <parameter=wait> 3 </parameter> <parameter=script> x </parameter> </function> '].each do |text|
        state = after(text)
        assert state, text
        assert_nil state.after(3)
        refute state.after(2).inside?, text
        assert Citron::Chat.new([{'role' => 'user', 'content' => 'x'}], TOOLS, 'auto').parse_call(text), text
      end
    end
  end

  def test_calls_that_cannot_be_run
    with_vocab do
      ['return 1', call(name: 'walk'), call, call(['wait', 3]), call(['script', 'a'], ['script', 'b']), call(['skript', 'a']), call(['wait', 'soon']), call(['wait', '1.5']),
       call(['mode', 'slow']), call(['list', '[{}]']), "\n<parameter=script>", "\n<function=run>\nscript"].each { |text| assert_nil after(text), text }
      open = after("\n<function=run>\n<parameter=script>\nreturn 1")
      assert_nil open.after(2) # the parameter is open
      assert_nil open.after(3)
      assert_same rule.class, (free = rule).after(65).class
      assert_same free, free.after(65) # outside of a call nothing is checked
    end
  end

  def row(*pairs) = pairs.flatten.pack('L<e' * pairs.size)

  def test_sampling_follows_the_rule_and_drafts_do_not_change_that
    with_vocab do
      [0.0, 1.0].each do |temperature|
        sampling = Citron::Sampling.new(reasoning: 'off', temperature: temperature, top_p: 1.0).with_rule(rule)
        assert_equal [65, 60], sampling.target(row([65, 9.0], [60, 8.9])).keys.first(2) if temperature.positive?
        inside = sampling.after_token(1)
        assert_equal({60 => 1.0}, inside.target(row([65, 9.0], [2, 8.0], [60, 1.0])))
        assert_equal({2 => 1.0}, inside.target(row([65, 9.0], [3, 8.0]))) # nothing fits: the call ends, and is written again
        assert_same sampling, sampling.after_token(65)
        refute inside.after_token(2).instance_variable_get(:@rule).inside?
        # A refused draft: the token comes from what the rule allows.
        drafts = [[1, {1 => 1.0}], [65, {65 => 1.0}]]
        rows = [row([1, 9.0], [65, 0.0]), row([65, 9.0], [60, 1.0]), row([65, 1.0])]
        good, id, state = Citron::DFlash2.accept(drafts, rows, Citron::Sampling.new(reasoning: 'off', temperature: 0.0).with_rule(rule), Random.new(1))
        assert_equal [1, 60, true], [good, id, state.instance_variable_get(:@rule).inside?]
      end
    end
  end

  def test_a_call_from_the_middle_of_thinking
    with_vocab do
      Citron::Vocab.stub(:tokens, ->(_, text) { [text == '<think>' ? 7 : 8] }) do
        thinking = Citron::Sampling.new(reasoning: 'high', temperature: 0.5, reasoning_temperature: 1.0).with_rule(rule).for_generation(nil, [7])
        assert_equal [1.0, 0.5], [thinking.temperature, thinking.after_token(8).temperature]
        assert_equal({60 => 1.0}, thinking.after_token(8).after_token(1).target(row([65, 9.0], [60, 1.0])))
        assert_equal({60 => 1.0}, thinking.after_token(1).target(row([65, 9.0], [60, 1.0])))
      end
    end
  end
end
