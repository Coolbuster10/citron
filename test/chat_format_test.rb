require 'minitest/autorun'
require_relative '../lib/citron'
require_relative '../lib/citron/chat_format'

# The file's own chat template decides whether the engine may write the chats itself.
class ChatFormatTest < Minitest::Test
  Template, Chat, ChatFormat = Citron::Template, Citron::Chat, Citron::ChatFormat

  def test_template
    source = "{%- for m in messages %}[{{ m.role }}]{{ m.content | trim }}{% endfor %}{{ eos_token }}"
    assert_equal '[user]é <x>[tool]2</s>', Template.render(source, JSON.generate(messages: [{role: 'user', content: " é <x>\n"}, {role: 'tool', content: '2'}], eos_token: '</s>'))
    assert_raises(ArgumentError) { Template.render('{% for %}', '{}') }
    assert_raises(ArgumentError) { Template.render("{{ raise_exception('no') }}", '{}') }
  end

  def test_json_is_written_as_templates_do
    ChatFormat::TOOLS.each { |tool| assert_equal Template.render('{{ tool | tojson }}', JSON.generate(tool: tool)), Chat.json(tool) }
    value = {'a' => [1, 2.5, nil, true, {}], 'b' => {'c' => "é\"\n</x>"}, 'd' => []}
    assert_equal Template.render('{{ v | tojson }}', JSON.generate(v: value)), Chat.json(value)
  end

  def test_other_templates_are_refused
    ["{{ messages[0].content }}", '{% broken', '', nil].each { |source| assert_raises(ArgumentError) { ChatFormat.new(source, '<|im_end|>') } }
  end

  # CITRON_CHAT_TEMPLATE names a file with the model's own template, which is not part of this repository.
  def test_the_models_own_template
    skip 'set CITRON_CHAT_TEMPLATE' unless ENV['CITRON_CHAT_TEMPLATE']
    source = File.read(ENV['CITRON_CHAT_TEMPLATE'])
    format = ChatFormat.new(source, '<|im_end|>')
    assert_includes %w[high xhigh], format.default
    # One changed word anywhere that the model gets to see.
    ['Reasoning effort is set to', '# Tools', '<tool_call>', '<|im_start|>tool', '<|im_start|>', '<think>', '</parameter>'].each do |text|
      assert_includes source, text
      changed = source.gsub(text) { |t| t.sub(/[a-z]/i) { |c| c == 'x' ? 'y' : 'x' } }
      error = assert_raises(ArgumentError, text) { ChatFormat.new(changed, '<|im_end|>') }
      assert_includes error.message, 'another format'
    end
  end
end
