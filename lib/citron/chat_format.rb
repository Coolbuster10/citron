require 'json'
require_relative 'chat'

module Citron
  # Chat writes the format of Qwen4's template itself. Another file of the model can bring another
  # template, so this renders the file's own one for conversations of every kind that Chat knows, and
  # refuses the file unless both write the same. What a file may choose is how much it thinks by default.
  class ChatFormat
    SPECIALS = %w[<|im_start|> <|im_end|> <think> </think> <tool_call> </tool_call> <|vision_start|> <|image_pad|> <|vision_end|>].freeze
    TOOLS = [
      {'type' => 'function', 'function' => {'name' => 'read_file', 'description' => "Reads <one> \"file\" & 'more', é", 'parameters' => {
        'type' => 'object', 'properties' => {'path' => {'type' => 'string', 'enum' => ['a', 'b']}, 'lines' => {'type' => 'integer', 'default' => 1.5}}, 'required' => ['path']}}},
      {'type' => 'function', 'function' => {'name' => 'now', 'description' => '', 'parameters' => {'type' => 'object', 'properties' => {}}, 'strict' => true}}
    ].freeze
    CALLS = [['a', 'read_file', {'path' => "x\n y ", 'lines' => 3, 'deep' => {'k' => [1, nil, true, 'é']}}], ['b', 'now', {}]].freeze
    user = {'role' => 'user', 'content' => " Hello, <b>é</b>\n "}
    answer = {'role' => 'assistant', 'content' => " Hi.\n", 'reasoning_content' => "\nHm. "}
    calling = {'role' => 'assistant', 'content' => nil, 'reasoning_content' => 'Look.', 'tool_calls' => CALLS}
    results = [{'role' => 'tool', 'tool_call_id' => 'a', 'content' => " one\n"}, {'role' => 'tool', 'tool_call_id' => 'b', 'content' => 'two'}]
    picture = {'role' => 'user', 'content' => [{'type' => 'text', 'text' => 'See '}, {'type' => 'image_url', 'image_url' => {'url' => 'data:image/png;base64,AAAA'}}, {'type' => 'text', 'text' => "this\n"}]}
    # [messages, whether with tools]
    CONVERSATIONS = [
      [[user], false], [[user], true],
      [[{'role' => 'system', 'content' => " Be brief.\n"}, user, answer, user], false],
      [[{'role' => 'developer', 'content' => 'Be brief.'}, user, answer, {'role' => 'system', 'content' => 'Now long.'}, user, user], true],
      [[user, answer.except('reasoning_content'), user, calling, *results], true],
      [[user, calling.merge('content' => ' Wait. '), *results.reverse, answer, user], true],
      [[user, calling, results.last, results.first.except('tool_call_id'), user], true],
      [[picture, answer, picture], false]
    ].freeze

    # Efforts of requests that do not choose one, and of those that only ask for thinking.
    attr_reader :default, :thinking

    def self.of(gguf, vocab)
      check_tokens(gguf, vocab)
      new(gguf.metadata['tokenizer.chat_template'], Vocab.specials(vocab).to_h { |id, text, _| [id, text] }[gguf.metadata['tokenizer.ggml.eos_token_id']])
    end

    def initialize(source, end_token)
      raise ArgumentError, 'the file has no chat template' unless source.is_a?(String) && !source.empty?
      @source, @end = source, end_token
      @default = effort_of({})
      @thinking = effort_of({'enable_thinking' => true})
      CONVERSATIONS.each do |messages, tools|
        Sampling::EFFORTS.each { |effort| compare(messages, tools, effort, {'reasoning_effort' => effort}) }
        compare(messages, tools, 'off', {'enable_thinking' => false})
        compare(messages, tools, @default, {'preserve_thinking' => false}, keep: false)
      end
    end

    # The engine finds these by their text, or counts on their number.
    def self.check_tokens(gguf, vocab)
      count, rows = gguf.metadata.dig('tokenizer.ggml.tokens', :array_length), gguf.tensors.fetch('token_embd.weight').dims.last
      raise ArgumentError, "the file has #{count} tokens for #{rows} rows of the model" unless count == rows
      known = Vocab.specials(vocab).to_h { |id, text, _| [text, id] }
      missing = SPECIALS.reject { |text| known.key?(text) && Vocab.tokens(vocab, text, true, false) == [known[text]] }
      raise ArgumentError, "the file's tokenizer lacks #{missing.join(', ')}" unless missing.empty?
      raise ArgumentError, "the file's tokenizer has another number for <|image_pad|>" unless known['<|image_pad|>'] == Images::TOKEN
      raise ArgumentError, "the file's tokenizer does not end an answer at <|im_end|>" unless Vocab.eog?(vocab, known['<|im_end|>'])
    end
    private_class_method :check_tokens

    private

    def effort_of(options)
      messages, tools = CONVERSATIONS.first
      Sampling::EFFORTS.find { |effort| own(messages, tools, options) == ours(messages, tools, effort) } or raise ArgumentError, different(messages, tools, options)
    end

    def compare(messages, tools, effort, options, keep: true)
      raise ArgumentError, different(messages, tools, options) unless own(messages, tools, options) == ours(messages, tools, effort, keep: keep)
    end

    def own(messages, tools, options)
      messages = messages.map { |m| m['tool_calls'] ? m.merge('tool_calls' => calls(m['tool_calls'], &:itself)) : m }
      Template.render(@source, JSON.generate({'messages' => messages, 'add_generation_prompt' => true, 'bos_token' => '', 'eos_token' => @end.to_s,
                                              **(tools ? {'tools' => TOOLS} : {}), **options}))
    rescue ArgumentError => e
      "error: #{e.message.lines.first}"
    end

    def ours(messages, tools, effort, keep: true)
      messages = messages.map { |m| m['tool_calls'] ? m.merge('tool_calls' => calls(m['tool_calls']) { |a| JSON.generate(a) }) : m }
      Chat.unmarked(Chat.new(messages, tools ? TOOLS : [], 'auto', keep_reasoning: keep).prompt(Sampling.new(reasoning: effort)))
    end

    def calls(list) = list.map { |id, name, arguments| {'id' => id, 'type' => 'function', 'function' => {'name' => name, 'arguments' => yield(arguments)}} }

    def different(messages, tools, options)
      kind = [('tools' if tools), ('images' if messages.any? { |m| m['content'].is_a?(Array) }), *options.map { |k, v| "#{k} #{v}" }].compact
      "the file's chat template writes another format than Qwen4's#{" (with #{kind.join(', ')})" unless kind.empty?}"
    end
  end
end
