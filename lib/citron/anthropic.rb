require 'json'
require 'securerandom'
require 'zlib'

module Citron
  # The Anthropic Messages API (/v1/messages) over the chat-completions pipeline:
  # requests become chat requests, and the pipeline's emitted fields (reasoning,
  # text, parsed tool calls) become content blocks.
  module Anthropic
    STOP_REASONS = {'stop' => 'end_turn', 'length' => 'max_tokens', 'tool_calls' => 'tool_use'}.freeze
    SIGNATURE = 'citron1:'

    # A thinking block's signature carries its text, so a client that shows no
    # thinking (display "omitted") still returns it, and the next prompt starts
    # with exactly the tokens the prompt cache holds.
    def self.signature(thinking) = SIGNATURE + [Zlib::Deflate.deflate(thinking)].pack('m0')

    def self.thinking_text(block)
      text = block['thinking'].to_s
      signature = block['signature'].to_s
      return text unless text.empty? && signature.start_with?(SIGNATURE)
      Zlib::Inflate.inflate(signature.delete_prefix(SIGNATURE).unpack1('m0')).force_encoding('UTF-8')
    rescue ArgumentError, Zlib::Error
      text
    end

    # An Anthropic request as a chat-completions request (Server#completion's input).
    def self.chat_request(data)
      raise ArgumentError, 'max_tokens must be a positive integer' unless data['max_tokens'].is_a?(Integer) && data['max_tokens'].positive?
      raise ArgumentError, 'messages must be a nonempty array' unless data['messages'].is_a?(Array) && !data['messages'].empty?
      messages = []
      system = text_of(without_billing(data['system']), 'system') if data['system']
      messages << {'role' => 'system', 'content' => system} if system && !system.empty?
      data['messages'].each { |message| messages.concat(chat_messages(message)) }
      chat = {'messages' => messages, 'max_tokens' => data['max_tokens'], 'stream' => data.fetch('stream', false)}
      %w[temperature top_p top_k].each { |key| chat[key] = data[key] if data.key?(key) }
      chat['stop'] = data['stop_sequences'] if data['stop_sequences']
      if (tools = data['tools'])
        raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
        chat['tools'] = tools.map do |tool|
          raise ArgumentError, 'expected a tool with a name' unless tool.is_a?(Hash) && tool['name'].is_a?(String)
          {'type' => 'function', 'function' => {'name' => tool['name'], 'description' => tool['description'],
                                                'parameters' => tool.fetch('input_schema', {})}.compact}
        end
      end
      # The template has no forced tool calls: any and tool behave like auto.
      chat['tool_choice'] = 'none' if data.dig('tool_choice', 'type') == 'none'
      case data.dig('thinking', 'type')
      when 'disabled' then chat['chat_template_kwargs'] = {'enable_thinking' => false}
      when 'enabled'
        budget = data.dig('thinking', 'budget_tokens').to_i
        chat['reasoning_effort'] = budget.between?(1, 2048) ? 'low' : 'high'
      end
      # Adaptive thinking keeps the model's effort unless output_config names one.
      if (effort = data.dig('output_config', 'effort'))
        chat['reasoning_effort'] = effort == 'max' ? 'xhigh' : effort
      end
      chat
    end

    # Whether the reply leaves out thinking text (thinking.display "omitted").
    def self.omit_thinking?(data) = data.dig('thinking', 'display') == 'omitted'

    def self.chat_messages(message)
      raise ArgumentError, 'invalid message' unless message.is_a?(Hash) && %w[user assistant system].include?(message['role'])
      # Claude Code also sends system turns between messages.
      return [{'role' => 'system', 'content' => text_of(message['content'], 'system')}] if message['role'] == 'system'
      blocks = message['content'].is_a?(String) ? [{'type' => 'text', 'text' => message['content']}] : message['content']
      raise ArgumentError, 'message content must be a string or an array of blocks' unless blocks.is_a?(Array)
      return [assistant_message(blocks)] if message['role'] == 'assistant'
      # Tool results answer the previous assistant turn, so they come first.
      results = blocks.select { |b| b.is_a?(Hash) && b['type'] == 'tool_result' }.map do |b|
        content = text_of(b.fetch('content', ''), 'tool_result')
        {'role' => 'tool', 'tool_call_id' => b['tool_use_id'], 'content' => b['is_error'] ? "Error: #{content}" : content}
      end
      parts = blocks.reject { |b| b.is_a?(Hash) && b['type'] == 'tool_result' }.filter_map { |b| user_part(b) }
      parts.empty? ? results : results + [{'role' => 'user', 'content' => parts}]
    end

    def self.user_part(block)
      raise ArgumentError, 'expected a content block' unless block.is_a?(Hash)
      case block['type']
      when 'text' then {'type' => 'text', 'text' => block['text']}
      when 'image'
        source = block['source'] || {}
        url = case source['type']
              when 'base64' then "data:#{source['media_type']};base64,#{source['data']}"
              when 'url' then source['url']
              else raise ArgumentError, 'unsupported image source'
              end
        {'type' => 'image_url', 'image_url' => {'url' => url}}
      when 'document' then {'type' => 'file'}   # rendered as an omitted-attachment note
      end
    end

    def self.assistant_message(blocks)
      text, thinking, calls = +'', +'', []
      blocks.each do |b|
        raise ArgumentError, 'expected a content block' unless b.is_a?(Hash)
        case b['type']
        when 'text' then text << b['text'].to_s
        when 'thinking' then thinking << thinking_text(b)
        when 'tool_use'
          calls << {'id' => b['id'], 'type' => 'function', 'function' => {'name' => b['name'], 'arguments' => JSON.generate(b.fetch('input', {}))}}
        end
      end
      message = {'role' => 'assistant', 'content' => text, 'reasoning_content' => thinking}
      message['tool_calls'] = calls unless calls.empty?
      message
    end

    # Claude Code starts its system prompt with an "x-anthropic-billing-header: ..." block that
    # changes with every request. It is metadata for Anthropic's API, and in the prompt it
    # would make each turn miss the prompt cache, so it is dropped.
    BILLING = 'x-anthropic-billing-header:'

    def self.without_billing(system)
      return system unless system.is_a?(Array)
      system.reject { |b| b.is_a?(Hash) && b['text'].to_s.start_with?(BILLING) }
    end

    # Plain text of a string or of text blocks (images in tool results are not supported).
    def self.text_of(value, what)
      return value if value.is_a?(String)
      raise ArgumentError, "#{what} must be a string or an array of blocks" unless value.is_a?(Array)
      value.map do |b|
        raise ArgumentError, "invalid #{what} block" unless b.is_a?(Hash)
        b['type'] == 'text' ? b['text'].to_s : "[#{b['type']} omitted]"
      end.join("\n")
    end

    def self.tool_block(call)
      {type: 'tool_use', id: call[:id], name: call.dig(:function, :name), input: JSON.parse(call.dig(:function, :arguments))}
    end

    def self.usage(usage, output_tokens)
      {input_tokens: usage[:prompt_tokens], output_tokens: output_tokens,
       cache_read_input_tokens: usage.dig(:prompt_tokens_details, :cached_tokens) || 0, cache_creation_input_tokens: 0}
    end

    # A complete (non-streaming) reply from the pipeline's emitted fields.
    def self.message(id, model, generate, omit_thinking: false)
      content = []
      add = lambda do |type, key, value|
        content << {type: type, key => +''} unless content.last&.[](:type) == type
        content.last[key] << value
      end
      reason, usage, = generate.call do |field, value|
        case field
        when :reasoning_content then add.call('thinking', :thinking, value)
        when :content then add.call('text', :text, value)
        when :tool_calls then value.each { |call| content << tool_block(call) }
        end
      end
      content.each do |block|
        next unless block[:type] == 'thinking'
        block[:signature] = signature(block[:thinking])
        block[:thinking] = '' if omit_thinking
      end
      {id: id, type: 'message', role: 'assistant', model: model, content: content,
       stop_reason: STOP_REASONS.fetch(reason, 'end_turn'), stop_sequence: nil, usage: usage(usage, usage[:completion_tokens])}
    end

    # Server-sent events in the Messages streaming format.
    class Stream
      def initialize(socket, id, model, input_tokens, omit_thinking: false)
        @socket, @index, @open, @omit_thinking = socket, -1, nil, omit_thinking
        event('message_start', message: {id: id, type: 'message', role: 'assistant', model: model, content: [],
                                         stop_reason: nil, stop_sequence: nil,
                                         usage: {input_tokens: input_tokens, output_tokens: 0}})
      end

      def emit(field, value)
        case field
        when :reasoning_content
          start({type: 'thinking', thinking: '', signature: ''}) unless @open == 'thinking'
          @thinking << value
          event('content_block_delta', index: @index, delta: {type: 'thinking_delta', thinking: value}) unless @omit_thinking
        when :content then delta('text', text_delta: {text: value})
        when :tool_calls
          value.each do |call|
            block = Anthropic.tool_block(call)
            start(block.merge(input: {}))
            event('content_block_delta', index: @index, delta: {type: 'input_json_delta', partial_json: JSON.generate(block[:input])})
            close
          end
        end
      end

      def finish(reason, usage)
        close
        event('message_delta', delta: {stop_reason: STOP_REASONS.fetch(reason, 'end_turn'), stop_sequence: nil},
                               usage: {output_tokens: usage[:completion_tokens]})
        event('message_stop')
      end

      def error(message) = event('error', error: {type: 'api_error', message: message})

      private

      def delta(type, delta)
        start({type: 'text', text: ''}) unless @open == type
        kind, body = delta.first
        event('content_block_delta', index: @index, delta: {type: kind.to_s, **body})
      end

      def start(block)
        close
        @index += 1
        @open = block[:type]
        @thinking = +''
        event('content_block_start', index: @index, content_block: block)
      end

      def close
        return unless @open
        event('content_block_delta', index: @index, delta: {type: 'signature_delta', signature: Anthropic.signature(@thinking)}) if @open == 'thinking'
        event('content_block_stop', index: @index)
        @open = nil
      end

      def event(type, **body)
        @socket.write("event: #{type}\ndata: #{JSON.generate({type: type, **body})}\n\n")
      end
    end
  end
end
