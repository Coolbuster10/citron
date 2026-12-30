require 'json'
require 'securerandom'
require_relative 'sampling'
require_relative 'image_fetch'
require_relative 'tool_rule'

module Citron
  # Text turns, images and function calls in the Qwen4 GGUF chat template.
  class Chat
    IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'

    # Message text is marked in the rendered prompt with bytes that valid UTF-8
    # never contains, so that the tokens of its text are never read as the
    # template's delimiters (see Chat.tokens).
    OPEN = "\xFF".b.freeze
    CLOSE = "\xFE".b.freeze
    attr_reader :tools

    # The bytes of each image in the last prompt, in order of appearance.
    attr_reader :images

    # images: false when the model cannot see images; their parts (and other
    # attachments) then become a note, so a conversation can go on without them.
    # keep_reasoning: false drops the reasoning before the last user turn.
    # resume: the last message is an unfinished answer that the model goes on with.
    # shown: the tools that the prompt describes, if not all that may be called.
    def initialize(messages, tools, choice, images: true, keep_reasoning: true, resume: false, shown: nil)
      @see_images = images
      @keep_reasoning = keep_reasoning
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none, a tool call cannot be forced' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      @messages = messages
      if resume
        *@messages, @unfinished = messages
        unless @unfinished.is_a?(Hash) && @unfinished['role'] == 'assistant' && Array(@unfinished['tool_calls']).empty?
          raise ArgumentError, 'continue_final_message needs an assistant message without tool calls at the end'
        end
        # Nothing written yet: an ordinary answer.
        @unfinished = nil if @unfinished.values_at('reasoning_content','content').all? { |part| unfinished_text(part).empty? }
      end
      @tools = choice == 'none' ? [] : tools
      @shown = shown.is_a?(Array) && !@tools.empty? ? shown : @tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && identifier?(f['name'])
        params = f['parameters'] || {}
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && (params['properties'] || {}).is_a?(Hash)
        [f['name'],params['properties'] || {}]
      end
    end

    # What a tool call may look like, or nil without tools. first, last: the tokens around a call.
    def rule(vocab, first, last)
      ToolRule.new(vocab, @tools.to_h { |tool| [tool['function']['name'], tool['function']['parameters'] || {}] }, first, last) unless @tools.empty?
    end

    def prompt(sampling)
      header = "<|im_start|>system\nReasoning effort is set to #{Sampling::DEFAULT_EFFORT}."
      unless @shown.empty?
        header << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        header << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        @shown.each { |tool| header << "#{plain(Chat.json(tool))}\n" }
        header << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        header << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
      end
      @images = []
      last_user = @keep_reasoning ? 0 : @messages.rindex { |msg| msg.is_a?(Hash) && msg['role'] == 'user' } || 0
      turns = in_order_of_calls(@messages).each_with_index.map do |msg, i|
        raise ArgumentError, 'invalid chat message' unless msg.is_a?(Hash) && %w[system developer user assistant tool].include?(msg['role'])
        role = msg['role'] == 'developer' ? 'system' : msg['role']
        content = msg['content']
        if content.is_a?(Array)
          content = content.map do |part|
            raise ArgumentError, 'expected a text or image content part' unless part.is_a?(Hash)
            next plain(part['text']) if part['type'] == 'text'
            unless part['type'] == 'image_url' && @see_images
              next plain("[#{part['type'] || 'attachment'} omitted: this model can't see images or files]")
            end
            @images << image_bytes(part['image_url'])
            IMAGE
          end.join
        end
        content = '' if content.nil? && role == 'assistant'
        unless msg['content'].is_a?(Array)
          checked(content)
          content = plain(role == 'assistant' ? content.strip : content)
        end
        if role == 'assistant'
          reasoning = i < last_user ? '' : checked(msg['reasoning_content'] || '').strip
          content = "<think>#{plain(reasoning)}</think>#{content}"
          calls = msg['tool_calls'] || []
          raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
          calls.each { |call| content << render_call(call) }
        elsif role == 'tool'
          content += "\n"
        end
        "<|im_start|>#{role}\n#{content}<|im_end|>\n"
      end
      text = sampling.format_prompt(header + "<|im_end|>\n" + turns.join)
      return text unless @unfinished
      # Exactly as it was generated, so that the cached tokens match.
      reasoning, content = %w[reasoning_content content].map { |key| unfinished_text(@unfinished[key]) }
      text = text.delete_suffix('</think>') + plain(reasoning)
      content.empty? ? text : text + '</think>' + plain(content)
    end

    # Results of tools go in the order of the calls, as in the template, if all of them are text and name their call.
    def in_order_of_calls(messages)
      calls = []
      messages.chunk_while { |a, b| [a, b].all? { |msg| msg.is_a?(Hash) && msg['role'] == 'tool' } }.flat_map do |run|
        first = run.first
        next run unless first.is_a?(Hash)
        calls = Array(first['tool_calls']).filter_map { |call| call['id']&.to_s if call.is_a?(Hash) } if first['role'] == 'assistant'
        next run if run.size == 1
        places = run.map { |msg| calls.index(msg['tool_call_id'].to_s) if msg['tool_call_id'] && Array(msg['content']).all? { |part| part.is_a?(String) || part.is_a?(Hash) && part['type'] == 'text' } }
        places.all? ? run.zip(places).each_with_index.sort_by { |(_, place), i| [place, i] }.map { |(msg, _), _| msg } : run
      end
    end

    # Whether generation starts inside the reasoning.
    def thinking?(sampling)
      return !sampling.reasoning_off? unless @unfinished
      unfinished_text(@unfinished['content']).empty?
    end

    # JSON as the template's tojson writes it, with spaces.
    def self.json(value)
      case value
      when Hash then "{#{value.map { |k, v| "#{JSON.generate(k.to_s)}: #{json(v)}" }.join(', ')}}"
      when Array then "[#{value.map { |v| json(v) }.join(', ')}]"
      else JSON.generate(value)
      end
    end

    # A rendered prompt without the marks around message text.
    def self.unmarked(text) = text.delete(OPEN + CLOSE).force_encoding(Encoding::UTF_8)

    # The tokens of a prompt rendered by #prompt. As llama.cpp does, the text of
    # special tokens (SPECIALS, from Vocab.specials) is matched first, longest
    # first, and the text between them is tokenized as ordinary text. Within
    # message text only user-defined tokens are matched, as llama.cpp does when
    # not parsing special tokens, so that a message can mention <|im_end|>
    # without ending itself. Without such mentions, the tokens are those of the
    # unmarked prompt tokenized whole.
    def self.tokens(vocab, specials, marked)
      text = +''.b
      spans = []
      position = 0
      while (open = marked.index(OPEN, position))
        close = marked.index(CLOSE, open + 1) or raise ArgumentError, 'unterminated message text'
        text << marked.byteslice(position, open - position)
        spans << [text.bytesize, text.bytesize + close - open - 1]
        text << marked.byteslice(open + 1, close - open - 1)
        position = close + 1
      end
      text << marked.byteslice(position, marked.bytesize - position)
      inside = ->(from, to) do
        i = spans.bsearch_index { |_, finish| finish > from }
        i && spans[i][0] < to
      end
      pieces = [[0, text.bytesize]]
      specials.each do |id, special, user_defined|
        needle = special.b
        next if needle.empty? || !text.include?(needle)
        pieces = pieces.flat_map do |piece|
          next [piece] if piece.is_a?(Integer)
          from, to = piece
          out = []
          search = from
          while (match = text.index(needle, search)) && match + needle.bytesize <= to
            unless user_defined || !inside.(match, match + needle.bytesize)
              search = match + 1
              next
            end
            out << [from, match] if match > from
            out << id
            from = search = match + needle.bytesize
          end
          out << [from, to] if to > from
          out
        end
      end
      ids = Vocab.tokens(vocab, 'a', true, true)
      bare = Vocab.tokens(vocab, 'a', false, false)
      cut = ids.each_cons(bare.size).find_index(bare) || 0
      head, tail = ids.first(cut), ids.drop(cut + bare.size)
      head + pieces.flat_map do |piece|
        next [piece] if piece.is_a?(Integer)
        Vocab.tokens(vocab, text.byteslice(piece[0], piece[1] - piece[0]).force_encoding(Encoding::UTF_8), false, false)
      end + tail
    end

    def parse_call(text)
      match = /\A\s*<function=([^>\n]+)>\s*(.*?)\s*<\/function>\s*\z/m.match(text)
      return unless match && (properties = @schemas[match[1]])
      args = {}
      rest = match[2]
      until rest.empty?
        param = /\A<parameter=([^>\n]+)>\n?(.*?)\n?<\/parameter>\s*/m.match(rest)
        return unless param
        key, val = param.captures
        # Spaces around a one-line value are layout ("<parameter=q> text </parameter>").
        val = val.strip unless val.include?("\n")
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: match[1], arguments: JSON.generate(args)}}
    end

    private

    def unfinished_text(content)
      content = content.map { |part| part.is_a?(Hash) && part['type'] == 'text' ? part['text'] : nil }.then { |t| t.all? ? t.join : nil } if content.is_a?(Array)
      checked(content || '')
    end

    def identifier?(s) = s.is_a?(String) && !s.empty? && !s.match?(/[<>\r\n]/)

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      text
    end

    # Text from a message, marked for Chat.tokens.
    def plain(text)
      text = checked(text).dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : OPEN + text.b + CLOSE
    end

    # Images arrive inline as data URLs, or as http(s) URLs of public hosts.
    def image_bytes(image)
      url = image.is_a?(Hash) ? image['url'] : image
      raise ArgumentError, 'expected an image URL' unless url.is_a?(String)
      return ImageFetch.fetch(url) if url.match?(%r{\Ahttps?://}i)
      match = %r{\Adata:image/[\w.+-]+;base64,(.*)\z}m.match(url)
      raise ArgumentError, 'expected an image as a base64 data URL or an http(s) URL' unless match
      match[1].unpack1('m')   # Base64.decode64 without the base64 gem
    end

    def render_call(call)
      f = call['function'] if call.is_a?(Hash) && call['type'] == 'function'
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && identifier?(f['name'])
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      result = "<tool_call>\n<function=#{plain(f['name'])}>\n"
      args.each do |key,value|
        raise ArgumentError, 'invalid parameter name' unless identifier?(key)
        result << "<parameter=#{plain(key)}>\n#{plain(checked(value.is_a?(String) ? value : Chat.json(value)))}\n</parameter>\n"
      end
      result + "</function>\n</tool_call>"
    end
  end
end
