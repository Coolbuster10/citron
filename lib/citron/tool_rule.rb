require 'json'

module Citron
  # From the NemoChonk engine. Follows a JSON value byte by byte, and knows which bytes keep it valid for the tool's
  # schema: types, enum and const, the names of properties and which are required, items, anyOf, oneOf and local
  # $ref. Limits such as pattern, minimum or maxLength are left to the tool.
  #
  # Never changes: `after` returns the state behind some bytes, or nil if they cannot stand there. Where a schema
  # allows several forms, all that still fit are followed. A form is a list of open frames, [frame, rest].
  class JSONValue
    TYPES = %w[object array string number integer boolean null].freeze
    LITERALS = {'boolean' => %w[true false], 'null' => %w[null]}.freeze
    SPACE = " \n\r\t".bytes.freeze
    BLANKS = 24 # in a row. A model that writes more does not stop any more
    DEEPEST = 32 # frames
    QUOTE, ESCAPE, COMMA, COLON = '"\\,:'.bytes
    # A number's states, and what each byte leads to.
    DIGITS = '0123456789'.bytes.freeze
    NUMBER = {
      start: {'-' => :minus, '0' => :zero, '1-9' => :whole}, minus: {'0' => :zero, '1-9' => :whole}, zero: {'.' => :dot, 'e' => :power},
      whole: {'0-9' => :whole, '.' => :dot, 'e' => :power}, dot: {'0-9' => :part}, part: {'0-9' => :part, 'e' => :power},
      power: {'+' => :sign, '-' => :sign, '0-9' => :last}, sign: {'0-9' => :last}, last: {'0-9' => :last}
    }.transform_values do |ways|
      ways.flat_map { |on, to| (on == '0-9' ? DIGITS : on == '1-9' ? DIGITS.drop(1) : on == 'e' ? 'eE'.bytes : on.bytes).map { |b| [b, to] } }.to_h
    end.freeze
    ENDS = %i[zero whole part last].freeze # where a number may be complete

    Any = {}.freeze
    Obj = Struct.new(:properties, :required, :others) # others: the schema of properties without a name here, or nil

    # The start of a value of this schema. root: where its local $ref look.
    def self.for(schema, root) = new(root, [[[:value, schema], nil]], 0)

    def initialize(root, forms, blanks) = (@root, @forms, @blanks = root, forms, blanks)

    def after(bytes)
      forms, blanks = @forms, @blanks
      bytes.each_byte do |byte|
        space = SPACE.include?(byte) && forms.any? { |frame, _| frame && !%i[string key].include?(frame[0]) }
        blanks = space ? blanks + 1 : 0
        forms = forms.flat_map { |form| step(form, byte) }.uniq
        return if forms.empty? || blanks > BLANKS
      end
      JSONValue.new(@root, forms, blanks)
    end

    def complete? = @forms.include?(nil)

    # Whether the value may be over: only the byte behind a number shows that it is.
    def over? = @forms.any? { |frame, rest| frame.nil? || rest.nil? && frame[0] == :number && ENDS.include?(frame[1]) }

    private

    # The forms that this one can have after a byte.
    def step(form, byte)
      return [] unless form
      frame, rest = form
      case frame[0]
      when :value
        return [form] if SPACE.include?(byte)
        starts(frame[1], rest, byte)
      when :literal
        text, at = frame[1], frame[2]
        return [] unless text.getbyte(at) == byte
        [at + 1 == text.bytesize ? rest : [[:literal, text, at + 1], rest]]
      when :string then string(form, byte)
      when :number
        to = NUMBER[frame[1]][byte]
        return %i[dot power].include?(to) && frame[2] ? [] : [[[:number, to, frame[2]], rest]] if to
        ENDS.include?(frame[1]) ? step(rest, byte) : []
      when :key then key(frame, rest, byte)
      when :colon
        return [form] if SPACE.include?(byte)
        byte == COLON ? [[[:value, frame[1]], rest]] : []
      when :object then object(form, byte)
      when :array
        return [form] if SPACE.include?(byte)
        _, items, state = frame
        return [rest] if byte == 93 && state != :more
        inside = [[:array, items, :next], rest]
        return starts(items, inside, byte) if state == :first || state == :more
        byte == COMMA ? [[[:array, items, :more], rest]] : []
      end
    end

    def string((frame, rest), byte)
      case frame[1]
      when :text
        return [rest] if byte == QUOTE
        return [[[:string, :escape], rest]] if byte == ESCAPE
        byte >= 32 ? [[frame, rest]] : []
      when :escape
        return [[[:string, 4], rest]] if byte == 117
        '"\\/bfnrt'.include?(byte.chr) ? [[[:string, :text], rest]] : []
      else
        return [] unless byte.chr.match?(/\h/)
        [[[:string, frame[1] == 1 ? :text : frame[1] - 1], rest]]
      end
    end

    # frame: the object's schema, the names so far, and whether a name may, must or cannot come next.
    def object(form, byte)
      frame, rest = form
      return [form] if SPACE.include?(byte)
      _, type, seen, state = frame
      return (type.required - seen).empty? ? [rest] : [] if byte == 125 && state != :more
      return byte == COMMA && more?(type, seen) ? [[[:object, type, seen, :more], rest]] : [] if state == :next
      byte == QUOTE && more?(type, seen) ? [[[:key, type, seen, ''.b, false], rest]] : []
    end

    def more?(type, seen) = type.others || (type.properties.keys - seen).any?

    def key((_, type, seen, text, escaped), rest, byte)
      if byte == QUOTE && !escaped
        name = JSON.parse("\"#{text.dup.force_encoding('UTF-8')}\"") rescue (return [])
        schema = type.properties.fetch(name) { type.others }
        return [] if schema.nil? || seen.include?(name)
        return [[[:colon, schema], [[:object, type, [*seen, name], :next], rest]]]
      end
      return [] if byte < 32
      text += byte.chr
      return [] unless type.others || (type.properties.keys - seen).any? { |name| JSON.generate(name).b.byteslice(1..-2).start_with?(text) }
      [[[:key, type, seen, text, byte == ESCAPE && !escaped], rest]]
    end

    # The forms of a value of this schema that begin with this byte.
    def starts(schema, rest, byte)
      depth, open = 0, rest
      (depth += 1; open = open[1]) while open
      return [] if depth > DEEPEST
      kinds(schema).flat_map do |kind, detail|
        case kind
        when :literal then detail.getbyte(0) == byte ? step([[:literal, detail, 0], rest], byte) : []
        when 'string' then byte == QUOTE ? [[[:string, :text], rest]] : []
        when 'number', 'integer' then step([[:number, :start, kind == 'integer'], rest], byte)
        when 'array' then byte == 91 ? [[[:array, detail, :first], rest]] : []
        when 'object' then byte == 123 ? [[[:object, detail, [], :first], rest]] : []
        end
      end
    end

    # What a value of this schema can be: pairs of a type or :literal, and its details.
    def kinds(schema, depth = 0)
      schema = Any unless schema.is_a?(Hash) && depth < 8
      if (path = schema['$ref']).is_a?(String)
        target = path.start_with?('#') ? path.split('/').drop(1).reduce(@root) { |at, name| at.is_a?(Hash) ? at[name.gsub('~1', '/').gsub('~0', '~')] : nil } : nil
        return kinds(target, depth + 1)
      end
      return schema['enum'].map { |v| [:literal, JSON.generate(v).b] } if schema['enum'].is_a?(Array) && schema['enum'].any?
      return [[:literal, JSON.generate(schema['const']).b]] if schema.key?('const')
      own = schema.reject { |k, _| %w[anyOf oneOf allOf].include?(k) }
      several = schema['anyOf'] || schema['oneOf']
      return several.flat_map { |s| kinds(join([own, s]), depth + 1) }.uniq if several.is_a?(Array) && several.any?
      return kinds(join([own, *schema['allOf']]), depth + 1) if schema['allOf'].is_a?(Array)
      types = [*schema['type']] & TYPES
      types = schema['properties'] ? ['object'] : schema['items'] ? ['array'] : TYPES if types.empty?
      types.flat_map do |type|
        case type
        when 'boolean', 'null' then LITERALS[type].map { |text| [:literal, text.b] }
        when 'array' then [[type, schema['items'] || Any]]
        when 'object' then [[type, object_of(schema)]]
        else [[type, nil]]
        end
      end
    end

    def join(schemas)
      schemas = schemas.select { |s| s.is_a?(Hash) }
      schemas.reduce(Any) do |all, one|
        all.merge(one) { |k, a, b| k == 'properties' ? a.merge(b) : k == 'required' ? a | b : b }
      end
    end

    # As in llama.cpp, names that the schema does not have are only allowed where it says so or names none.
    def object_of(schema)
      properties = schema['properties'].is_a?(Hash) ? schema['properties'] : {}
      others = schema.fetch('additionalProperties', properties.empty?)
      others = others == true ? Any : others.is_a?(Hash) ? others : nil
      required = [*schema['required']]
      required &= properties.keys unless others
      Obj.new(properties, required, others)
    end
  end

  # Follows what the model writes and knows which tokens may come next in a tool call: the names of tools and their
  # parameters, each at most once and the required ones always, and values of the parameter's type. Text parameters may
  # hold anything. llama.cpp has the same rule for this format. Never changes: `after` returns the rule behind a token.
  class ToolRule
    CLOSE = '</parameter>'.b.freeze
    SPACE = JSONValue::SPACE

    # tools: the schemas of the arguments by name. first, last: the tokens around a call.
    def initialize(vocab, tools, first, last, state = nil, value = nil, seen = nil, blanks = 0)
      @vocab, @tools, @first, @last, @state, @value, @seen, @blanks = vocab, tools, first, last, state, value, seen, blanks
    end

    # Outside of a call every token is allowed.
    def inside? = !@state.nil?
    attr_reader :first, :last

    # Nil if the token cannot stand here.
    def after(id)
      return id == @first ? at(:name, ''.b, []) : self unless inside?
      return (at(nil, nil, nil) if @state == :closed) if id == @last
      return if id == @first || Vocab.eog?(@vocab, id)
      bytes = Vocab.piece(@vocab, id).b
      return if bytes.empty?
      bytes.each_byte.reduce(self) { |rule, byte| rule.step(byte) || (return nil) }
    end

    protected

    def step(byte)
      case @state
      when :closed then space(byte)
      when :text
        tail = (@value + byte.chr).then { |t| t.bytesize > CLOSE.bytesize ? t.byteslice(-CLOSE.bytesize..) : t }
        tail == CLOSE ? at(:parameter, ''.b) : at(:text, tail)
      when :json
        value = @value.after(byte.chr.b)
        return value.complete? ? at(:close, ''.b) : at(:json, value) if value
        at(:close, ''.b).step(byte) if @value.over?
      else
        return space(byte) if @value.empty? && SPACE.include?(byte)
        text = @value + byte.chr
        found = words.find { |word, _| word.start_with?(text) }
        return found[0] == text ? found[1].call : at(@state, text) if found
        key = text[/\A<parameter=([^<>\r\n]+)>\z/n, 1]
        return value_of(key.force_encoding('UTF-8')) if key && @state == :parameter && others? && !@seen.include?(key.dup.force_encoding('UTF-8'))
        at(@state, text) if @state == :parameter && others? && ('<parameter='.start_with?(text) || text.match?(/\A<parameter=[^<>\r\n]*\z/n))
      end
    end

    private

    def at(state, value, seen = @seen) = ToolRule.new(@vocab, @tools, @first, @last, state, value, seen)

    def space(byte)
      ToolRule.new(@vocab, @tools, @first, @last, @state, @value, @seen, @blanks + 1) if SPACE.include?(byte) && @blanks < JSONValue::BLANKS
    end

    # seen: the tool's name and then its parameters so far.
    def schema = @tools.fetch(@seen.first)
    def properties = schema['properties'].is_a?(Hash) ? schema['properties'] : {}
    def others? = schema['additionalProperties'] ? true : properties.empty? && schema['additionalProperties'].nil?

    # What may stand here, and what follows it.
    def words
      case @state
      when :name then @tools.keys.map { |name| ["<function=#{name}>".b, -> { at(:parameter, ''.b, [name]) }] }
      when :close then [[CLOSE, -> { at(:parameter, ''.b) }]]
      when :one_of then [' ', "\n", ''].product(@seen.last.then { |key| properties[key]['enum'] }).map { |gap, v| ["#{v}#{gap}".b + CLOSE, -> { at(:parameter, ''.b) }] }
      when :parameter
        list = (properties.keys - @seen.drop(1)).map { |key| ["<parameter=#{key}>".b, -> { value_of(key) }] }
        list << ['</function>'.b, -> { at(:closed, nil) }] if (([*schema['required']] & properties.keys) - @seen.drop(1)).empty?
        list
      end
    end

    # As Chat#parse_call reads it: text unless the schema's type is another one.
    def value_of(key)
      type = properties[key]
      type = {} unless type.is_a?(Hash)
      seen = [*@seen, key]
      return at(:one_of, ''.b, seen) if type['type'] == 'string' && type['enum'].is_a?(Array) && type['enum'].any? && type['enum'].all? { |v| v.is_a?(String) && !v.empty? }
      return at(:text, ''.b, seen) if type['type'].nil? || [*type['type']].include?('string')
      at(:json, JSONValue.for(type, schema), seen)
    end
  end
end
