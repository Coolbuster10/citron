require 'json'
require_relative '../citron'
require_relative 'chat_format'
require_relative 'images'

module Citron
  # One model a server can serve: its files, request defaults, tokenizer, and the
  # state that outlives unloading it (the DFlash2 governor's statistics). The
  # GPU-resident part is the PromptCache the server builds on load; the vision
  # projector is opened while the model is resident.
  class ServedModel
    ENTRY_KEYS = %w[name aliases model ngram draft mmproj reasoning context_size].freeze
    CONFIG_KEYS = %w[models_dir idle_unload_minutes models].freeze
    DEFAULT_CONTEXT = 32768

    attr_reader :name, :aliases, :path, :ngram, :draft, :mmproj, :reasoning, :capacity,
                :gguf, :vocab, :specials, :governor, :end_thinking, :tool_start, :tool_end

    # A --config file: returns [models, idle unload minutes (0 = off)]. Relative paths
    # resolve against models_dir, itself relative to the file's directory.
    def self.config(file)
      data = JSON.parse(File.read(file))
      raise ArgumentError, "#{file}: expected a JSON object" unless data.is_a?(Hash)
      unknown = data.keys - CONFIG_KEYS
      raise ArgumentError, "#{file}: unknown keys #{unknown.join(', ')}" unless unknown.empty?
      base = File.expand_path(data.fetch('models_dir', '.'), File.dirname(File.expand_path(file)))
      idle = data.fetch('idle_unload_minutes', 0)
      raise ArgumentError, "#{file}: idle_unload_minutes must be a nonnegative number" unless idle.is_a?(Numeric) && idle >= 0
      entries = data['models']
      raise ArgumentError, "#{file}: models must be a nonempty array" unless entries.is_a?(Array) && !entries.empty?
      models = entries.each_with_index.map do |entry, i|
        raise ArgumentError, "#{file}: model #{i+1} must be an object" unless entry.is_a?(Hash)
        label = entry['name'].is_a?(String) ? entry['name'] : "model #{i+1}"
        unknown = entry.keys - ENTRY_KEYS
        raise ArgumentError, "#{file}: #{label}: unknown keys #{unknown.join(', ')}" unless unknown.empty?
        raise ArgumentError, "#{file}: #{label}: name and model are required" unless entry['name'].is_a?(String) && entry['model'].is_a?(String)
        paths = %w[model ngram draft mmproj].to_h { |key| [key, entry[key] && File.expand_path(entry[key], base)] }
        new(name: entry['name'], aliases: entry.fetch('aliases', []), path: paths['model'], ngram: paths['ngram'],
            draft: paths['draft'], mmproj: paths['mmproj'], reasoning: entry['reasoning'],
            context_size: entry.fetch('context_size', DEFAULT_CONTEXT))
      rescue ArgumentError, IOError, SystemCallError, RuntimeError => e
        raise ArgumentError, e.message.start_with?(file) ? e.message : "#{file}: #{label}: #{e.message}"
      end
      names = models.flat_map(&:names)
      duplicates = names.select { |n| names.count(n) > 1 }.uniq
      raise ArgumentError, "#{file}: duplicate model names #{duplicates.join(', ')}" unless duplicates.empty?
      [models, idle]
    end

    # name: nil takes the model's general.name (--model-id sets it for a single --model).
    def initialize(path:, name: nil, aliases: [], ngram: nil, draft: nil, mmproj: nil,
                   reasoning: nil, context_size: DEFAULT_CONTEXT)
      raise ArgumentError, 'aliases must be an array of names' unless aliases.is_a?(Array) && aliases.all? { |a| a.is_a?(String) && !a.empty? }
      raise ArgumentError, "reasoning must be one of #{Sampling::EFFORTS.join(', ')}" unless reasoning.nil? || Sampling::EFFORTS.include?(reasoning)
      raise ArgumentError, 'context_size must be a positive integer' unless context_size.is_a?(Integer) && context_size.positive?
      {'model' => path, 'ngram' => ngram || Qwen4Embedding.ngram_path(path), 'draft' => draft, 'mmproj' => mmproj}.each do |key, file|
        raise ArgumentError, "#{key} file not found: #{file}" if file && !File.file?(file)
      end
      @path, @ngram, @draft, @mmproj, @reasoning, @capacity = path, ngram, draft, mmproj, reasoning, context_size
      @gguf = GGUF.new(path)
      Generation.validate_model(@gguf, @capacity)
      @name = name || @gguf.metadata.fetch('general.name', File.basename(path, '.gguf'))
      @aliases = aliases
      @vocab = Vocab.open(path, (@ngram if ngram && ngram != Qwen4Embedding.ngram_path(path)))
      # The levels that the file's own template uses when nobody says one.
      @format = ChatFormat.of(@gguf, @vocab)
      @reasoning ||= @format.default
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab, s).fetch(0) }
      @governor = DFlash2::Governor.new if draft
    end

    # The level for a request that only asks for thinking.
    def thinking_effort = @format.thinking

    def names = [@name, *@aliases]

    def vision? = !@mmproj.nil?

    # The image encoder, opened on first use while the model is resident.
    def images
      @images ||= Images.new(@mmproj, @vocab, @gguf.metadata.fetch('qwen4exp.embedding_length')) if @mmproj
    end

    # Raises for anything in the files that could not be run, without taking GPU memory or reading the weights.
    def check
      draft = DraftGraph.new(@draft, 8, target: @gguf) if @draft
      batch = Qwen4.prefill_batch(@capacity, model: @gguf, capacity: @capacity, verifier: !!draft)
      graphs = Qwen4Verifier.graphs(@gguf, @capacity, batch: batch, taps: draft ? draft.taps : [], ordinary: !draft,
                                    device_features: true, cached: true)
      embedding = Qwen4Embedding.new(@gguf, ngram: @ngram)
      embedding.next_token(0) # raises for a type that rows cannot be read from
      File.open(@path, 'rb') { |io| graphs.flat_map(&:wide_tensors).uniq(&:name).each { |t| Weights.check_wide(io, t) } }
    ensure
      embedding&.close
    end

    # Free the parts that only matter while the model is resident.
    def release
      @images&.close
      @images = nil
    end

    def close
      release
      Vocab.close(@vocab)
    end
  end
end
