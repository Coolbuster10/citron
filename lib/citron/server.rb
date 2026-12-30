require 'digest'
require 'json'
require 'securerandom'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'
require_relative 'served_model'
require_relative 'anthropic'

module Citron
  class Server
    # Reported as llama-server does, so that clients can shorten the conversation.
    class ContextOverflow < ArgumentError
      attr_reader :fields

      def initialize(tokens, capacity)
        @fields = {type: 'exceed_context_size_error', n_prompt_tokens: tokens, n_ctx: capacity}
        super("the prompt of #{tokens} tokens exceeds the available context size of #{capacity} tokens")
      end
    end

    # One generation at a time, first come, first served. A request whose client has
    # gone (gone.call) leaves the line without a turn.
    class Line
      def initialize
        @lock, @moved, @tickets = Mutex.new, ConditionVariable.new, []
      end

      def size = @lock.synchronize { @tickets.size }
      def locked? = size.positive?

      def synchronize(gone = nil)
        ticket = Object.new
        @lock.synchronize { @tickets << ticket }
        loop do
          raise PromptCache::Cancelled if gone&.call
          break if @lock.synchronize { @tickets.first.equal?(ticket) || (@moved.wait(@lock, 0.5); @tickets.first.equal?(ticket)) }
        end
        yield
      ensure
        @lock.synchronize do
          @tickets.delete(ticket)
          @moved.broadcast
        end
      end
    end

    class Timings
      attr_reader :predicted_n
      # Tells whether the client has gone, which cancels the generation.
      attr_accessor :gone
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        raise PromptCache::Cancelled if @gone&.call
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        raise PromptCache::Cancelled if @gone&.call
        @predicted_n += 1
        @last_token = clock
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    # A streamed response's client socket. Write errors cancel the generation. A
    # keepalive thread writes an SSE comment (clients ignore comments) after a
    # second without a byte, so clients that drop silent streams keep this one
    # while the model loads or a long prompt fills; GPU waits release the GVL.
    class StreamSocket
      KEEPALIVE = 1.0

      def initialize(socket)
        @socket, @lock, @last = socket, Mutex.new, clock
        @closed = @broken = false
        @thread = Thread.new { keepalive }
      end

      def write(data)
        @lock.synchronize do
          raise PromptCache::Cancelled if @broken
          @socket.write(data)
          @last = clock
        end
      rescue Errno::EPIPE, Errno::ECONNRESET, IOError
        @broken = true
        raise PromptCache::Cancelled
      end

      # Stops the keepalive; call before the response ends.
      def close
        @lock.synchronize { @closed = true }
        @thread.wakeup if @thread.alive?
        @thread.join
      rescue ThreadError
        @thread.join
      end

      private

      def keepalive
        loop do
          wait = @lock.synchronize do
            return if @closed || @broken
            left = @last + KEEPALIVE - clock
            if left <= 0
              @socket.write(": keepalive\n\n")
              @last = clock
              left = KEEPALIVE
            end
            left
          end
          sleep wait
        end
      rescue StandardError
        @broken = true   # the next write cancels the generation
      end

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    end

    # How often a tool call that nobody could run is written again.
    REWRITES = 2

    class UnusableCall < StandardError
      def initialize(message = 'The model tried to use a tool, but wrote a call that cannot be run, three times in a row. Nothing was run. Ask it to try again.') = super
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze

    RANDOM_SEED = 0xffffffff   # llama.cpp's, also written as -1

    # The fields of a generation request that have an effect here.
    REQUEST_FIELDS = (SAMPLE_FIELDS + %w[
      model messages prompt tools tool_choice chat_template_kwargs reasoning_effort continue_final_message
      add_generation_prompt thinking_budget_tokens repeat_penalty seed stop max_tokens max_completion_tokens n_predict cache_prompt
      prompt_cache_key stream stream_options timings_per_token return_progress]).freeze
    # Fields that cannot change an answer here: labels for hosted services, the choice
    # of a slot (there is one), extra diagnostics in the reply, the interval of idle
    # stream comments (one second), and arming llama.cpp's control endpoint (absent here).
    INERT_FIELDS = %w[user metadata store service_tier safety_identifier id_slot verbose response_fields
                      sse_ping_interval reasoning_control].freeze
    # They promise the form of the answer. A client would take anything else for that form, so these are refused.
    PROMISES = {'grammar' => [''], 'json_schema' => [], 'response_format' => [{'type' => 'text'}]}.freeze
    # Other settings are ignored with a line in the log, so that a newer client still gets its answer.
    # These values leave them off anyway.
    OFF_VALUES = {
      'n' => [1], 'logprobs' => [false], 'top_logprobs' => [0], 'n_probs' => [0], 'logit_bias' => [{}, []], 'echo' => [false],
      'suffix' => [''], 'parallel_tool_calls' => [true],
      'frequency_penalty' => [0], 'dry_multiplier' => [0], 'xtc_probability' => [0], 'dynatemp_range' => [0],
      'typical_p' => [1], 'typ_p' => [1], 'mirostat' => [0], 'repeat_last_n' => [Sampling::HISTORY],
      'reasoning_format' => %w[auto deepseek], 'backend_sampling' => [false]
    }.freeze
    TEMPLATE_FIELDS = %w[enable_thinking reasoning_effort preserve_thinking tools].freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      app = new(path, **options)
      app.load
      server = app.http(host, port, ui)
      yield server if block_given?
      url_host = host.include?(':') ? "[#{host}]" : host
      warn ui ? "Citron chat UI at http://#{url_host}:#{port}/" : "Citron API at http://#{url_host}:#{port}/v1 (for the chat UI: rake chat_ui)"
      server.start
    ensure
      app&.close
    end

    # One --model (path), or several from a --config file (config) of which one is
    # resident at a time: a request naming another one unloads the current one first.
    def initialize(path = nil, config: nil, context_size: ServedModel::DEFAULT_CONTEXT, ngram: nil, draft: nil, mmproj: nil, model_id: nil,
                   reasoning: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4,
                   cache_ram: 1024, cache_storage: :ram, seed: nil, max_output_tokens: nil, api_key_file: nil, **sampling_options)
      @seed, @max_output_tokens = seed, max_output_tokens
      if api_key_file
        @api_keys = File.readlines(api_key_file, chomp: true).map(&:strip).reject(&:empty?).map { |key| Digest::SHA256.digest(key) }
        raise ArgumentError, 'the API key file holds no key' if @api_keys.empty?
      end
      @sampling_options = sampling_options
      @cache_options = {looped: looped, langfix: langfix, gpu_index: gpu_index, sessions: cache_sessions, ram_mib: cache_ram,
                        storage: cache_storage}
      @pacer = PrefillPacer.new
      @slot = Line.new
      @created = Time.now.to_i
      if config
        @models, @idle_minutes = ServedModel.config(config)
        @strict = true
        start_idle_unload if @idle_minutes.positive?
      else
        @models = [ServedModel.new(path: path, name: model_id, ngram: ngram, draft: draft, mmproj: mmproj, reasoning: reasoning,
                                   context_size: context_size)]
        @strict = false
        build_cache(@models.first)
      end
    end

    # Load the GPU state of a single --model, so that a listening server is ready to
    # answer. With --config, a model loads when a request names it.
    def load
      return if @strict
      model = @models.first
      started = clock
      sampling = Sampling.new(reasoning: model.reasoning, draft: model.draft, **@sampling_options)
      @cache.prepare(sampling, [model.end_thinking])
      warn format('citron: loaded %s in %.1f s', model.name, clock-started)
    end

    # Cancel every request, waiting ones too. Safe in a signal handler.
    def stop = @stopping = true

    def close
      @idle&.kill
      @cache&.close
      @models.each(&:close)
    end

    # ui: the folder of the chat UI, or nil to serve the API alone.
    def http(host, port, ui)
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, DocumentRoot: ui, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      %w[/v1 /props /slots /health /tools /completion /tokenize /detokenize /apply-template].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      app = self
      server.define_singleton_method(:shutdown) do
        app.stop
        super()
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      anthropic = route.start_with?('/v1/messages')   # Anthropic-shaped errors
      unless route == '/health' || authorized?(req)
        return error(res, 401, 'Invalid API Key', anthropic: anthropic)
      end
      listed = @models.flat_map { |m| m.names.map { |n| model_object(m, n) } }
      result = case route
               when '/health' then return health(res)
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: shown.capacity}]
               when '/v1/models' then {object: 'list', data: listed}
               when %r{\A/v1/models/(.+)\z}
                 listed.find { |m| m[:id] == $1 } or return error(res, 404, 'Unknown model', 'model_not_found')
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 model = resolve(data['model']) or return error(res, 404, 'Unknown model', 'model_not_found')
                 return completion(res, model, data, route == '/v1/chat/completions', req['x-conversation-id'], gone_check(req))
               when '/completion', '/tokenize', '/detokenize', '/apply-template', '/v1/chat/completions/input_tokens'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 model = resolve(data['model']) or return error(res, 404, 'Unknown model', 'model_not_found')
                 return completion(res, model, data, false, nil, gone_check(req), native: true) if route == '/completion'
                 return res.body = JSON.generate(text_tool(route, model, data.compact))
               when '/v1/messages', '/v1/messages/count_tokens'
                 return error(res, 405, 'Use POST', anthropic: true) unless method == 'POST'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 model = resolve(data['model']) or return error(res, 404, "Unknown model #{data['model']}", anthropic: true)
                 return count_tokens(res, model, data) if route.end_with?('/count_tokens')
                 return completion(res, model, Anthropic.chat_request(data), true, req['x-conversation-id'], gone_check(req),
                                   anthropic: {omit_thinking: Anthropic.omit_thinking?(data)})
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue PromptCache::Cancelled
      error(res, 503, 'The request was cancelled', anthropic: anthropic)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON', anthropic: anthropic)
    rescue ContextOverflow => e
      error(res, 400, e.message, anthropic: anthropic)
      res.body = JSON.generate(error: {message: e.message, code: 400, **e.fields}) unless anthropic
    rescue ArgumentError => e
      error(res, 400, e.message, anthropic: anthropic)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, failure_message(e), anthropic: anthropic)
    end

    private

    # Whether the client of a request has closed its connection, or the server is
    # stopping. A closed connection reads as an end of file.
    def gone_check(req)
      socket = req.instance_variable_get(:@socket)
      lambda do
        return true if @stopping
        return false unless socket.is_a?(BasicSocket)
        begin
          [nil, ''].include?(socket.recv_nonblock(1, Socket::MSG_PEEK, exception: false))
        rescue SystemCallError
          true
        rescue IOError
          socket.closed?   # otherwise more data than the request is buffered
        end
      end
    end

    # Digests are compared, so that the time taken says nothing about a key.
    def authorized?(req)
      return true unless @api_keys
      given = req['authorization'].to_s[/\ABearer\s+(.+)\z/i, 1] || req['x-api-key'].to_s
      @api_keys.include?(Digest::SHA256.digest(given.strip))
    end

    # In single-model mode any name is served (like llama-server) unless CITRON_STRICT_MODEL
    # is set. With a config, unknown names are refused and no name means the resident model.
    def resolve(name)
      model = @models.first unless @strict
      return model if model && !(ENV['CITRON_STRICT_MODEL'] && name && name != model.name)
      return @resident || @models.first if @strict && (name.nil? || name == '')
      @models.find { |m| m.names.include?(name) } if @strict
    end

    # The resident model, else the first: what /props and /slots describe.
    def shown = @resident || @models.first

    def model_object(model, id)
      {id: id, object: 'model', created: @created, owned_by: 'citron',
       capabilities: model.vision? ? %w[completion multimodal] : %w[completion]}
    end

    def properties
      model = shown
      defaults = Sampling.new(reasoning: model.reasoning, draft: model.draft, **@sampling_options)
      {role: 'model', model_alias: model.name, model_path: File.basename(model.path), total_slots: 1,
       loaded_model: @resident&.name, models: @models.map(&:name),
       modalities: {vision: model.vision?, audio: false, video: false},
       chat_template: model.gguf.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: model.capacity, params: {reasoning_effort: model.reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: defaults.temperature, reasoning_temperature: defaults.reasoning_temperature,
         top_k: defaults.top_k, top_p: defaults.top_p, min_p: defaults.min_p,
         presence_penalty: defaults.presence_penalty, repeat_penalty: defaults.repetition_penalty}}}
    end

    # 503 while a GPU fault could not be rebuilt; the next request tries again.
    def health(res)
      failure = @cache&.gpu_error
      counts = {device_losses: @cache&.device_losses || 0, invalid_outputs: @cache&.invalid_outputs || 0, model: @resident&.name}
      res.status = 503 if failure
      res.body = JSON.generate(failure ? {status: 'error', error: {message: failure, type: 'unavailable_error', code: 503}, **counts}
                                        : {status: 'ok', **counts})
    end

    # OpenAI's effort names onto Qwen 4's levels (off, low, high, xhigh).
    EFFORT_ALIASES = {'none' => 'off', 'minimal' => 'off', 'medium' => 'high', 'max' => 'xhigh'}.freeze

    def effort_level(value, otherwise)
      level = EFFORT_ALIASES.fetch(value, value)
      return level if Sampling::EFFORTS.include?(level)
      Notice.once("reasoning_effort #{value.inspect} is unknown and ignored")
      otherwise
    end

    # One line per request in FastFlowLM's format (what llm watch parses), then the
    # model, the drafter and the request id.
    def request_line(id, model, prompt_tokens, stats, draft)
      line = format('Request done: prompt %d tokens (%d cached) (prefill %.2f s, %.1f tok/s), ' \
                    'generated %d tokens (decode %.2f s, %.1f tok/s), kv %d/%d, model %s',
                    prompt_tokens, stats[:cache_n], stats[:prompt_ms]/1000.0, stats[:prompt_per_second],
                    stats[:predicted_n], stats[:predicted_ms]/1000.0, stats[:predicted_per_second],
                    [prompt_tokens+stats[:predicted_n], model.capacity].min, model.capacity, model.name)
      line << if draft.nil? || draft[:proposed].zero?
                ', draft off'
              else
                format(', draft on, accepted %d/%d (%.0f%%)', draft[:accepted], draft[:proposed], 100.0*draft[:accepted]/draft[:proposed])
              end
      line << ", id #{id}"
    end

    def build_cache(model)
      @cache = PromptCache.new(model.gguf, model.vocab, model.capacity, draft: model.draft, images: model.images,
                               ngram: model.ngram, governor: model.governor, pacer: @pacer, **@cache_options)
      @resident = model
    end

    # Under @slot: make model resident, unloading the current one, and load its GPU
    # state now so that the logged time covers the whole swap.
    def activate(model, sampling, ids)
      @last_used = clock
      return if @resident.equal?(model)
      previous = @resident
      started = clock
      unload
      build_cache(model)
      begin
        @cache.prepare(sampling, ids)
      rescue StandardError
        unload
        raise
      end
      warn format('citron: %s in %.1f s', previous ? "swapped #{previous.name} -> #{model.name}" : "loaded #{model.name}", clock-started)
    end

    def unload
      return unless @resident
      @cache.close
      @resident.release
      @cache = @resident = nil
    end

    def start_idle_unload
      @idle = Thread.new do
        loop do
          sleep 30
          @slot.synchronize do
            next unless @resident && clock-@last_used >= @idle_minutes*60
            name = @resident.name
            unload
            warn "citron: unloaded #{name} after #{@idle_minutes} idle minutes"
          end
        end
      end
    end

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    # What a client is told when generation fails. GPU faults (a lost device or unusable
    # output) are named, since the server has already rebuilt and the request can be retried.
    def failure_message(error)
      return error.message if error.is_a?(UnusableCall)
      return 'Inference failed' unless error.is_a?(Compute::DeviceLost)
      "GPU fault during generation (#{error.message}); the server rebuilt its GPU state, retry the request"
    end

    def error(res, status, message, code = nil, anthropic: false)
      res.status = status
      if anthropic
        type = {401 => 'authentication_error', 404 => 'not_found_error', 500 => 'api_error'}.fetch(status, 'invalid_request_error')
        return res.body = JSON.generate(type: 'error', error: {type: type, message: message})
      end
      res.body = JSON.generate(error: {message: message, type: {401 => 'authentication_error', 500 => 'server_error'}.fetch(status, 'invalid_request_error'), code: code})
    end

    # llama-server's helpers around a prompt, none of which needs the GPU state.
    def text_tool(route, model, data)
      case route
      when '/tokenize'
        text = data['content']
        raise ArgumentError, 'expected text content' unless text.is_a?(String)
        special, parse = data.fetch('add_special', false), data.fetch('parse_special', true)
        Notice.once('with_pieces is not supported and ignored') if data['with_pieces']
        {tokens: text.empty? && !special ? [] : Vocab.tokens(model.vocab, text, parse, special)}
      when '/detokenize'
        ids = data['tokens']
        size = model.gguf.tensors.fetch('token_embd.weight').dims.last
        raise ArgumentError, 'expected an array of token ids' unless ids.is_a?(Array) && ids.all? { |id| id.is_a?(Integer) && id.between?(0, size-1) }
        special = model.specials.to_h { |id, text, _| [id, text] }
        {content: ids.map { |id| (special[id] || Vocab.piece(model.vocab, id)).b }.join.force_encoding('UTF-8').scrub}
      else
        bare = data['add_generation_prompt'] == false && !data['continue_final_message']
        conversation, sampling = chat_request(model, bare ? data.except('add_generation_prompt') : data)
        text = conversation.prompt(sampling)
        text = text[0, text.rindex("<|im_start|>assistant\n".b)] if bare
        return {prompt: Chat.unmarked(text)} if route == '/apply-template'
        {object: 'response.input_tokens', input_tokens: prompt_ids(model, text, conversation.images).size}
      end
    end

    # The conversation of a chat request and its sampling settings.
    def chat_request(model, data, options = {})
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      kwargs = kwargs.compact
      (kwargs.keys - TEMPLATE_FIELDS).each { |name| Notice.once("chat_template_kwargs #{name.inspect} is not supported and ignored") }
      effort = model.reasoning
      effort = kwargs['enable_thinking'] ? model.thinking_effort : 'off' if kwargs.key?('enable_thinking')
      effort = effort_level(kwargs['reasoning_effort'], effort) if kwargs['reasoning_effort']
      effort = effort_level(data['reasoning_effort'], effort) if data['reasoning_effort']
      resume = data.fetch('continue_final_message', false)
      raise ArgumentError, 'continue_final_message must be boolean' unless [true,false].include?(resume)
      raise ArgumentError, 'continue_final_message and add_generation_prompt cannot both be true' if resume && data['add_generation_prompt']
      [Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), images: model.vision?,
                keep_reasoning: kwargs['preserve_thinking'] != false, resume: resume, shown: kwargs['tools']),
       Sampling.new(reasoning: effort, draft: model.draft, **@sampling_options.merge(options))]
    end

    def check_fields(data)
      data.each do |name, value|
        next if REQUEST_FIELDS.include?(name) || INERT_FIELDS.include?(name) || OFF_VALUES[name]&.include?(value) || PROMISES[name]&.include?(value)
        raise ArgumentError, "#{name} is not supported by Citron, which cannot hold an answer to a given form" if PROMISES.key?(name)
        Notice.once("#{name.inspect} is not supported and ignored")
      end
    end

    # anthropic: reply options for /v1/messages (data is already a chat request).
    # native: llama-server's own /completion, whose reply has another shape.
    def completion(res, model, data, chat, conversation_id, gone, anthropic: nil, native: false)
      data = data.compact   # null means unset
      check_fields(data)
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      raise ArgumentError, 'stream is not supported on /completion, use /v1/completions' if stream && native
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      if chat
        conversation, sampling = chat_request(model, data, options)
      else
        sampling = Sampling.new(draft: model.draft, **@sampling_options.merge(options))
      end
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? prompt_ids(model, text, conversation.images) : Vocab.tokens(model.vocab, text)
      room = model.capacity - ids.length
      raise ContextOverflow.new(ids.length, model.capacity) unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || RANDOM_SEED }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      seed = SecureRandom.random_number(1 << 31) if seed & RANDOM_SEED == RANDOM_SEED
      budget = data.fetch('thinking_budget_tokens', -1)
      raise ArgumentError, 'thinking_budget_tokens must be an integer of at least -1' unless budget.is_a?(Integer) && budget >= -1
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects strings' unless stops.is_a?(Array) && stops.all?(String)
      stops = stops.reject(&:empty?)
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{anthropic ? 'msg' : chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: model.name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      timings = Timings.new
      timings.gone = gone
      generate = proc do |&emit|
        @slot.synchronize(gone) do
          activate(model, sampling, ids)
          reason, usage = run_completion(model, timings, ids, limit, seed, sampling, stops, conversation, chat && conversation.thinking?(sampling), reuse, cache_key, budget, &emit)
          @last_used = clock
          stats = timings.to_h
          warn request_line(base[:id], model, ids.size, stats, @cache.draft_stats)
          [reason, usage, stats]
        end
      end
      if native
        content = +''
        reason, usage, stats = generate.call { |_, value| content << value }
        res.body = JSON.generate(content: content, stop: true, stop_type: reason == 'length' ? 'limit' : 'eos', id_slot: 0, model: model.name,
                                 tokens_predicted: stats[:predicted_n], tokens_evaluated: usage[:prompt_tokens],
                                 tokens_cached: stats[:cache_n], timings: stats)
      elsif anthropic
        anthropic_response(res, base[:id], model, stream, ids.size, generate, **anthropic)
      elsif stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                        progress && timings)
      else
        complete_response(res, base, chat, generate)
      end
    end

    def anthropic_response(res, id, model, stream, prompt_tokens, generate, omit_thinking: false)
      return res.body = JSON.generate(Anthropic.message(id, model.name, generate, omit_thinking: omit_thinking)) unless stream
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        client = StreamSocket.new(socket)
        events = Anthropic::Stream.new(client, id, model.name, prompt_tokens, omit_thinking: omit_thinking)
        reason, usage, = generate.call { |field, value| events.emit(field, value) }
        events.finish(reason, usage)
      rescue PromptCache::Cancelled
        # The client closed the stream.
      rescue StandardError => e
        warn "citron: #{e.full_message}"
        begin
          events&.error(failure_message(e))
        rescue PromptCache::Cancelled
        end
      ensure
        client&.close
      end
    end

    # /v1/messages/count_tokens: the rendered prompt's length (images encoded).
    def count_tokens(res, model, data)
      chat = Anthropic.chat_request(data.merge('max_tokens' => 1))
      conversation = Chat.new(chat['messages'], chat.fetch('tools', []), chat.fetch('tool_choice', 'auto'), images: model.vision?)
      text = conversation.prompt(Sampling.new(reasoning: model.reasoning))
      res.body = JSON.generate(input_tokens: prompt_ids(model, text, conversation.images).size)
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        client = StreamSocket.new(socket)
        write = client.method(:write)
        send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        begin
          reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        rescue PromptCache::Cancelled
          raise
        rescue StandardError => e
          warn "citron: #{e.full_message}"
          send_event.call(error: {type: 'server_error', message: failure_message(e)})
          write.call("data: [DONE]\n\n")
          next
        end
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        write.call("data: [DONE]\n\n")
      rescue PromptCache::Cancelled
        # The client closed the stream.
      ensure
        client&.close
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    # The tokens of a rendered chat prompt. Each <|image_pad|> of an image part
    # becomes that image's tokens.
    def prompt_ids(model, text, images)
      ids = Chat.tokens(model.vocab, model.specials, text)
      return ids if images.empty?
      raise ArgumentError, 'images need a model with an mmproj' unless model.vision?
      raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map { |bytes| model.images.ids(bytes) }
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    def run_completion(model, timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, budget = -1)
      if thinking && budget.zero?
        ids += [model.end_thinking]
        thinking = false
      end
      field = thinking ? :reasoning_content : :content
      emit = proc { |s| yield field,s }
      output = Output.new(stops, &emit)
      call_bytes = call_start = nil
      rewrites = 0
      calls = 0
      generated = []
      cached = nil
      reason = catch(:stop) do
        accept = lambda do |id|
          timings.record_token
          generated << id
          if call_bytes && id == model.tool_end
            body = call_bytes.force_encoding('UTF-8').scrub
            if (call = conversation.parse_call(body))
              yield :tool_calls, [call.merge(index: calls)]
              calls += 1
              rewrites = 0
            else
              throw :again, :rewrite
            end
            call_bytes = nil
          elsif call_bytes
            call_bytes << Vocab.piece(model.vocab,id)
          elsif id == model.tool_start && conversation && !conversation.tools.empty?
            # A call can come straight from the reasoning, without </think> (seen
            # after a tool result): it ends the reasoning, as </think> would.
            output.finish
            field, thinking = :content, false
            output = Output.new(stops, &emit)
            call_bytes = +''.b
            call_start = generated.size
          elsif thinking && id == model.end_thinking
            output.finish
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
          else
            throw :stop, 'stop' unless output.write(Vocab.piece(model.vocab,id))
          end
        end
        rule = conversation&.rule(model.vocab, model.tool_start, model.tool_end)
        settings = {sampling: rule ? sampling.with_rule(rule) : sampling, seed: seed, key: cache_key}
        reading = {reuse: reuse, timings: timings}
        loop do
          event = catch(:again) do
            @cache.generate(ids + generated, limit - timings.predicted_n.to_i, **reading, **settings) do |id|
              accept.call(id)
              throw :again, :budget if thinking && generated.size == budget
            end
            :rewrite if call_bytes
          end
          cached ||= @cache.cached_tokens
          break if event.nil? || timings.predicted_n >= limit
          # Go on from a changed text. The cache still holds what was generated, so only a short tail is evaluated again.
          reading = {reuse: true, timings: nil}
          if event == :budget
            # The thinking budget is spent: end the reasoning and go on with the answer.
            accept.call(model.end_thinking)
            break if timings.predicted_n >= limit
          else
            # Nobody could run this call. It is written again from its start, and neither shown nor repaired.
            raise UnusableCall if (rewrites += 1) > REWRITES
            warn "citron: a tool call could not be used and is written again (#{rewrites} of #{REWRITES})"
            generated.slice!(call_start..)
            call_bytes = +''.b
            settings = settings.merge(seed: seed + rewrites)
            settings[:sampling] = sampling.loosened.with_rule(rule.after(model.tool_start), rule) if rule
          end
        end
        output.finish unless call_bytes # what is left of a call at the limit is no text for the chat
        if timings.predicted_n >= limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: cached || @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end
  end
end
