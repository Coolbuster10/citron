require 'minitest/autorun'
require 'stringio'
require 'tmpdir'
require_relative '../lib/citron/server'

class ServerTest < Minitest::Test
  Request = Struct.new(:path,:request_method,:body) do
    def [](name) = (name == 'content-type' ? 'application/json' : nil)
  end
  Response = Struct.new(:status,:body,:chunked) do
    def []=(key,value)
      (@headers ||= {})[key] = value
    end
  end

  Model = Struct.new(:name, :aliases, :reasoning, :draft, :capacity, :vocab, :vision, :seed, :tool_start, :tool_end,
                     :end_thinking, :path, :gguf, :governor, :ngram) do
    def names = [name, *aliases]
    def release; end
  end

  def model(name, aliases: [], draft: nil)
    Model.new(name, aliases, 'off', draft, 128, :vocab, nil, 1, nil, nil, nil, "#{name}.gguf",
              Struct.new(:metadata).new({}), draft && Object.new)
  end

  def setup
    @server = Citron::Server.allocate
    @model = model('test-model')
    @server.instance_variable_set(:@models, [@model])
    @server.instance_variable_set(:@resident, @model)
    @server.instance_variable_set(:@strict, false)
    @server.instance_variable_set(:@seed, 1)
    @server.instance_variable_set(:@sampling_options, {})
    @server.instance_variable_set(:@slot, Mutex.new)
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @server.instance_variable_set(:@cache, @cache)
  end

  def request(data, path = '/v1/chat/completions', pieces: [])
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          pieces.each_index(&emit) unless limit.zero?
        end
        @cache.stub(:generate, generate) do
          @server.handle(req,res)
          if res.chunked
            io = StringIO.new
            res.body.call(io)
            res.body = io.string
          end
        end
      end
    end
    [res.status,res.body]
  end

  def test_request_overrides_server_defaults_for_one_turn
    @model.reasoning = 'low'
    @server.instance_variable_set(:@sampling_options, {temperature: 0.6, min_p: 0.1})
    @server.instance_variable_set(:@seed, 23)
    @server.instance_variable_set(:@max_output_tokens, 12)
    messages = [{role: 'user', content: 'Hi'}]
    overrides = {chat_template_kwargs: {enable_thinking: false}, temperature: 0, seed: 0, max_tokens: 24}
    [overrides, {}].each do |params|
      status, body = request({messages: messages}.merge(params), pieces: ['hello']) do |sampling, seed, limit|
        expected = params.empty? ? [0.6, 0.95, 23, 12] : [0.0, 0.80, 0, 24]
        assert_equal expected, [sampling.temperature, sampling.top_p, seed, limit]
        assert_equal 0.1, sampling.min_p
      end
      assert_equal 200, status
      field = params.empty? ? 'reasoning_content' : 'content'
      assert_equal 'hello', JSON.parse(body).dig('choices', 0, 'message', field)
    end
  end

  def test_stop_across_utf8_and_token_boundaries
    status, body = request({messages: [{role:'user',content:'Hi'}], stop:['STOP','END']},
                           pieces: ["\xe2".b,"\x82\xacST".b,'OP and more','unseen'])
    assert_equal 200,status
    reply = JSON.parse(body)
    assert_equal '€',reply.dig('choices',0,'message','content')
    assert_equal 'stop',reply.dig('choices',0,'finish_reason')
    assert_equal 3,reply.dig('usage','completion_tokens')
  end

  def test_chat_stream
    _, body = request({messages:[{role:'user',content:'Hi'}], max_completion_tokens:2,
                       stream:true, stream_options:{include_usage:true}}, pieces:%w[a b])
    frames = body.split("\n\n").map { |line| line.delete_prefix('data: ') }
    assert_equal '[DONE]',frames.pop
    frames.map! { |f| JSON.parse(f) }
    assert_equal ['assistant','a','b'], frames.take(3).map { |f| f.dig('choices',0,'delta').values.first }
    assert_equal 'length',frames[-2].dig('choices',0,'finish_reason')
    assert_equal 4,frames.last.dig('usage','total_tokens')
    assert_nil frames[1]['timings']
    assert_equal 2,frames[-2].dig('timings','predicted_n')
    assert_equal frames[-2]['timings'],frames.last['timings']
    assert_equal 1,frames.map { |f| f['id'] }.uniq.size
  end

  def test_usage_distinguishes_cached_tokens_from_total_input
    @cache.cached_tokens = 1
    _,body = request({messages:[{role:'user',content:'Hello'}],prompt_cache_key:'session'},pieces:['Hi'])
    usage = JSON.parse(body).fetch('usage')
    assert_equal 1,usage.dig('prompt_tokens_details','cached_tokens')
    assert_equal 2,usage['prompt_tokens']
    assert_equal 3,usage['total_tokens']
  end

  def test_live_timings_and_request_log
    @cache.cached_tokens = 1
    _, log = capture_io do
      _, body = request({prompt:'Hi', stream:true, timings_per_token:true}, '/v1/completions', pieces:%w[a b c])
      events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
      timings = events.map { |event| event.fetch('timings') }
      assert_equal [1,2,3,3], timings.map { |t| t['predicted_n'] }
      assert_equal 0.0, timings.first['predicted_per_second']
      final = timings.last
      assert_equal 1, final['cache_n']
      assert_equal 1, final['prompt_n']
      assert_in_delta 2_000.0 / final['predicted_ms'], final['predicted_per_second']
      assert_in_delta 1_000.0 / final['prompt_ms'], final['prompt_per_second']
    end
    assert_match(/prefill 1 tokens .*1 cached; decode 3 tokens/, log)
  end

  def test_prompt_and_function_call
    schema = {type:'function',function:{name:'stock',parameters:{properties:{sku:{type:'string'},n:{type:'integer'}}}}}
    tool = JSON.parse(JSON.generate(schema))
    turns = [{'role'=>'developer','content'=>'Use stock.'},{'role'=>'user','content'=>[{'type'=>'text','text'=>'007'}]}]
    chat = Citron::Chat.new(turns,[tool],'auto')
    call = chat.parse_call("<function=stock>\n<parameter=sku>\n007\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>")
    assert_equal({'sku'=>'007','n'=>4},JSON.parse(call[:function][:arguments]))
    turns << {'role'=>'assistant','content'=>nil,'tool_calls'=>[JSON.parse(JSON.generate(call))]}
    turns << {'role'=>'tool','tool_call_id'=>call[:id],'content'=>'ready'}
    prompt = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  def test_streamed_tool_call_uses_openai_delta
    @model.tool_start, @model.tool_end = 0, 2
    data = {messages:[{role:'user',content:'Look it up.'}], stream:true,
            tools:[{type:'function',function:{name:'lookup'}}]}
    status, body = request(data, pieces:['',"<function=lookup>\n</function>",''])
    assert_equal 200,status
    events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
    call = events.fetch(1).dig('choices',0,'delta','tool_calls',0)
    assert_equal 0,call.fetch('index')
    assert_equal 'lookup',call.dig('function','name')
    assert_equal '{}',call.dig('function','arguments')
    assert_equal 'tool_calls',events.last.dig('choices',0,'finish_reason')
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_health_reports_a_gpu_that_could_not_be_rebuilt
    error = nil
    @cache.define_singleton_method(:gpu_error) { error }
    @cache.define_singleton_method(:device_losses) { 1 }
    get = lambda do
      res = Response.new(200)
      @server.handle(Request.new('/health','GET',''),res)
      [res.status,JSON.parse(res.body)]
    end
    assert_equal [200,{'status'=>'ok','device_losses'=>1,'model'=>'test-model'}],get.call
    error = 'GPU device lost and the rebuild failed: Vulkan returned -3'
    status,body = get.call
    assert_equal [503,'error',error],[status,body['status'],body.dig('error','message')]
  end

  # With a config: names and aliases route, unknown names are refused, and a request
  # for another model unloads the resident one before loading it.
  def test_config_routes_names_and_swaps_one_resident_model
    a, b = model('qwen4', aliases: ['base'], draft: 'd.gguf'), model('qwen4-swift', draft: 'd.gguf')
    @server.instance_variable_set(:@models, [a, b])
    @server.instance_variable_set(:@strict, true)
    @server.instance_variable_set(:@cache_options, {})
    @server.instance_variable_set(:@resident, nil)   # a config server starts with nothing loaded
    @server.instance_variable_set(:@cache, nil)
    events = []
    built = lambda do |_gguf, _vocab, _capacity, governor:, **|
      cache = Struct.new(:cached_tokens).new(0)
      cache.define_singleton_method(:prepare) { |*| events << [:load, governor] }
      cache.define_singleton_method(:close) { events << :close }
      cache.define_singleton_method(:gpu_error) { nil }
      cache.define_singleton_method(:device_losses) { 0 }
      cache.define_singleton_method(:generate) { |_ids, _limit, timings:, **| timings.start_prompt(1,0); timings.finish_prompt }
      cache
    end
    get = ->(path) { res = Response.new(200); @server.handle(Request.new(path,'GET',''),res); [res.status, JSON.parse(res.body)] }
    assert_equal %w[qwen4 base qwen4-swift], get.('/v1/models')[1]['data'].map { |m| m['id'] }
    assert_equal 200, get.('/v1/models/base')[0]
    assert_equal 404, get.('/v1/models/absent')[0]
    Citron::PromptCache.stub(:new, built) do
      capture_io do
        assert_equal 404, request({model:'absent',prompt:'x'},'/v1/completions')[0]
        assert_equal 200, request({model:'qwen4-swift',prompt:'x'},'/v1/completions')[0]
        assert_equal 200, request({model:'base',prompt:'x'},'/v1/completions')[0]
        assert_equal 200, request({prompt:'x'},'/v1/completions')[0]   # no name: the resident model
      end
    end
    assert_equal [[:load, b.governor], :close, [:load, a.governor]], events
    assert_equal 'qwen4', get.('/health')[1]['model']
  end

  def test_config_file_resolves_paths_and_rejects_mistakes
    Dir.mktmpdir do |dir|
      file = File.join(dir, 'models.json')
      write = ->(data) { File.write(file, JSON.generate(data)) }
      made = []
      Citron::ServedModel.stub(:new, ->(**args) { made << args; model(args[:name], aliases: args[:aliases]) }) do
        write.({models_dir: 'm', idle_unload_minutes: 5, models: [{name: 'a', model: 'a.gguf', draft: '/d.gguf', aliases: ['x']}]})
        models, idle = Citron::ServedModel.config(file)
        assert_equal 5, idle
        assert_equal [File.join(dir, 'm', 'a.gguf'), '/d.gguf', nil], made.first.values_at(:path, :draft, :mmproj)
        write.({models: [{name: 'a', model: 'a.gguf', temperature: 1}]})
        assert_raises(ArgumentError) { Citron::ServedModel.config(file) }
        write.({models: [{name: 'a', model: 'a.gguf'}, {name: 'b', model: 'b.gguf', aliases: ['a']}]})
        assert_match(/duplicate model names a/, assert_raises(ArgumentError) { Citron::ServedModel.config(file) }.message)
        write.({models: []})
        assert_raises(ArgumentError) { Citron::ServedModel.config(file) }
      end
    end
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    # The APU port serves any model name unless CITRON_STRICT_MODEL is set.
    ENV['CITRON_STRICT_MODEL'] = '1'
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  ensure
    ENV.delete('CITRON_STRICT_MODEL')
  end
end
