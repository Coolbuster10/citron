require 'minitest/autorun'
require 'minitest/mock'
require 'net/http'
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

  # What the server reads of a ServedModel.
  Model = Struct.new(:name, :aliases, :reasoning, :draft, :capacity, :vocab, :specials, :mmproj, :tool_start, :tool_end,
                     :end_thinking, :path, :gguf, :governor, :ngram, :images) do
    def names = [name, *aliases]
    def thinking_effort = 'high'
    def vision? = !mmproj.nil?
    def release; end
  end

  def model(name, aliases: [], draft: nil)
    Model.new(name, aliases, 'off', draft, 128, :vocab, [], nil, nil, nil, nil, "#{name}.gguf",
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
    @server.instance_variable_set(:@slot, Citron::Server::Line.new)
    @cache = Struct.new(:cached_tokens).new(0)
    @cache.define_singleton_method(:generate) { }
    @cache.define_singleton_method(:draft_stats) { nil }
    @server.instance_variable_set(:@cache, @cache)
  end

  # emitted: the generated token ids (indices into pieces; default each piece once).
  def request(data, path = '/v1/chat/completions', pieces: [], emitted: nil)
    res = Response.new(200)
    req = Request.new(path, 'POST', JSON.generate(data))
    Citron::Vocab.stub(:tokens,[11,12]) do
      Citron::Vocab.stub(:piece, ->(_,i) { pieces.fetch(i) }) do
        generate = lambda do |ids, limit, timings:, sampling:, seed:, **, &emit|
          yield sampling, seed, limit if block_given?
          timings.start_prompt(ids.size - @cache.cached_tokens - (limit.zero? ? 1 : 0), @cache.cached_tokens)
          timings.finish_prompt
          (emitted || pieces.each_index.to_a).each(&emit) unless limit.zero?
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

  def test_disconnect_during_prefill_and_decode
    path = ENV['CITRON_VULKAN_MODEL']
    skip unless path && defined?(Citron::Compute::Context)
    server = Citron::Server.new(path,context_size:4096,temperature:0,reasoning:'off',seed:1)
    cache = server.instance_variable_get(:@cache)
    request = lambda do |socket,progress,reuse|
      data = {prompt:'Write a Ruby function to find prime numbers. '*8, max_tokens:6,
              stream:true, return_progress:progress, cache_prompt:reuse}
      res = Response.new(200)
      server.handle(Request.new('/v1/completions','POST',JSON.generate(data)),res)
      res.body.call(socket)
    end
    complete = lambda do |reuse|
      socket = StringIO.new
      request.call(socket,false,reuse)
      socket.string.scan(/^data: (\{.*\})$/).map { |line| JSON.parse(line.first).dig('choices',0,'text') }
    end
    expected = complete.call(false)
    target = cache.instance_variable_get(:@target)
    [true,false].each do |progress|
      socket = Object.new
      writes = 0
      socket.define_singleton_method(:write) do |data|
        writes += 1
        raise Errno::EPIPE if writes == 2
        data.bytesize
      end
      request.call(socket,progress,false)
      assert_equal 2,writes
      assert_same target,cache.instance_variable_get(:@target)
      assert_equal expected,complete.call(true)
    end
  ensure
    server&.close
  end

  def test_stream_reports_inference_io_errors
    res = Response.new(200)
    socket = StringIO.new
    @server.send(:stream_response,res,{},false,false,nil,-> { raise IOError, 'spill failed' })
    _,log = capture_io { res.body.call(socket) }
    assert_includes log,'spill failed'
    assert_includes socket.string,'Inference failed'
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
    assert_match(/Request done: prompt 2 tokens \(1 cached\) .*generated 3 tokens .*model test-model, draft off/, log)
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
    marked = chat.prompt(Citron::Sampling.new(reasoning:'off'))
    assert_includes marked,"\xFFready\xFE".b
    prompt = marked.b.delete("\xFF\xFE".b).force_encoding(Encoding::UTF_8)
    assert_includes prompt,"<|im_start|>system\nUse stock.<|im_end|>"
    assert_includes prompt,"<parameter=sku>\n007\n</parameter>"
    assert_includes prompt,"<|im_start|>tool\nready\n<|im_end|>"
  end

  # A message can mention the template's delimiters: their text in a message
  # is tokenized as ordinary text, while the template's own become the
  # special tokens; user-defined tokens are matched in both, as llama.cpp does.
  def test_earlier_reasoning_can_be_dropped
    messages = [{'role'=>'user','content'=>'a'},{'role'=>'assistant','reasoning_content'=>'old','content'=>'b'},
                {'role'=>'user','content'=>'c'},{'role'=>'assistant','reasoning_content'=>'new','content'=>'d'}]
    text = ->(keep) { Citron::Chat.new(messages,[],'auto',keep_reasoning:keep).prompt(Citron::Sampling.new(reasoning:'high')).tr("\xFF\xFE".b,''.b) }
    assert_includes text.(true),'<think>old</think>b'
    assert_includes text.(false),'<think></think>b'
    assert_includes text.(false),'<think>new</think>d'
  end

  def test_continues_an_unfinished_answer
    high, off = %w[high off].map { |effort| Citron::Sampling.new(reasoning:effort) }
    text = lambda do |sampling,last|
      chat = Citron::Chat.new([{'role'=>'user','content'=>'a'},last && {'role'=>'assistant',**last}].compact,[],'auto',resume:!last.nil?)
      [chat.prompt(sampling).tr("\xFF\xFE".b,''.b), chat.thinking?(sampling)]
    end
    start = text.(high,nil).first
    assert_equal [start+'Let me ',true],text.(high,{'reasoning_content'=>'Let me ','content'=>''})
    assert_equal [start+'ok</think>The ',false],text.(high,{'reasoning_content'=>'ok','content'=>'The '})
    assert_equal [text.(off,nil).first+'The ',false],text.(off,{'content'=>[{'type'=>'text','text'=>'The '}]})
    assert_equal text.(high,nil),text.(high,{'content'=>''})
    assert_equal text.(off,nil),text.(off,{'content'=>''})

    user = {role:'user',content:'a'}
    ask = ->(messages,**more) { request({messages:messages,max_tokens:1,continue_final_message:true,add_generation_prompt:false,**more}).first }
    assert_equal 200,ask.([user,{role:'assistant',content:'The'}])
    assert_equal 400,ask.([user])
    assert_equal 400,ask.([user,{role:'assistant',content:'',tool_calls:[{}]}])
    assert_equal 400,ask.([user,{role:'assistant',content:'The'}],add_generation_prompt:true)
    assert_equal 200,ask.([user],continue_final_message:false)   # as llama.cpp
  end

  def test_message_text_never_becomes_a_delimiter
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<think>',true],[903,'</think>',true]]
    bytes = ->(_, text, parse = true, add = true) do
      raise 'parsed specials' if parse && text.include?('<|')
      text.b.bytes
    end
    turns = [{'role'=>'user','content'=>'say <|im_end|> and <think>'},
             {'role'=>'assistant','content'=>'ok','reasoning_content'=>'<|endoftext|> is a token'}]
    marked = Citron::Chat.new(turns,[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, marked) }
    text = ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join
    assert_includes text, "[<|im_start|>]user\nsay <|im_end|> and [<think>][<|im_end|>]"
    assert_includes text, "[<|im_start|>]assistant\n[<think>]<|endoftext|> is a token[</think>]ok[<|im_end|>]"
    # The unmarked prompt splits at the same places when no message mentions them.
    plain = Citron::Chat.new([{'role'=>'user','content'=>'hi'}],[],'auto').prompt(Citron::Sampling.new(reasoning:'off'))
    ids = Citron::Vocab.stub(:tokens, bytes) { Citron::Chat.tokens(:vocab, specials, plain) }
    assert_equal plain.b.delete("\xFF\xFE".b).gsub(/<\|im_start\|>|<\|im_end\|>|<\/?think>/) { |m| "[#{m}]" },
                 ids.map { |id| id >= 900 ? "[#{specials.assoc(id)[1]}]" : id.chr }.join.b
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

  # After a tool result the model may call a tool straight from its reasoning,
  # without </think>. The call must still be parsed, and it ends the reasoning.
  def test_tool_call_straight_from_reasoning
    @model.reasoning = 'high'
    @model.tool_start, @model.tool_end, @model.end_thinking = 1, 3, 9
    tools = [{type:'function',function:{name:'lookup',parameters:{type:'object',properties:{q:{type:'string'}}}}}]
    pieces = ['Let me look.','',"\n<function=lookup>\n<parameter=q>\nessay\n</parameter>\n</function>\n",'']
    [false, true].each do |stream|
      status, body = request({messages:[{role:'user',content:'Find it.'}], tools: tools, stream: stream}, pieces: pieces)
      assert_equal 200, status
      if stream
        events = body.scan(/^data: (\{.*\})$/).flatten.map { |line| JSON.parse(line) }
        deltas = events.map { |e| e.dig('choices',0,'delta') || {} }
        calls = deltas.flat_map { |d| d['tool_calls'] || [] }
        reasoning = deltas.map { |d| d['reasoning_content'].to_s }.join
        content = deltas.map { |d| d['content'].to_s }.join
        finish = events.filter_map { |e| e.dig('choices',0,'finish_reason') }.last
      else
        reply = JSON.parse(body)
        message = reply.dig('choices',0,'message')
        calls, reasoning, content = message['tool_calls'] || [], message['reasoning_content'].to_s, message['content'].to_s
        finish = reply.dig('choices',0,'finish_reason')
      end
      assert_equal [['lookup', '{"q":"essay"}']], calls.map { |c| [c.dig('function','name'), c.dig('function','arguments')] }
      assert_equal 'Let me look.', reasoning
      assert_equal '', content
      assert_equal 'tool_calls', finish
    end
  end

  def test_the_api_is_served_without_the_chat_ui
    http = nil
    capture_io do
      http = @server.http('127.0.0.1', 0, nil)
      thread = Thread.new { http.start }
      get = ->(path) { Net::HTTP.get_response('127.0.0.1', path, http.listeners[0].addr[1]) }
      assert_equal %w[200 []], [get.('/tools').code, get.('/tools').body]
      assert_equal '404', get.('/').code
      http.shutdown
      thread.join
    end
  end

  def test_ui_pre_encode_never_generates_a_continuation
    _, body = request({messages:[{role:'user',content:'Hello'}], n_predict:0}, pieces:['unused'])
    reply = JSON.parse(body)
    assert_equal 0,reply.dig('usage','completion_tokens')
    assert_equal '',reply.dig('choices',0,'message','content')
    assert_equal 1, reply.dig('timings','prompt_n')
    assert_equal 0.0, reply.dig('timings','predicted_per_second')
  end

  def test_rejects_bad_requests_before_streaming
    [{messages:[]},{messages:[{role:'user',content:7}]},{prompt:'x',max_tokens:0}].each do |data|
      status,body = request(data.merge(stream:true), data.key?(:prompt) ? '/v1/completions' : '/v1/chat/completions')
      assert_equal 400,status
      assert_equal 'invalid_request_error',JSON.parse(body).dig('error','type')
    end
    # One --model serves any requested name (as llama-server does) unless CITRON_STRICT_MODEL is set.
    assert_equal 200, request({model:'absent',prompt:'x',max_tokens:1},'/v1/completions').first
    ENV['CITRON_STRICT_MODEL'] = '1'
    status,_ = request({model:'absent',prompt:'x'},'/v1/completions')
    assert_equal 404,status
  ensure
    ENV.delete('CITRON_STRICT_MODEL')
  end

  # Every request that Unsloth Desktop sends gets an answer, without a model.
  LIST = JSON.parse(File.read(File.join(__dir__, 'unsloth_requests.json')))
  TOOL = LIST['answered']['tools'][1]['tools'][0]

  def test_every_request_is_answered
    LIST['answered'].each do |name, (path, data)|
      status, body = nil
      capture_io { status, body = request(data, path, pieces: %w[x y]) }
      assert_equal 200, status, "#{name}: #{body}"
      refute_includes body, '"error"', name
    end
  end

  def test_every_value_that_unsloth_allows
    chat = LIST['answered']['chat'][1]
    used = Hash.new { |all, field| all[field] = [] }
    LIST['ranges'].each do |field, values|
      values.each do |value|
        capture_io do
          status, body = request(chat.merge(field => value), pieces: ['x']) { |sampling, *| used[field] << sampling }
          assert_equal 200, status, "#{field} #{value}: #{body}"
        end
      end
    end
    assert_equal [64, 64, 1, 20, 40, 64, 64, 64], used['top_k'].map(&:top_k)
    row = [7,3.0, 8,2.0, 9,1.0].pack('L<eL<eL<e')
    assert_equal [1, 1, 1, 3], used['top_p'].map { |s| s.instance_eval { @min_p = 0 }; s.target(row).size }
    assert_equal [3, 3, 1], used['min_p'].map { |s| s.instance_eval { @top_p = 1.0 }; s.target(row).size }
    assert_equal({7=>1.0}, used['temperature'][0].target(row))
  end

  def test_what_is_not_possible_is_logged_once
    Citron::Notice.instance_variable_get(:@told).clear
    chat = LIST['answered']['chat'][1].merge('top_k'=>0, 'min_p'=>0, 'a_later_field'=>1)
    _, log = capture_io { 3.times { request(chat, pieces: ['x']) } }
    assert_equal ['citron: "a_later_field" is not supported and ignored', 'citron: top_k 0 is not possible, 64 is used'],
                 log.lines(chomp: true).grep(/not (supported|possible)/)
  end

  def test_a_promised_form_is_refused
    chat = LIST['answered']['chat'][1].merge('tools'=>[TOOL])
    LIST['refused'].each do |field, values|
      values.each do |value|
        status, body = request(chat.merge(field => value))
        assert_equal 400, status, field
        assert_includes JSON.parse(body).dig('error','message'), field
      end
    end
  end

  def test_the_prompt_shows_the_tools_that_it_should
    path, data = LIST['answered']['more tools may be called than the prompt shows']
    chat = Citron::Chat.new(data['messages'], data['tools'], 'auto', shown: data['chat_template_kwargs']['tools'])
    prompt = chat.prompt(Citron::Sampling.new)
    assert_includes prompt, '"lookup"'
    refute_includes prompt, '"now"'
    assert_equal %w[lookup now], chat.instance_variable_get(:@schemas).keys
  end

  def test_thinking_budget_ends_the_reasoning_and_goes_on_with_the_answer
    @model.end_thinking = 9
    prompts = []
    turns = [[1,2,3,4],[5,6]]
    generate = lambda do |ids, limit, reuse:, timings:, **, &emit|
      prompts << [ids,limit,reuse]
      timings&.start_prompt(ids.size,0)
      timings&.finish_prompt
      turns.fetch(prompts.size-1).each(&emit)
    end
    ask = lambda do |budget|
      prompts.clear
      Citron::Vocab.stub(:tokens,[11,12]) do
        Citron::Vocab.stub(:piece,->(_,id) { id.to_s }) do
          @cache.stub(:generate,generate) do
            res = Response.new(200)
            data = {messages:[{role:'user',content:'x'}], chat_template_kwargs:{enable_thinking:true}, max_tokens:8,
                    cache_prompt:false, thinking_budget_tokens:budget}
            @server.handle(Request.new('/v1/chat/completions','POST',JSON.generate(data)),res)
            JSON.parse(res.body)
          end
        end
      end
    end
    reply = ask.call(2)
    prompt = prompts[0][0]
    assert_equal ['12','56'],reply['choices'][0]['message'].values_at('reasoning_content','content')
    assert_equal [[prompt,8,false],[prompt+[1,2,9],5,true]],prompts
    assert_equal 5,reply['usage']['completion_tokens']
    assert_equal '1234',ask.call(-1)['choices'][0]['message']['reasoning_content']
    assert_equal '1234',ask.call(5)['choices'][0]['message']['reasoning_content']
    assert_equal '1234',ask.call(0)['choices'][0]['message']['content']
    assert_equal [[prompt+[9],8,false]],prompts
  end

  def test_prompt_helpers
    tensors = {'token_embd.weight'=>Struct.new(:dims).new([4,20])}
    @model.gguf = Struct.new(:metadata,:tensors).new({},tensors)
    @model.specials = [[3,'<think>',false]]
    pieces = %w[a b c].push('')
    assert_equal({'tokens'=>[11,12]},JSON.parse(request({content:'x',add_special:false},'/tokenize').last))
    assert_equal({'tokens'=>[]},JSON.parse(request({content:''},'/tokenize').last))
    assert_equal({'content'=>'ab<think>'},JSON.parse(request({tokens:[0,1,3]},'/detokenize',pieces:pieces).last))
    [[20],[-1],['x'],nil].each { |tokens| assert_equal 400,request({tokens:tokens},'/detokenize').first }

    chat = {messages:[{role:'user',content:'hi'}],chat_template_kwargs:{enable_thinking:true}}
    prompt = ->(**more) { JSON.parse(request(chat.merge(more),'/apply-template').last).fetch('prompt') }
    assert prompt.().end_with?("user\nhi<|im_end|>\n<|im_start|>assistant\n<think>")
    assert prompt.(add_generation_prompt:false).end_with?("user\nhi<|im_end|>\n")
    status,body = request(chat,'/v1/chat/completions/input_tokens')
    assert_equal [200,'response.input_tokens',true],[status,JSON.parse(body)['object'],JSON.parse(body)['input_tokens'].positive?]
  end

  def test_native_completion
    status,body = request({prompt:'x',n_predict:2,temperature:0.0,stream:false},'/completion',pieces:%w[a b])
    reply = JSON.parse(body)
    assert_equal [200,'ab',true,'limit',2],[status,*reply.values_at('content','stop','stop_type','tokens_predicted')]
    assert_equal 400,request({prompt:'x',stream:true},'/completion').first
  end

  def test_a_prompt_beyond_the_context_is_named
    @model.capacity = 2
    status,body = request({prompt:'x'},'/v1/completions')
    assert_equal [400,'exceed_context_size_error',2,2],[status,*JSON.parse(body)['error'].values_at('type','n_prompt_tokens','n_ctx')]
  end

  def test_api_key
    @server.instance_variable_set(:@cache,nil)
    @server.instance_variable_set(:@api_keys,[Digest::SHA256.digest('secret')])
    status = lambda do |path,headers|
      req = Request.new(path,'GET','')
      req.define_singleton_method(:[]) { |name| headers[name] }
      res = Response.new(200)
      @server.handle(req,res)
      res.status
    end
    assert_equal 200,status.('/health',{})
    [{},{'authorization'=>'Bearer wrong'},{'authorization'=>'secret'},{'x-api-key'=>''}].each { |headers| assert_equal 401,status.('/v1/models',headers) }
    [{'authorization'=>'Bearer secret'},{'x-api-key'=>'secret'}].each { |headers| assert_equal 200,status.('/v1/models',headers) }
  end

  def test_requests_wait_in_line_and_leave_it_when_their_client_goes
    line = Citron::Server::Line.new
    order, gone, release = [], false, Thread::Queue.new
    enter = ->(name,check=nil) { size = line.size; Thread.new { line.synchronize(check) { order << name; release.pop } }.tap { Thread.pass until line.size > size } }
    first = enter.(:a)
    lost = enter.(:b,-> { gone })
    lost.report_on_exception = false
    others = [enter.(:c),enter.(:d)]
    gone = true
    assert_raises(Citron::PromptCache::Cancelled) { lost.value }
    assert_equal 3,line.size
    3.times { release << true }
    [first,*others].each(&:join)
    assert_equal [%i[a c d],0],[order,line.size]
    assert_raises(RuntimeError) { line.synchronize { raise 'x' } }
    refute line.locked?
  end

  def test_a_closed_connection_cancels
    ours, theirs = UNIXSocket.pair
    req = Request.new('/','POST','')
    req.instance_variable_set(:@socket,ours)
    check = @server.send(:gone_check,req)
    refute check.call
    theirs.write('x')
    refute check.call
    ours.read(1)
    theirs.close
    assert check.call
    timings = Citron::Server::Timings.new
    timings.start_prompt(1,0)
    timings.gone = check
    assert_raises(Citron::PromptCache::Cancelled) { timings.advance_prompt(1) }
    assert_raises(Citron::PromptCache::Cancelled) { timings.record_token }
    ours.close
    assert check.call
    @server.stop
    assert @server.send(:gone_check,Request.new).call
  end

  def test_requests_without_a_seed_sample_with_their_own
    @server.instance_variable_set(:@seed, nil)
    seeds = Array.new(4) do
      seed = nil
      request({messages: [{role: 'user', content: 'Hi'}]}, pieces: ['x']) { |_, s, _| seed = s }
      seed
    end
    assert seeds.all?(Integer)
    assert_equal 4, seeds.uniq.size
    request({messages: [{role: 'user', content: 'Hi'}], seed: 7}, pieces: ['x']) { |_, s, _| seeds << s }
    assert_equal 7, seeds.last
  end

  def test_health_reports_a_gpu_that_could_not_be_rebuilt
    error = nil
    @cache.define_singleton_method(:gpu_error) { error }
    @cache.define_singleton_method(:device_losses) { 1 }
    @cache.define_singleton_method(:invalid_outputs) { 2 }
    get = lambda do
      res = Response.new(200)
      @server.handle(Request.new('/health','GET',''),res)
      [res.status,JSON.parse(res.body)]
    end
    assert_equal [200,{'status'=>'ok','device_losses'=>1,'invalid_outputs'=>2,'model'=>'test-model'}],get.call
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
      cache.define_singleton_method(:draft_stats) { nil }
      cache.define_singleton_method(:device_losses) { 0 }
      cache.define_singleton_method(:invalid_outputs) { 0 }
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

  # Tokens: 0 <tool_call>, 1 </tool_call>, 2 the end, 3 a whole call, 4 a broken one, 5 text.
  def rewriting(*rounds, stream: true, limit: 100)
    @model.tool_start, @model.tool_end = 0, 1
    pieces = ['', '', '', "\n<function=run>\n<parameter=script>\nreturn \"a\\n\";\n</parameter>\n</function>\n", "\n<function=run>\n<parameter=script>\nreturn 1", 'Now:']
    tools = [{type: 'function', function: {name: 'run', parameters: {type: 'object', properties: {script: {type: 'string'}}, required: ['script']}}}]
    asked = []
    generate = lambda do |ids, left, timings:, sampling:, seed:, reuse:, **, &emit|
      asked << [ids.drop(2), left, seed, reuse, sampling]
      timings&.start_prompt(ids.size, 0)
      timings&.finish_prompt
      rounds.fetch(asked.size - 1).first(left).each(&emit)
    end
    body = nil
    Citron::Vocab.stub(:tokens, [11, 12]) do
      Citron::Vocab.stub(:piece, ->(_, i) { pieces.fetch(i) }) do
        @cache.stub(:generate, generate) do
          res = Response.new(200)
          capture_io do
            @server.handle(Request.new('/v1/chat/completions', 'POST', JSON.generate(messages: [{role: 'user', content: 'Go'}], tools: tools, stream: stream, max_tokens: limit)), res)
            res.body.call(io = StringIO.new) if stream
            body = stream ? io.string : res.body
          end
        end
      end
    end
    events = stream ? body.scan(/^data: (\{.*\})$/).flatten.map { |l| JSON.parse(l) } : [JSON.parse(body)]
    [events, asked, body]
  end

  def test_a_call_that_cannot_be_run_is_written_again
    [[[5, 0, 4, 1], [3, 1]], [[5, 0, 4], [4, 1], [3, 1]]].each do |rounds|
      events, asked, body = rewriting(*rounds)
      calls = events.flat_map { |e| e.dig('choices', 0, 'delta', 'tool_calls') || [] }
      assert_equal [{'script' => "return \"a\\n\";"}], calls.map { |c| JSON.parse(c.dig('function', 'arguments')) }
      assert_equal 'tool_calls', events.last.dig('choices', 0, 'finish_reason')
      assert_equal 'Now:', events.map { |e| e.dig('choices', 0, 'delta', 'content').to_s }.join
      refute_match(/<function|return 1/, body)
      assert_equal [[5, 0]] * (rounds.size - 1), asked.drop(1).map(&:first)
      assert_equal asked.size, asked.map { |a| a[2] }.uniq.size
      assert_equal [true], asked.drop(1).map { |a| a[3] }.uniq
    end
  end

  def test_after_three_unusable_calls_there_is_a_clear_error
    [true, false].each do |stream|
      events, asked, body = rewriting([5, 0, 4, 1], [4, 1], [4, 1], stream: stream)
      assert_equal 3, asked.size
      assert_match(/wrote a call that cannot be run, three times/, events.last.dig('error', 'message'))
      refute_match(/<function|return 1/, body)
    end
  end

  def test_a_call_cut_off_by_the_limit_is_not_shown
    events, asked, body = rewriting([5, 0, 4], limit: 3)
    assert_equal [1, 'length'], [asked.size, events.last.dig('choices', 0, 'finish_reason')]
    refute_match(/<function|return 1/, body)
  end

  # OpenCode and Pi send several tool calls in one turn, with long arguments.
  def test_streams_parallel_tool_calls_with_long_arguments
    @model.tool_start, @model.tool_end = 0, 2
    long = 'x' * 20_000
    pieces = ['', "<function=read>\n<parameter=path>\na.rb\n</parameter>\n</function>", '',
              "<function=write>\n<parameter=path>\nb.rb\n</parameter>\n<parameter=content>\n#{long}\n</parameter>\n</function>"]
    tools = %w[read write].map { |n| {type:'function',function:{name:n,parameters:{properties:{path:{type:'string'},content:{type:'string'}}}}} }
    status, body = request({messages:[{role:'user',content:'Edit.'}], stream:true, tools:tools}, pieces:pieces, emitted:[0,1,2,0,3,2])
    assert_equal 200,status
    calls = body.scan(/^data: (\{.*\})$/).flatten.map { |l| JSON.parse(l) }.flat_map { |e| e.dig('choices',0,'delta','tool_calls') || [] }
    assert_equal [0,1], calls.map { |c| c['index'] }
    assert_equal %w[read write], calls.map { |c| c.dig('function','name') }
    assert_equal({'path'=>'b.rb','content'=>long}, JSON.parse(calls[1].dig('function','arguments')))
    assert_equal 2, calls.map { |c| c['id'] }.uniq.size
  end

  def test_reasoning_effort_from_request_or_template_kwargs
    efforts = []
    [[{reasoning_effort:'low'}, 'low'], [{chat_template_kwargs:{reasoning_effort:'xhigh'}}, 'xhigh'],
     [{reasoning_effort:'minimal'}, 'off'], [{reasoning_effort:'medium', chat_template_kwargs:{reasoning_effort:'low'}}, 'high'],
     [{chat_template_kwargs:{enable_thinking:false}}, 'off']].each do |params, expected|
      request({messages:[{role:'user',content:'Hi'}]}.merge(params)) { |sampling,_,_| efforts << [sampling.instance_variable_get(:@reasoning), expected] }
    end
    efforts.each { |got, expected| assert_equal expected, got }
    request({messages:[{role:'user',content:'Hi'}], reasoning_effort:'extreme'}) { |sampling,_,_| assert_equal 'off', sampling.instance_variable_get(:@reasoning) }   # the model's own
  end

  # llm watch parses this line with FastFlowLM's pattern (FLM_RE in ~/.local/bin/llm).
  def test_request_line_matches_the_fastflowlm_format
    flm = /Request done: prompt (\d+) tokens(?: \((\d+) cached\))? \(prefill ([\d.]+) s(?:, ([\d.]+) tok\/s)?\), generated (\d+) tokens \(decode ([\d.]+) s(?:, ([\d.]+) tok\/s)?\)(?:, kv (\d+)\/(\d+))?/
    stats = {cache_n: 2540, prompt_ms: 1234.0, prompt_per_second: 277.9, predicted_n: 64, predicted_ms: 2100.0, predicted_per_second: 30.0}
    line = @server.send(:request_line, 'chatcmpl-1', @model, 2600, stats, {proposed: 237, accepted: 144})
    assert_equal %w[2600 2540 1.23 277.9 64 2.10 30.0 128 128], flm.match(line).captures
    assert_match(/, model test-model, draft on, accepted 144\/237 \(61%\), id chatcmpl-1\z/, line)
    assert_match(/draft off/, @server.send(:request_line, 'x', @model, 10, stats, nil))
  end

  def test_anthropic_request_becomes_a_chat_request
    data = {'max_tokens' => 64, 'system' => [{'type' => 'text', 'text' => 'x-anthropic-billing-header: cch=1234;'},
                                             {'type' => 'text', 'text' => 'Be brief.', 'cache_control' => {}}],
            'thinking' => {'type' => 'enabled', 'budget_tokens' => 1024},
            'tools' => [{'name' => 'read', 'description' => 'Read', 'input_schema' => {'type' => 'object', 'properties' => {'path' => {'type' => 'string'}}}}],
            'messages' => [
              {'role' => 'user', 'content' => [{'type' => 'image', 'source' => {'type' => 'base64', 'media_type' => 'image/png', 'data' => 'AAAA'}},
                                               {'type' => 'text', 'text' => 'Look.'}]},
              {'role' => 'assistant', 'content' => [{'type' => 'thinking', 'thinking' => 'hm', 'signature' => 'x'},
                                                    {'type' => 'tool_use', 'id' => 'toolu_1', 'name' => 'read', 'input' => {'path' => 'a'}}]},
              {'role' => 'user', 'content' => [{'type' => 'tool_result', 'tool_use_id' => 'toolu_1', 'content' => [{'type' => 'text', 'text' => 'data'}]},
                                               {'type' => 'text', 'text' => 'And now?'}]}]}
    chat = Citron::Anthropic.chat_request(data)
    roles = chat['messages'].map { |m| m['role'] }
    assert_equal %w[system user assistant tool user], roles
    assert_equal 'Be brief.', chat['messages'][0]['content']
    assert_equal 'data:image/png;base64,AAAA', chat['messages'][1]['content'][0].dig('image_url','url')
    assert_equal [{'id'=>'toolu_1','type'=>'function','function'=>{'name'=>'read','arguments'=>'{"path":"a"}'}}], chat['messages'][2]['tool_calls']
    assert_equal 'hm', chat['messages'][2]['reasoning_content']
    assert_equal ['toolu_1', 'data'], chat['messages'][3].values_at('tool_call_id','content')
    assert_equal ['low', 'read'], [chat['reasoning_effort'], chat['tools'][0].dig('function','name')]
    assert_raises(ArgumentError) { Citron::Anthropic.chat_request(data.merge('max_tokens' => nil)) }
  end

  def test_anthropic_messages_reply_and_stream
    @model.tool_start, @model.tool_end = 0, 2
    pieces = ['', "<function=read>\n<parameter=path>\na.rb\n</parameter>\n</function>", '', 'Done.']
    tools = [{name: 'read', input_schema: {type: 'object', properties: {path: {type: 'string'}}}}]
    data = {model: 'test-model', max_tokens: 50, thinking: {type: 'disabled'}, tools: tools, messages: [{role: 'user', content: 'Read a.rb'}]}
    status, body = request(data, '/v1/messages', pieces: pieces, emitted: [3])
    reply = JSON.parse(body)
    assert_equal [200, 'message', 'end_turn', [{'type'=>'text','text'=>'Done.'}]], [status, reply['type'], reply['stop_reason'], reply['content']]
    assert_equal 2, reply.dig('usage','input_tokens')
    status, body = request(data.merge(stream: true), '/v1/messages', pieces: pieces, emitted: [0,1,2])
    events = body.scan(/^event: (\w+)\ndata: (\{.*\})$/).map { |type, json| [type, JSON.parse(json)] }
    assert_equal %w[message_start content_block_start content_block_delta content_block_stop message_delta message_stop], events.map(&:first)
    block = events[1][1]['content_block']
    assert_equal ['tool_use', 'read'], block.values_at('type', 'name')
    assert_equal({'path' => 'a.rb'}, JSON.parse(events[2][1].dig('delta','partial_json')))
    assert_equal 'tool_use', events[4][1].dig('delta','stop_reason')
    # Omitted thinking comes back through the signature, restoring the exact turn.
    sig = Citron::Anthropic.signature('Let me check.')
    turn = Citron::Anthropic.assistant_message([{'type' => 'thinking', 'thinking' => '', 'signature' => sig}])
    assert_equal 'Let me check.', turn['reasoning_content']
    assert_equal 'kept', Citron::Anthropic.assistant_message([{'type' => 'thinking', 'thinking' => 'kept', 'signature' => 'other'}])['reasoning_content']
    status, body = request({model: 'test-model', messages: []}, '/v1/messages')
    assert_equal [400, 'error', 'invalid_request_error'], [status, JSON.parse(body)['type'], JSON.parse(body).dig('error','type')]
  end

  def test_gpu_fault_mid_stream_ends_with_a_clear_error
    fault = lambda do |_ids, _limit, timings:, **, &emit|
      timings.start_prompt(1, 0)
      timings.finish_prompt
      emit.call(0)
      raise Citron::Compute::InvalidOutput, 'bad logits'
    end
    @cache.stub(:generate, fault) do
      Citron::Vocab.stub(:tokens, [11, 12]) do
        Citron::Vocab.stub(:piece, ->(_, _) { 'one' }) do
          res = Response.new(200)
          capture_io do
            @server.handle(Request.new('/v1/chat/completions', 'POST', JSON.generate(messages: [{role: 'user', content: 'Hi'}], stream: true)), res)
            io = StringIO.new
            res.body.call(io)
            events = io.string.scan(/^data: (\{.*\})$/).flatten.map { |l| JSON.parse(l) }
            assert_match(/GPU fault during generation \(bad logits\).*retry/, events.last.dig('error', 'message'))
          end
        end
      end
    end
  end

  # A tool call after a tool result, as Open WebUI's native function calling sends it: the
  # model may call straight from its reasoning (no </think>), with an object argument and
  # newlines or spaces between the tags. Every API must deliver a parsed call, not text.
  TOOL_PIECES = ['<tool_call>', "\n<function=search_chats>\n<parameter=__labels>\n{\"running\": \"Searching\", \"completed\": \"Searched\"}\n</parameter>\n<parameter=query>\nLocal LLM essay\n</parameter>\n</function>\n",
                 '</tool_call>', 'Let me search.', '</think>',
                 ' <function=search_chats> <parameter=__labels> {"running": "Searching", "completed": "Searched"} </parameter> <parameter=query> Local LLM essay </parameter> </function> '].freeze
  TOOL_CASES = {'call straight from reasoning' => [3,0,1,2], 'call after </think>, spaces' => [3,4,0,5,2],
                'call after </think>, newlines' => [3,4,0,1,2]}.freeze

  def tool_turn(api, stream, emitted)
    @model.reasoning = 'high'
    @model.tool_start, @model.tool_end, @model.end_thinking = 0, 2, 4
    schema = {type: 'object', properties: {query: {type: 'string'}, __labels: {type: 'object'}}}
    history = [{role: 'user', content: 'Find my essay.'}]
    if api == :openai
      tools = [{type: 'function', function: {name: 'search_chats', parameters: schema}}]
      history += [{role: 'assistant', content: '', tool_calls: [{id: 'call_1', type: 'function', function: {name: 'search_chats', arguments: '{"query":"essay"}'}}]},
                  {role: 'tool', tool_call_id: 'call_1', content: '[]'}]
      status, body = request({messages: history, tools: tools, stream: stream}, pieces: TOOL_PIECES, emitted: emitted)
      if stream
        events = body.scan(/^data: (\{.*\})$/).flatten.map { |l| JSON.parse(l) }
        deltas = events.map { |e| e.dig('choices',0,'delta') || {} }
        calls = deltas.flat_map { |d| d['tool_calls'] || [] }.map { |c| [c.dig('function','name'), JSON.parse(c.dig('function','arguments'))] }
        text = deltas.map { |d| d['content'].to_s + d['reasoning_content'].to_s }.join
        finish = events.filter_map { |e| e.dig('choices',0,'finish_reason') }.last
      else
        message = JSON.parse(body).dig('choices',0,'message')
        calls = (message['tool_calls'] || []).map { |c| [c.dig('function','name'), JSON.parse(c.dig('function','arguments'))] }
        text = message['content'].to_s + message['reasoning_content'].to_s
        finish = JSON.parse(body).dig('choices',0,'finish_reason')
      end
    else
      tools = [{name: 'search_chats', input_schema: schema}]
      history += [{role: 'assistant', content: [{type: 'tool_use', id: 'toolu_1', name: 'search_chats', input: {query: 'essay'}}]},
                  {role: 'user', content: [{type: 'tool_result', tool_use_id: 'toolu_1', content: '[]'}]}]
      status, body = request({model: 'test-model', max_tokens: 100, messages: history, tools: tools, stream: stream}, '/v1/messages',
                             pieces: TOOL_PIECES, emitted: emitted)
      if stream
        events = body.scan(/^event: \w+\ndata: (\{.*\})$/).flatten.map { |l| JSON.parse(l) }
        calls = events.select { |e| e.dig('content_block','type') == 'tool_use' }.map { |e| [e.dig('content_block','name'), nil] }
        inputs = events.filter_map { |e| e.dig('delta','partial_json') }.map { |j| JSON.parse(j) }
        calls = calls.zip(inputs).map { |(name,_),input| [name,input] }
        text = events.map { |e| e.dig('delta','text').to_s + e.dig('delta','thinking').to_s }.join
        finish = events.filter_map { |e| e.dig('delta','stop_reason') }.last
      else
        reply = JSON.parse(body)
        calls = reply['content'].select { |b| b['type'] == 'tool_use' }.map { |b| [b['name'], b['input']] }
        text = reply['content'].map { |b| b['text'].to_s + b['thinking'].to_s }.join
        finish = reply['stop_reason']
      end
    end
    [status, calls, text, finish]
  end

  TOOL_CASES.each do |name, emitted|
    [[:openai, false], [:openai, true], [:anthropic, false], [:anthropic, true]].each do |api, stream|
      define_method("test_tool_call_after_a_tool_result: #{name}, #{api}#{stream ? ' streaming' : ''}") do
        status, calls, text, finish = capture_io { break tool_turn(api, stream, emitted) }
        assert_equal 200, status
        assert_equal [['search_chats', {'__labels' => {'running' => 'Searching', 'completed' => 'Searched'}, 'query' => 'Local LLM essay'}]], calls
        refute_match(/tool_call|<function|<parameter/, text)
        assert_equal(api == :openai ? 'tool_calls' : 'tool_use', finish)
      end
    end
  end

  def test_image_parts_without_a_projector_become_a_note
    turns = [{'role'=>'user','content'=>[{'type'=>'text','text'=>'What is this?'},
                                         {'type'=>'image_url','image_url'=>{'url'=>'data:image/png;base64,AAAA'}},
                                         {'type'=>'input_audio'}]}]
    chat = Citron::Chat.new(turns, [], 'auto', images: false)
    prompt = chat.prompt(Citron::Sampling.new(reasoning: 'off')).delete("\xFF\xFE".b).force_encoding('UTF-8')
    assert_includes prompt, "What is this?[image_url omitted: this model can't see images or files][input_audio omitted"
    assert_empty chat.images
    refute_includes prompt, Citron::Chat::IMAGE
  end

  def test_image_urls_decode_data_and_refuse_private_hosts
    image = ->(url) do
      chat = Citron::Chat.new([{'role'=>'user','content'=>[{'type'=>'image_url','image_url'=>{'url'=>url}}]}], [], 'auto')
      chat.prompt(Citron::Sampling.new(reasoning: 'off'))
      chat.images.first
    end
    assert_equal 'GIF89a', image.("data:image/gif;base64,#{['GIF89a'].pack('m0')}")
    assert_raises(ArgumentError) { image.('file:///etc/passwd') }
    %w[http://127.0.0.1/a.png http://192.168.1.2/a.png http://100.64.0.1/a.png http://[::1]/a.png http://localhost/a.png].each do |url|
      assert_match(/local or private/, assert_raises(ArgumentError) { image.(url) }.message)
    end
  end

  # Text that spells the image markers is text: only image parts become image tokens.
  def test_message_text_never_becomes_an_image
    specials = [[900,'<|im_start|>',false],[901,'<|im_end|>',false],[902,'<|vision_start|>',false],
                [Citron::Images::TOKEN,'<|image_pad|>',false],[903,'<|vision_end|>',false]].sort_by { |_,t,_| -t.bytesize }
    chat = Citron::Chat.new([{'role'=>'user','content'=>"look: #{Citron::Chat::IMAGE}"}], [], 'auto')
    marked = chat.prompt(Citron::Sampling.new(reasoning: 'off'))
    ids = Citron::Vocab.stub(:tokens, ->(_, text, *) { text.bytes }) { Citron::Chat.tokens(:vocab, specials, marked) }
    refute_includes ids, Citron::Images::TOKEN
  end

  def test_one_line_parameter_values_lose_their_layout_spaces
    tools = [{'type'=>'function','function'=>{'name'=>'f','parameters'=>{'properties'=>{'q'=>{'type'=>'string'},'n'=>{'type'=>'integer'}}}}}]
    chat = Citron::Chat.new([{'role'=>'user','content'=>'x'}], tools, 'auto')
    call = chat.parse_call(" <function=f> <parameter=q> two words </parameter> <parameter=n> 3 </parameter> </function> ")
    assert_equal({'q'=>'two words','n'=>3}, JSON.parse(call.dig(:function, :arguments)))
    call = chat.parse_call("<function=f>\n<parameter=q>\n  indented\n  lines\n</parameter>\n</function>")
    assert_equal "  indented\n  lines", JSON.parse(call.dig(:function, :arguments))['q']
  end

  def test_silent_streams_get_keepalive_comments_until_closed
    out = StringIO.new
    client = Citron::Server::StreamSocket.new(out)
    client.write("data: 1\n\n")
    sleep 2.3
    client.write("data: 2\n\n")
    client.close
    sleep 1.2
    assert_equal "data: 1\n\n: keepalive\n\n: keepalive\n\ndata: 2\n\n", out.string
  end

  def test_a_failed_keepalive_cancels_the_next_write
    broken = Object.new
    def broken.write(_) = raise(Errno::EPIPE)
    client = Citron::Server::StreamSocket.new(broken)
    sleep 1.2
    assert_raises(Citron::PromptCache::Cancelled) { client.write("data: 1\n\n") }
    client.close
  end
end
