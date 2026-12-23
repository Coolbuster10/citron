require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens, :prefills
    attr_accessor :sampling
    def initialize
      @tokens, @rows, @prefills = [], [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids, pacer: nil, following: [])
      @prefills << [position, ids.size, following]
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil)
      if stored_tokens
        @rows = data.first(n)
      else
        data.concat(@rows.first(n))
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
  end

  def test_wide_prefill_uses_expert_geometry_not_display_name
    meta = {'general.file_type'=>23, 'general.name'=>'Bf16', 'qwen4exp.embedding_length'=>2048,
            'qwen4exp.expert_feed_forward_length'=>512, 'qwen4exp.expert_count'=>256, 'qwen4exp.expert_used_count'=>8}
    tensor = Struct.new(:type)
    model = Struct.new(:metadata,:tensors).new(meta, {'blk.0.ffn_gate_exps.weight'=>tensor.new('IQ2_XXS'),
                                                     'blk.0.ffn_down_exps.weight'=>tensor.new('IQ3_S')})
    assert_equal 768, Citron::Qwen4.prefill_batch(32767,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(32768,model:model)
    assert_equal 4096, Citron::Qwen4.prefill_batch(262144,model:model,verifier:true)
    assert_equal 128, Citron::Qwen4.prefill_batch(65536,model:model,looped:true)
    meta['qwen4exp.expert_count'] = 128
    assert_equal 512, Citron::Qwen4.prefill_batch(65536,model:model,verifier:true)
  end

  def test_vulkan_kv_chunks
    skip unless ENV['CITRON_VULKAN_MODEL'] && defined?(Citron::Compute::Context)
    vk = Citron::Compute
    io = Citron::SpillFile.open
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      # A final partial chunk and a nonzero file offset exercise both cursors.
      bytes = (1..37).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.transfer_kv(ctx,0,0,64,bytes.size,io.fileno,11,false)
      assert_equal bytes,io.pread(bytes.size,11)
      vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true)
      assert_equal bytes,vk.transfer_kv(ctx,512,0,64,bytes.size,nil,nil,false)
      io.truncate(11+bytes.size-1)
      assert_raises(IOError) { vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true) }
    end
  ensure
    io&.close
  end

  def test_vulkan_session_restore
    path = ENV['CITRON_VULKAN_MODEL']
    skip unless path && defined?(Citron::Compute::Context)
    [:file,:ram].each do |storage|
      c = Citron::PromptCache.new(Citron::GGUF.new(path),nil,4096,sessions:2,storage:storage)
      # Exercise a full prompt batch and a tail before switching sessions.
      a = Array.new(69) { |i| 100+i }
      assert_equal 0,warm(c,a,'a')
      target = c.instance_variable_get(:@target)
      expected = [a.last,3].map { |id| target.step(id) }
      assert_equal 0,warm(c,a.reverse,'b')
      kv = c.instance_variable_get(:@parked).first.kv
      if storage == :file
        assert_kind_of File,kv
        assert_equal target.kv_bytes(a.size+1),kv.size
        refute File.exist?(kv.path)
      else
        assert_kind_of Array,kv
        assert_nil c.instance_variable_get(:@spill)
      end
      # First restore a shorter prefix, then the live end of the sequence.
      assert_equal a.size-1,warm(c,a,'a')
      assert_equal expected.first,target.step(a.last)
      assert_equal a.size-1,warm(c,a.reverse,'b')
      assert_equal a.size,warm(c,a+[3],'a')
      assert_equal expected.last,target.step(3)
    ensure
      c&.close
    end
  end

  def test_cached_tails_split_any_remainder_independently_of_the_first_prompt
    graph = Citron::Qwen4PromptGraph
    [4096,768,512].each do |batch|
      modes = graph.tail_modes(batch,nil,cached:true)
      [0,16,511,1024,4095].each do |first|
        assert_equal modes, graph.tail_modes(batch,first,cached:true)
        assert_equal modes, graph.tail_modes(batch,first,cached:true,ladder:true)
      end
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal slots.uniq, slots
      assert slots.all? { |slot| slot.between?(2,32) }
      assert_empty slots & [Citron::Compute::SAVE_STATE,Citron::Compute::LOAD_STATE]
      # Largest first, each at most once, leaves at most one token for the
      # one-row schedule.
      (0...batch).each do |n|
        assert_operator widths.reduce(n) { |left,w| left >= w ? left-w : left }, :<=, 1
      end
    end
  end

  # Checkpoints thin out with distance from the tail. The kept set stays valid
  # as the tail advances, so a dropped position is never needed again, and a
  # rewind of d tokens re-prefills at most max(SPACING, GROWTH*d) tokens.
  def test_checkpoints_thin_out_geometrically_from_the_tail
    spacing = Citron::PromptCache::SPACING
    growth = Citron::PromptCache::GROWTH
    thin = Citron::PromptCache.method(:thin_checkpoints)
    {32 => 12, 128 => 16}.each do |blocks,limit|
      set = []
      tails = (1..blocks).flat_map { |i| [i*spacing-1234, i*spacing] }
      tails.each do |tail|
        kept = thin.(set,tail)
        assert_empty kept - set
        set = kept << tail
        # Every later tail accepts the current set without changes.
        assert_equal set - [tail], thin.(set - [tail],tail) if tail == tails.last
      end
      tail = tails.last
      assert_operator set.size, :<=, limit
      (spacing...tail).step(997) do |r|
        nearest = ([0] + set.select { |n| n <= r }).max
        assert_operator r-nearest, :<=, [spacing, growth*(tail-r)].max
      end
    end
  end

  def with_cache(sessions: 4, ram_mib: 8192)
    cache = Citron::PromptCache.new(nil,nil,32768,sessions:sessions,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    Citron::Qwen4Verifier.stub(:open, open) { yield cache }
  ensure
    cache.close
  end

  def warm(cache, ids, key=nil, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse,key:key)
    cache.cached_tokens
  end


  # Each open builds a fresh target; the first `losses` prefills report a lost device
  # (or, with fault: InvalidOutput, unusable GPU output).
  def with_losing_cache(losses, broken_rebuild: false, fault: Citron::Compute::DeviceLost)
    opens = 0
    cache = Citron::PromptCache.new(nil,nil,32768)
    open = lambda do |*, **, &ready|
      opens += 1
      raise 'Vulkan returned -3' if broken_rebuild && opens == 2
      target = Target.new
      target.define_singleton_method(:prefill) do |ids,**options,&block|
        if losses.positive?
          losses -= 1
          raise fault, 'simulated fault'
        end
        super(ids,**options,&block)
      end
      ready.call(target)
    end
    Citron::Qwen4Verifier.stub(:open, open) { yield cache, -> { opens } }
  ensure
    cache.close
  end

  def test_device_loss_rebuilds_and_retries_once
    with_losing_cache(1) do |cache, opens|
      capture_io { assert_equal 0,warm(cache,[1,2,3]) }
      assert_equal [1,2],[cache.device_losses,opens.call]
      assert_nil cache.gpu_error
      assert_equal 2,warm(cache,[1,2,3,4])
    end
  end

  def test_invalid_output_rebuilds_retries_once_and_is_counted_apart
    with_losing_cache(1, fault: Citron::Compute::InvalidOutput) do |cache, opens|
      _, log = capture_io { assert_equal 0,warm(cache,[1,2,3]) }
      assert_equal [0,1,2],[cache.device_losses,cache.invalid_outputs,opens.call]
      assert_match(/GPU output invalid \(1 since start\).*retrying the request/m, log)
    end
    with_losing_cache(2, fault: Citron::Compute::InvalidOutput) do |cache, _|
      capture_io { assert_raises(Citron::Compute::InvalidOutput) { warm(cache,[1,2,3]) } }
      assert_equal 2, cache.invalid_outputs
    end
  end

  def test_candidate_rows_are_checked
    good = [7, 1.5, 3, -Float::INFINITY].pack('L<eL<e')
    Citron::Compute.check_candidates([good], 10, 'target')   # no error
    [[12, 1.0], [7, Float::NAN], [7, -Float::INFINITY]].each do |id, logit|
      assert_raises(Citron::Compute::InvalidOutput) { Citron::Compute.check_candidates([[id, logit].pack('L<e')], 10, 'target') }
    end
    assert_raises(Citron::Compute::InvalidOutput) { Citron::Compute.check_candidates([good, [3, 2.0, 1, Float::NAN].pack('L<eL<e')], 10, 'x') }
  end

  def test_second_device_loss_fails_the_request_but_leaves_a_working_device
    with_losing_cache(2) do |cache, opens|
      capture_io { assert_raises(Citron::Compute::DeviceLost) { warm(cache,[1,2,3]) } }
      assert_equal [2,3],[cache.device_losses,opens.call]
      assert_nil cache.gpu_error
      assert_equal 0,warm(cache,[1,2,3])
    end
  end

  def test_failed_rebuild_is_reported_until_a_request_succeeds
    with_losing_cache(1, broken_rebuild: true) do |cache, _|
      capture_io { assert_raises(RuntimeError) { warm(cache,[1,2,3]) } }
      assert_match(/rebuild failed/,cache.gpu_error)
      assert_equal 0,warm(cache,[1,2,3])
      assert_nil cache.gpu_error
    end
  end

  def test_wide_cached_graph_keeps_large_tails_after_a_short_first_request
    [31,511,1025,3969].each do |tokens|
      modes = Citron::Qwen4PromptGraph.tail_modes(4096,tokens)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_includes widths, 3968
      assert_includes widths, 1024
      assert_includes widths, 256
      assert_equal slots.uniq, slots
      assert_empty slots & [Citron::Compute::SAVE_STATE,Citron::Compute::LOAD_STATE]
    end
  end

  def test_four_sessions_restore_exact_rows_and_evict_the_least_recently_used
    with_cache do |cache|
      %w[A B C D].each { |k| assert_equal 0,warm(cache,[1,k,3],k) }
      assert_equal 2,warm(cache,[1,'A',9],'A')
      assert_equal 0,warm(cache,[1,'E',3],'E')
      assert_equal 2,warm(cache,[1,'C',3],'C')
      assert_equal 0,warm(cache,[1,'B',3],'B')
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  # Each 8,192-token slice is told the next slice's first tokens, so its last batch
  # reads their n-gram rows ahead; the last slice stops before the decoded token.
  def test_slices_pass_the_next_slices_tokens_for_read_ahead
    target = Target.new
    cache = Citron::PromptCache.new(nil,nil,32768)
    ids = (0...20000).to_a
    Citron::Qwen4Verifier.stub(:open, ->(*, **, &ready) { ready.call(target) }) { warm(cache,ids) }
    assert_equal [[0,8192],[8192,8192],[16384,3615]], target.prefills.map { _1.first(2) }
    assert_equal ids[8192,8192], target.prefills[0].last
    assert_equal ids[16384,3615], target.prefills[1].last
    assert_empty target.prefills[2].last
  ensure
    cache&.close
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3],'A')
      assert_equal 2,warm(cache,[1,2,3,4],'A')
      assert_equal 0,warm(cache,[1,2,3],'B')
      assert_equal 0,warm(cache,[1,2,3],'A')
    end
  end

  def test_parked_sessions_share_one_host_budget
    with_cache(ram_mib:1) do |cache|
      ids = Array.new(27000,7)
      %w[A B C D].each { |key| assert_equal 0,warm(cache,ids,key) }
      assert_equal ids.size-1,warm(cache,ids,'C')
      assert_equal 0,warm(cache,ids,'A')
    end
  end

  # The drafter must return to a saved state, but the chat before it is still valid.
  def test_cancelling_a_prompt_keeps_the_chat_up_to_the_last_checkpoint
    with_cache do |cache|
      warm(cache,[1,2,3,4])
      drafter = Struct.new(:state) do
        def rewind(state) = self.state = state
        def flush_injection; end
        def inject(*, **) = nil
        def state_bytes = 1
        def snapshot = :new
      end.new(:live)
      cache.instance_variable_set(:@drafter,drafter)
      cache.instance_variable_get(:@checkpoints).transform_values! { |target,_| [target,:saved] }
      timings = Object.new
      def timings.start_prompt(*); end
      def timings.advance_prompt(_) = raise(Citron::PromptCache::Cancelled)
      assert_raises(Citron::PromptCache::Cancelled) do
        cache.generate([1,2,3,4,5,6],0,sampling:@sampling,seed:1,reuse:true,timings:timings) { }
      end
      assert_equal :saved,drafter.state
      assert_equal 3,warm(cache,[1,2,3,4,5,6])
    end
  end

  def test_automatic_restore
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end

  # A chat title with other settings must neither reload the model nor lose the chat.
  def test_requests_with_other_settings_share_the_graphs
    targets = []
    open = lambda do |*, candidates:, **, &ready|
      targets << [candidates, Target.new]
      ready.call(targets.last.last)
    end
    cache = Citron::PromptCache.new(nil,nil,32768)
    Citron::Qwen4Verifier.stub(:open, open) do
      warm(cache,[1,2,3,4])
      [{reasoning: 'off'}, {temperature: 0}, {top_k: 4}, {repetition_penalty: 1.3}].each do |settings|
        @sampling = Citron::Sampling.new(**settings)
        assert_equal 3,warm(cache,[1,2,3,4])
        assert_same @sampling,targets.last.last.sampling
      end
      assert_equal [20],targets.map(&:first)
      @sampling = Citron::Sampling.new(top_k:21)
      assert_equal 3,warm(cache,[1,2,3,4])   # parked in host memory over the change
      assert_equal [20,64],targets.map(&:first)
    end
  ensure
    cache&.close
  end
end
