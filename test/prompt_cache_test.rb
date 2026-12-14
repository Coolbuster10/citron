require 'minitest/autorun'
require_relative 'stub'
require_relative '../lib/citron/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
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
    def prefill(ids, pacer: nil)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data=nil)
      if data
        @rows = data.first(n)
      else
        @rows.first(n)
      end
    end
  end

  def setup
    @sampling = Citron::Sampling.new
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

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citron::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end
end
