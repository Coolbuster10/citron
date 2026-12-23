require 'minitest/autorun'
require 'timeout'
require_relative '../lib/citron/prompt_cache'

# The n-gram read-ahead of a prompt batch runs on its own thread while the batch is on
# the GPU. It must be joined before the batch's call returns or raises, and before the
# mapping it reads is closed.
class PrefillReadaheadTest < Minitest::Test
  # Records the kernel read-ahead requests; `hold` blocks the request until released.
  class Shard
    attr_reader :events, :active, :most, :threads
    def initialize(hold: nil, fail: false)
      @hold, @fail, @events, @active, @most, @lock, @threads = hold, fail, [], 0, 0, Mutex.new, []
    end
    def prefetch_packed(rows)
      @lock.synchronize { @active += 1; @most = [@most, @active].max; @threads << Thread.current }
      raise IOError, 'simulated read-ahead failure' if @fail
      @hold&.pop
      @events << (@closed ? :read_after_close : :read)
    ensure
      @lock.synchronize { @active -= 1 }
    end
    def close
      @events << :closed
      @closed = true
    end
  end

  def embedding(shard)
    e = Citron::Qwen4Embedding.allocate
    e.instance_variable_set(:@history, [1, 1])
    e.instance_variable_set(:@shard, shard)
    e.instance_variable_set(:@main, Struct.new(:close).new)
    e.define_singleton_method(:ple_rows) { |ids| @history.replace([9, 9]); [ids.pack('L*'), ids.pack('L*')] }
    e
  end

  def readahead(e) = e.instance_variable_get(:@readahead)

  def test_read_ahead_overlaps_the_batch_and_is_joined_when_it_returns
    hold = Queue.new
    shard = Shard.new(hold: hold)
    e = embedding(shard)
    result = Timeout.timeout(5) do
      e.prefetch([4, 5, 6]) do
        hold << :go                      # the batch lets the read-ahead finish: they run at once
        :batch
      end
    end
    assert_equal :batch, result
    assert_equal [:read], shard.events
    assert_nil readahead(e)
    assert_equal [1, 1], e.instance_variable_get(:@history)
  end

  def test_short_or_missing_read_ahead_just_runs_the_batch
    shard = Shard.new
    e = embedding(shard)
    assert_equal 1, e.prefetch(nil) { 1 }
    assert_equal 2, e.prefetch([7]) { 2 }
    assert_empty shard.events
  end

  def test_a_cancelled_request_leaves_no_read_ahead_running
    hold = Queue.new
    shard = Shard.new(hold: hold)
    e = embedding(shard)
    Timeout.timeout(5) do
      assert_raises(Citron::PromptCache::Cancelled) do
        e.prefetch([4, 5, 6]) do
          hold << :go
          raise Citron::PromptCache::Cancelled
        end
      end
    end
    assert_nil readahead(e)
    refute shard.threads.first.alive?
    refute_equal Thread.current, shard.threads.first
    assert_equal [:read], shard.events
  end

  def test_a_failed_read_ahead_is_logged_and_the_batch_continues
    e = embedding(Shard.new(fail: true))
    out, err = capture_io { assert_equal :batch, e.prefetch([4, 5]) { :batch } }
    assert_empty out
    assert_match(/n-gram read-ahead failed \(simulated read-ahead failure\)/, err)
    assert_nil readahead(e)
  end

  def test_one_read_ahead_at_a_time
    shard = Shard.new
    e = embedding(shard)
    e.prefetch([1, 2]) { e.prefetch([3, 4]) { e.prefetch([5, 6]) { :inner } } }
    assert_equal 1, shard.most
    assert_equal 3, shard.events.size
  end

  # A model swap, idle unload, device-loss rebuild or shutdown closes the embedding;
  # close waits for a read-ahead still running in a prefill on another thread.
  def test_closing_during_a_prefill_waits_for_the_read_ahead
    hold = Queue.new
    shard = Shard.new(hold: hold)
    e = embedding(shard)
    started, batch_done = Queue.new, Queue.new
    prefill = Thread.new { e.prefetch([4, 5, 6]) { started << true; batch_done.pop } }
    started.pop
    closer = Thread.new { e.close }
    sleep 0.05
    assert closer.alive?, 'close must wait for the read-ahead'
    hold << :go
    Timeout.timeout(5) { closer.join }
    batch_done << true
    Timeout.timeout(5) { prefill.join }
    assert_equal [:read, :closed], shard.events
  end

  # The verifier reads ahead into the following tokens from its last batch.
  def verifier(following_calls)
    v = Citron::Qwen4Verifier.allocate
    graph = Struct.new(:tail_modes).new([[4, 2], [2, 3]])
    { :@active => [[graph, nil, nil]], :@batch => 8, :@position => 0, :@capacity => 100, :@integrated => false }.each { v.instance_variable_set(*_1) }
    v.define_singleton_method(:forward) do |ids, mode, head, upcoming: nil, **|
      following_calls << [ids.size, upcoming]
      @position += ids.size
    end
    v
  end

  def test_the_last_batch_reads_the_following_tokens_ahead
    calls = []
    ids = (0...14).to_a
    verifier(calls).prefill(ids, following: (14...30).to_a) { |*| }
    # Every batch reads the next width's tokens, past the end of ids into the following ones.
    assert_equal [[8, (8...16).to_a], [4, (12...16).to_a], [2, [14, 15]]], calls
    calls.clear
    verifier(calls).prefill(ids) { |*| }
    assert_equal [], calls.last.last
  end
end
