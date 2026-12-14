require_relative 'generation'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    # draft_stats: the last generation's DFlash2 proposals ({proposed:, accepted:}), or nil.
    attr_reader :cached_tokens, :device_losses, :invalid_outputs, :gpu_error, :draft_stats

    # images: a Vision::Encoder whose rows the prompt ids may contain (negative ids).
    # governor and pacer may be shared with earlier caches (per model, per server).
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, images: nil,
                   ngram: nil, governor: nil, pacer: nil)
      @images, @ngram = images, ngram
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
      @device_losses = @invalid_outputs = 0
      @pacer = pacer || PrefillPacer.new
      @governor = governor || (DFlash2::Governor.new if draft)
    end

    def close
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
    end

    # A lost device (GPU ring reset) kills every context: attempt releases them and the
    # next bind rebuilds the Vulkan state, re-uploading the weights. Parked sessions are
    # host copies and stay valid. Retry once if no token has been emitted yet.
    def generate(ids, limit, **options)
      attempts = 0
      begin
        emitted = false
        attempt(ids, limit, **options) do |id|
          emitted = true
          yield id
        end
      rescue Compute::DeviceLost => e
        attempts += 1
        if e.is_a?(Compute::InvalidOutput)
          @invalid_outputs += 1
          warn "citron: GPU output invalid (#{@invalid_outputs} since start): #{e.message}; rebuilding Vulkan state"
        else
          @device_losses += 1
          @pacer.shrink
          warn "citron: GPU device lost (#{@device_losses} since start): #{e.message}; rebuilding Vulkan state"
        end
        rebuild(options.fetch(:sampling).for_generation(@vocab, ids), ids.size-1)
        retrying = attempts == 1 && !emitted
        warn "citron: Vulkan state rebuilt, #{retrying ? 'retrying the request' : 'failing the request'}"
        retry if retrying
        raise
      end
    end

    private def rebuild(sampling, prompt_tokens)
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      bind(sampling, prompt_tokens)
      @gpu_error = nil
      warn 'citron: GPU rebuild took %.1f s' % (Process.clock_gettime(Process::CLOCK_MONOTONIC)-started)
    rescue StandardError => e
      @gpu_error = "GPU fault and the rebuild failed: #{e.message}"
      warn "citron: #{@gpu_error}"
      release_graph
      raise
    end

    private def attempt(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling,ids.size-1)
      @gpu_error = nil
      @draft_stats = nil
      if @images
        @target.images = @images
        @target.rope_positions = @images.rope_positions(ids)
      end
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos), pacer: @pacer) do |first,n|
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop)
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new if sampling.greedy_throughout?
        # Greedy decoding always drafts; sampled decoding drafts only while it pays.
        DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),(ENV['CITRON_DFLASH2_CONFIDENCE'] || 0.35).to_f,adaptive,
                       governor: sampling.greedy_throughout? ? nil : @governor,
                       stats: (@draft_stats = {proposed: 0, accepted: 0}),&emit)  # APU port: tunable confidence
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    # Load the GPU state a generation with these settings needs, ahead of it.
    def prepare(sampling, ids)
      bind(sampling.for_generation(@vocab, ids), ids.size-1)
    end

    private

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens,ngram:@ngram) do |target|
        @target = target
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        @checkpoints = {}
      end
      position
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def trim_parked(count, reserved_bytes)
      @parked.shift while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      @parked.delete_if { |entry| entry.key == @key } if @key
      points = @checkpoints.dup
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),@target.snapshot,
                            @drafter&.snapshot,points,bytes)
    end

    def checkpoint(position)
      @checkpoints.delete_if { |n,_| n % SPACING != 0 }
      bytes = state_bytes
      return if bytes > @budget
      @checkpoints.shift while !@checkpoints.empty? &&
        (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = [@target.snapshot,@drafter&.snapshot]
    end
  end
end
