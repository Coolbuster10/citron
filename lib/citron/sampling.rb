require_relative 'notice'

module Citron
  class Sampling
    EFFORTS = %w[off low high xhigh].freeze
    DEFAULT_EFFORT = 'high'.freeze
    HISTORY = 64
    MOST = 64   # candidates that the GPU returns
    attr_reader :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty

    def self.for_prompt(text, raw_prompt: false, reasoning: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || text.start_with?('<|im_start|>')
      new(reasoning: reasoning, **options)
    end

    def initialize(reasoning: nil, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: 0.0, presence_penalty: nil, repetition_penalty: 1.0)
      raise ArgumentError, 'unknown reasoning effort' if reasoning && !EFFORTS.include?(reasoning)
      @reasoning = reasoning
      # Every number that llama.cpp accepts, with its meaning there, or the nearest that is possible here.
      @temperature = nearest('temperature', temperature || (reasoning == 'off' ? 0.7 : 1.0)) { |v| [v,0].max }
      @reasoning_temperature = nearest('reasoning_temperature', reasoning_temperature) { |v| [v,0].max } unless reasoning_temperature.nil?
      @top_k = nearest('top_k', top_k || 20) { |v| v.to_i.between?(1,MOST) ? v.to_i : MOST }   # 0 and below: no limit
      @top_p = nearest('top_p', top_p || (reasoning == 'off' ? 0.80 : 0.95)) { |v| v.clamp(0,1) }
      @min_p = nearest('min_p', min_p) { |v| v.clamp(0,1) }
      @presence_penalty = nearest('presence_penalty', presence_penalty || (reasoning == 'off' ? 1.5 : 0.0)) { |v| v }
      @repetition_penalty = nearest('repetition_penalty', repetition_penalty) { |v| v.positive? ? v : 1.0 }
    end

    private def nearest(name, value)
      raise ArgumentError, "#{name} must be a finite number" unless value.is_a?(Numeric) && value.finite?
      near = yield(value)
      Notice.once("#{name} #{value} is not possible, #{near} is used") unless near == value
      near
    end

    # Formatted chat begins generation just after <think> or </think>. For raw
    # input only an explicit opening token at the end enables the override.
    def for_generation(vocab, ids)
      return self if @reasoning_temperature.nil? || @reasoning_temperature == @temperature
      return self unless ids.last == Vocab.tokens(vocab, '<think>').fetch(0)
      dup.start_thinking(self, Vocab.tokens(vocab, '</think>').fetch(0))
    end

    protected def start_thinking(answer, end_token)
      @answer, @end_token = answer, end_token
      @temperature = @reasoning_temperature
      self
    end

    def after_token(id)
      following = id == @end_token ? @answer : self
      return following unless @rule
      # Not allowed: a draft that the target will refuse, or a call that ended early.
      rule = @rule.after(id) || (id == @rule.last ? @outside : @rule)
      rule.equal?(@rule) && following.equal?(self) ? self : following.with_rule(rule, @outside)
    end

    # rule: a ToolRule, which keeps the model from writing tool calls that cannot be run.
    def with_rule(rule, outside = rule) = dup.tap { |copy| copy.follow(rule, outside) }

    protected def follow(rule, outside) = (@rule, @outside = rule, outside)

    # To write something again that came out wrong, which without chance would come out the same.
    def loosened
      return self unless @temperature.zero?
      dup.tap { |copy| copy.instance_variable_set(:@temperature, 1.0) }
    end
    def greedy_throughout? = @temperature.zero? && (!@answer || @answer.temperature.zero?)

    def reasoning_off? = @reasoning == 'off'
    def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0

    # In llama.cpp's order: top-p and min-p choose by the model's own probabilities, then comes the temperature.
    def self.distribution(ids, logits, temp, top_p=1.0, min_p=0.0)
      peak = logits.max
      return {ids[logits.index(peak)]=>1.0} if temp.zero?
      kept = ids.size
      if top_p < 1 || min_p.positive?
        values = logits.map { |v| Math.exp(v-peak) }
        limit, count = top_p*values.sum, 0.0
        kept = values.index { |v| (count += v) >= limit }&.succ || kept if top_p < 1
        kept = [values.first(kept).index { |v| v < min_p } || kept, 1].max
      end
      values = logits.first(kept).map { |v| Math.exp((v-peak)/temp) }
      sum = values.sum
      ids.first(kept).zip(values).to_h { |id,v| [id,v/sum] }
    end

    def target(row)
      pairs = row.unpack('L<e'*(row.bytesize/8)).each_slice(2)
      if @rule&.inside?
        pairs = pairs.select { |id, logit| logit.finite? && @rule.after(id) }
        # The call ends here, unusable. The server then has it written again; a guess could be a call that nobody meant.
        return {@rule.last=>1.0} if pairs.empty?
      end
      ids, logits = pairs.first(@top_k).transpose
      Sampling.distribution(ids,logits,@temperature,@top_p,@min_p)
    end

    def self.draw(dist,rng)
      r = rng.rand*dist.values.sum
      dist.each { |id,w| return id if (r-=w)<0 }
      dist.keys.last
    end

    def sample(row,rng)
      Sampling.draw(target(row),rng)
    end

    def format_prompt(text)
      return text unless @reasoning
      header = "<|im_start|>system\nReasoning effort is set to #{@reasoning}."
      if text.start_with?('<|im_start|>')
        # Keep user/system turns and any tool descriptions in the effort header.
        previous = /\A<\|im_start\|>system\nReasoning effort is set to (?:off|low|high|xhigh)\.(?=\n\n|<\|im_end\|>)/
        text = text.match?(previous) ? text.sub(previous, header) : header + "<|im_end|>\n" + text
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = header + "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text + "<|im_start|>assistant\n<think>" + (@reasoning == 'off' ? '</think>' : '')
    end
  end
end
