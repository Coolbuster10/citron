require_relative 'native'

module Citron
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
    SAVE_STATE = 22
    LOAD_STATE = 23

    def self.record_state_transfers(ctx, ranges)
      [[SAVE_STATE,:output],[LOAD_STATE,:input]].each do |mode,method|
        check(begin_extra(ctx, mode-2))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    def self.read_state(arena, ranges)
      ranges.map { |offset,words| arena[offset*4,words*4] }
    end

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : "\0" * (words*4)
      end
    end

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    # VK_ERROR_DEVICE_LOST: the kernel reset the GPU, for example after a job ran past
    # its timeout. Every context on the device is dead and must be freed and recreated.
    class DeviceLost < RuntimeError; end
    # The GPU finished but its candidates are unusable (a token id outside the
    # vocabulary, a NaN logit, no finite top logit): handled like a lost device.
    class InvalidOutput < DeviceLost; end
    DEVICE_LOST = -4

    # Check candidate rows of (uint32 id, float32 logit) pairs; row 0 of each is the top
    # candidate. Lower candidates may be -inf (masked tokens), never NaN.
    def self.check_candidates(rows, vocab_size, where)
      rows.each_with_index do |row, i|
        pairs = row.unpack('L<e' * (row.bytesize / 8)).each_slice(2)
        bad = pairs.find { |id, logit| id >= vocab_size || logit.nan? }
        bad ||= pairs.first unless pairs.first&.last&.finite?
        next unless bad
        raise InvalidOutput, format('GPU returned an invalid %s candidate (row %d: token id %d, logit %p)', where, i, *bad)
      end
    end

    # Whether the GPU a context would open for gpu_index (nil: the preferred one) is
    # integrated, known before any context: graphs decide what to record from it.
    def self.integrated_gpu?(gpu_index = nil)
      (@integrated_gpu ||= {}).fetch(gpu_index) { @integrated_gpu[gpu_index] = probe_integrated(gpu_index) == 1 }
    end

    def self.check(status)
      raise DeviceLost, "Vulkan returned #{status} (device lost)" if status == DEVICE_LOST
      raise "Vulkan returned #{status}" unless status.zero?
    end

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
