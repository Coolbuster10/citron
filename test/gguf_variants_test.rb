require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron'
require_relative '../lib/citron/weights'

# Files of the same model by other writers: four numbers for every shape, F32 instead of BF16,
# and the n-gram table as Q4_0 inside the only file.
class GGUFVariantsTest < Minitest::Test
  GGUF, Weights = Citron::GGUF, Citron::Weights

  def write(tensors)
    text = ->(s) { [s.bytesize].pack('Q<') + s }
    offset = 0
    head = 'GGUF'.b + [3, tensors.size, 0].pack('L<Q<2')
    tensors.each do |name, dims, type, data|
      head << text.(name) << [dims.size, *dims, GGUF::TYPES.index(type), offset].pack("L<Q<#{dims.size}L<Q<")
      offset += (data.bytesize + 31) / 32 * 32
    end
    file = Tempfile.new
    file.binmode
    file.write(head.ljust((head.bytesize + 31) / 32 * 32, "\0"), *tensors.map { |t| t.last.ljust((t.last.bytesize + 31) / 32 * 32, "\0") })
    file.flush
    file
  end

  def test_shapes_with_ones_at_the_end
    data = "\0".b * 16
    file = write([['a', [2, 2, 1, 1], 'F32', data], ['b', [4, 1, 1, 1], 'F32', data], ['c', [1, 1, 1, 1], 'F32', data[0, 4]]])
    assert_equal [[2, 2], [4], [1]], GGUF.new(file.path).tensors.values.map(&:dims)
  end

  def test_f32_that_is_exactly_bf16
    values = Array.new(1024) { |i| (i % 200 - 100) / 64.0 }
    wide = values.pack('e*')
    assert_equal wide.unpack('S<*').each_slice(2).map(&:last).pack('S<*'), Weights.exact_bf16(wide, 'x')
    assert_raises(RuntimeError) { Weights.exact_bf16([0.1].pack('e'), 'x') }
  end

  def test_rows_of_a_q4_0_table
    # Two blocks: a scale (FP16 0.5) and 32 values of four bits, 8 is zero.
    block = [0x3800].pack('S<') + ("\x9a".b * 16)
    file = write([['x', [32, 1, 1, 1], 'F32', "\0".b * 128], ['per_layer_token_embd.weight', [32, 2, 1, 1], 'Q4_0', ([0].pack('S<') + "\0".b * 16) + block]])
    rows = Weights::MappedRows.new(file.path, GGUF.new(file.path).tensors.fetch('per_layer_token_embd.weight'))
    assert_equal [1.0] * 16 + [0.5] * 16, rows.gather([1]).unpack('e*')
  ensure
    rows&.close
  end
end
