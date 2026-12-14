require 'minitest/autorun'
require_relative 'stub'
require_relative '../lib/citron/vision'

class VisionTest < Minitest::Test
  def test_data_urls_decode_and_other_sources_are_checked
    assert_equal 'GIF89a', Citron::Vision.fetch("data:image/gif;base64,#{['GIF89a'].pack('m0')}")
    assert_raises(ArgumentError) { Citron::Vision.fetch('data:image/png;base64,***') }
    assert_raises(ArgumentError) { Citron::Vision.fetch('file:///etc/passwd') }
    %w[http://127.0.0.1/a.png http://192.168.1.2/a.png http://100.64.0.1/a.png http://[::1]/a.png http://localhost/a.png].each do |url|
      error = assert_raises(ArgumentError) { Citron::Vision.fetch(url) }
      assert_match(/local or private/, error.message)
    end
  end

  # A 2x2-row image: mtmd's chunks are <|vision_start|>, the rows, <|vision_end|>.
  def test_tokens_splice_image_rows_with_their_own_ids
    rows = [1.0,2.0, 3.0,4.0, 5.0,6.0, 7.0,8.0].pack('e*')
    positions = [[0,0,0],[0,0,1],[0,1,0],[0,1,1]].flatten.pack('L*')
    chunks = [[:text,[53]],[:image,rows,positions,2],[:text,[54]]]
    encoder = Citron::Vision::Encoder.new('mmproj.gguf', :vocab, 2, log: ->(_) {})
    Citron::Vision.stub(:native_open, :ctx) do
      Citron::Vision.stub(:native_encode, chunks) do
        Citron::Vocab.stub(:tokens, ->(_,text) { text.bytes }) do
          ids = encoder.tokens("A#{Citron::Vision::MARKER}B", ['data:image/png;base64,AAAA'])
          assert_equal [65,53], ids.first(2)
          assert_equal [54,66], ids.last(2)
          image = ids[2,4]
          assert image.all?(&:negative?)
          assert_equal [0,1,2,3], image.map { |id| Citron::Vision.index(id) }
          assert_equal [5.0,6.0], encoder.row(image[2]).unpack('e*')
          rope = encoder.rope_positions(ids)
          assert_equal [[2,2,2],[2,3,3],[4,4,4],[5,5,5]], [2,5,6,7].map { |r| rope.at(r) }
          assert_equal ids, encoder.tokens("A#{Citron::Vision::MARKER}B", ['data:image/png;base64,AAAA'])
        end
      end
    end
  end
end
