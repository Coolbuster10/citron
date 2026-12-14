require 'minitest/autorun'
require_relative '../lib/citron/rope_positions'
require_relative '../lib/citron/chat'

class RopePositionsTest < Minitest::Test
  # A 3-wide, 2-tall image: llama.cpp's offsets (t, row, col) per row, raster order.
  Image = Struct.new(:size, :positions, :n_pos)
  GRID = Image.new(6, [[0,0,0],[0,0,1],[0,0,2],[0,1,0],[0,1,1],[0,1,2]].flatten.pack('L*'), 3)

  def test_text_rows_use_one_position_and_the_row_three_back
    rope = Citron::RopePositions.text
    assert_equal [[5,5,5,2,2,2],[6,6,6,3,3,3]].flatten, rope.rows(5,2).unpack('L*')
    assert_equal [0,0,0,0,0,0], rope.rows(0,1).unpack('L*')
  end

  def test_image_rows_and_the_text_after_them
    rope = Citron::RopePositions.new([[2,GRID]])
    assert_equal [1,1,1], rope.at(1)
    assert_equal [2,2,2], rope.at(2)                     # first image row: (p, p, p)
    assert_equal [2,3,4], rope.at(7)                     # last: (p, p+1, p+2)
    assert_equal [5,5,5], rope.at(8)                     # text resumes at p + max(rows, cols)
    assert_equal [6,6,6,2,3,3], rope.rows(9,1).unpack('L*')  # row 9 at 6; its pool starts at image row 6
    assert_equal [8,8,8,5,5,5], rope.rows(11,1).unpack('L*')
  end

  def test_two_images_shift_cumulatively
    rope = Citron::RopePositions.new([[0,GRID],[7,GRID]])
    assert_equal [3,3,3], rope.at(6)
    assert_equal [4,4,5], rope.at(8)                     # second image starts at text position 4
    assert_equal [7,7,7], rope.at(13)
  end

  def test_chat_renders_images_as_markers_only_with_vision
    message = [{'role'=>'user','content'=>[{'type'=>'image_url','image_url'=>{'url'=>'data:image/png;base64,AA=='}},
                                           {'type'=>'text','text'=>'What is this?'}]}]
    sampling = Citron::Sampling.new(reasoning: 'off')
    chat = Citron::Chat.new(message, [], 'auto', vision: true)
    assert_includes chat.prompt(sampling), "#{Citron::Vision::MARKER}What is this?"
    assert_equal ['data:image/png;base64,AA=='], chat.images
    chat.prompt(sampling)
    assert_equal 1, chat.images.size
    refute_includes Citron::Chat.new(message, [], 'auto').prompt(sampling), Citron::Vision::MARKER
    bad = [{'role'=>'user','content'=>"x#{Citron::Vision::MARKER}"}]
    assert_raises(ArgumentError) { Citron::Chat.new(bad, [], 'auto', vision: true).prompt(sampling) }
  end
end
