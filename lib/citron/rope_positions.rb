module Citron
  # RoPE positions of sequence rows for Qwen 4's multi-section RoPE, as llama.cpp
  # (mtmd) assigns them. A text row uses one position in every section. An image
  # starting at text position p puts its rows at (p, p+row, p+col), and the text
  # after it continues at p+n_pos (n_pos = max(rows, cols)), not at p+rows*cols.
  # Each row also carries the position of the row three back: a four-key pool's
  # index key is rotated to its first member.
  class RopePositions
    # positions: packed uint32 (t, h, w) offsets per image row.
    Span = Struct.new(:start, :size, :positions, :n_pos, :shift)

    def self.text = new([])

    # spans: [[start row, image]] in order; image responds to size, positions, n_pos.
    def initialize(spans)
      shift = 0
      @spans = spans.map do |start, image|
        span = Span.new(start, image.size, image.positions, image.n_pos, shift)
        shift += image.size - image.n_pos
        span
      end
      raise ArgumentError, 'overlapping images' if @spans.each_cons(2).any? { |a,b| b.start < a.start+a.size }
    end

    def text? = @spans.empty?

    def at(row)
      span = @spans.reverse_each.find { |s| s.start <= row }
      return [row]*3 unless span
      if row < span.start+span.size
        base = span.start - span.shift
        t, h, w = span.positions.byteslice((row-span.start)*12, 12).unpack('L3')
        [base+t, base+h, base+w]
      else
        [row - span.shift - span.size + span.n_pos]*3
      end
    end

    # Six words per row: its own (t, h, w), then that of the row three back.
    def rows(first, count)
      if text?
        return (first...first+count).flat_map { |r| [r,r,r,r-3,r-3,r-3] }.pack('L<*') if first >= 3
        return (first...first+count).flat_map { |r| [r,r,r] + [[r-3,0].max]*3 }.pack('L<*')
      end
      (first...first+count).flat_map { |r| at(r) + at([r-3,0].max) }.pack('L<*')
    end
  end
end
