module Citron
  # What a request asks for and does not get exactly. One line in the log for each, not one per request.
  module Notice
    @told = {}

    def self.once(text)
      return if @told[text]
      @told[text] = true
      warn "citron: #{text}"
    end
  end
end
