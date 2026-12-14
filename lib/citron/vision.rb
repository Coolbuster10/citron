require 'digest'
require 'etc'
require 'ipaddr'
require 'net/http'
require 'socket'
require 'uri'
require_relative 'native'
require_relative 'rope_positions'

module Citron
  # Images for Qwen 4 through llama.cpp's mtmd vision encoder, on the CPU and
  # loaded on the first image. An image's rows enter the token sequence as
  # negative ids made of its content hash and the row index, so the prompt
  # cache matches a prefix only where the same image sits at the same place.
  module Vision
    MARKER = "\u{F0000}image\u{F0000}".freeze   # stands for an image in rendered chat text
    INDEX_BITS = 12                             # up to 4096 rows per image
    MAX_BYTES = 20 * 1024**2
    TIMEOUT = 15
    CACHE_BYTES = 512 * 1024**2                 # encoded rows kept for later turns

    # size rows of width floats (packed), their (t, h, w) offsets and the
    # number of text positions the image takes.
    Image = Struct.new(:key, :before, :rows, :positions, :n_pos, :after, :size)

    def self.image_row?(id) = id.negative?
    def self.key(id) = (-id-1) >> INDEX_BITS
    def self.index(id) = (-id-1) & ((1 << INDEX_BITS)-1)

    class Encoder
      def initialize(path, vocab, width, log: method(:warn))
        @path, @vocab, @width, @log = path, vocab, width, log
        @images = {}
        @lock = Mutex.new
      end

      def loaded? = !@context.nil?

      # Token ids for a rendered prompt whose MARKERs stand for these image sources
      # (data: or http(s): URLs), in order.
      def tokens(text, sources)
        pieces = text.split(MARKER, -1)
        raise ArgumentError, 'image count does not match the prompt' unless pieces.size == sources.size+1
        images = sources.map { |source| encode(Vision.fetch(source)) }
        ids = []
        pieces.each_with_index do |piece,i|
          ids.concat(Vocab.tokens(@vocab,piece)) unless piece.empty?
          next unless (image = images[i])
          ids.concat(image.before).concat(rows(image)).concat(image.after)
        end
        trim(images)
        ids
      end

      def rope_positions(ids)
        spans = []
        ids.each_with_index { |id,i| spans << [i,image(id)] if id.negative? && Vision.index(id).zero? }
        spans.empty? ? RopePositions.text : RopePositions.new(spans)
      end

      # The embedding of one image row.
      def row(id) = image(id).rows.byteslice(Vision.index(id)*@width*4,@width*4)

      # Free the encoder and the encoded images; the next image loads it again.
      def close
        @lock.synchronize do
          Vision.native_close(@context) if @context
          @context = nil
          @images.clear
        end
      end

      private

      def image(id) = @images.fetch(Vision.key(id)) { raise ArgumentError, 'image rows are no longer available' }
      def rows(image) = Array.new(image.size) { |i| -((image.key << INDEX_BITS) | i) - 1 }

      def encode(bytes)
        key = Digest::SHA256.digest(bytes).unpack1('Q>') >> 16
        @lock.synchronize do
          if (cached = @images.delete(key))
            return @images[key] = cached
          end
          load unless @context
          started = clock
          before, (kind, data, positions, n_pos), after = Vision.native_encode(@context, bytes)
          raise ArgumentError, 'unexpected image chunks' unless before&.first == :text && kind == :image && after&.first == :text
          size = data.bytesize / (@width*4)
          raise ArgumentError, 'image has too many rows' if size >= 1 << INDEX_BITS
          @log.call('citron: image encoded in %.2f s, %d rows, %d positions' % [clock-started,size,n_pos])
          @images[key] = Image.new(key,before[1],data,positions,n_pos,after[1],size)
        end
      end

      def load
        rss = Vision.rss_mib
        started = clock
        @context = Vision.native_open(@path,@vocab,@width,[Etc.nprocessors/2,1].max)
        @log.call('citron: vision encoder loaded in %.2f s, process memory +%d MiB (CPU, no GPU memory)' %
                  [clock-started,Vision.rss_mib-rss])
      end

      # Keep the newest images within CACHE_BYTES, and always this request's.
      def trim(current)
        @lock.synchronize do
          keep = current.map(&:key)
          while @images.sum { |_,image| image.rows.bytesize } > CACHE_BYTES
            key = @images.keys.find { |k| !keep.include?(k) } or break
            @images.delete(key)
          end
        end
      end

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    end

    # Like llama-server without --media-allow-private-urls: no loopback, private,
    # link-local, carrier-grade NAT (Tailscale) or unique-local addresses.
    BLOCKED = %w[0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.168.0.0/16
                 ::/128 ::1/128 fc00::/7 fe80::/10].map { |net| IPAddr.new(net) }.freeze

    def self.public_address(host)
      addresses = Addrinfo.getaddrinfo(host, nil, nil, :STREAM).map { |a| IPAddr.new(a.ip_address) }.uniq
      raise ArgumentError, 'could not resolve the image host' if addresses.empty?
      addresses.each do |ip|
        ip = ip.native   # IPv4-mapped IPv6 as IPv4
        raise ArgumentError, 'image URLs may not point to local or private addresses' if BLOCKED.any? { |net| net.family == ip.family && net.include?(ip) }
      end
      addresses.first.native.to_s
    end

    def self.rss_mib = File.read('/proc/self/status')[/VmRSS:\s+(\d+)/,1].to_i / 1024

    # Image bytes from an OpenAI image_url: a base64 data URL or an http(s) URL
    # (at most MAX_BYTES, TIMEOUT seconds, three redirects).
    def self.fetch(source, redirects = 3)
      raise ArgumentError, 'expected an image URL' unless source.is_a?(String)
      if (match = /\Adata:image\/[\w.+-]+;base64,/i.match(source))
        raise ArgumentError, 'image is too large' if source.bytesize > MAX_BYTES*4/3+64
        return match.post_match.delete("\r\n").unpack1('m0')   # strict Base64
      end
      uri = URI.parse(source)
      raise ArgumentError, 'image URLs must be data:, http: or https:' unless %w[http https].include?(uri.scheme) && uri.host
      address = public_address(uri.hostname)
      http = Net::HTTP.new(uri.host, uri.port)
      http.ipaddr = address   # connect to the address that was checked
      http.use_ssl = uri.scheme == 'https'
      http.open_timeout = http.read_timeout = TIMEOUT
      http.start do
        http.request(Net::HTTP::Get.new(uri)) do |response|
          if response.is_a?(Net::HTTPRedirection) && redirects.positive?
            return fetch(URI.join(source, response['location']).to_s, redirects-1)
          end
          raise ArgumentError, "image URL returned HTTP #{response.code}" unless response.is_a?(Net::HTTPOK)
          raise ArgumentError, 'image is too large' if response['content-length'].to_i > MAX_BYTES
          body = +''.b
          response.read_body do |chunk|
            body << chunk
            raise ArgumentError, 'image is too large' if body.bytesize > MAX_BYTES
          end
          return body
        end
      end
    rescue ArgumentError
      raise
    rescue URI::Error, SocketError, IPAddr::Error, SystemCallError, Timeout::Error, OpenSSL::SSL::SSLError, Net::HTTPBadResponse, EOFError => e
      raise ArgumentError, "could not fetch the image: #{e.message}"
    end
  end
end
