require 'ipaddr'
require 'net/http'
require 'socket'
require 'uri'

module Citron
  # Image bytes behind an http(s) image_url, as llama-server fetches them
  # without --media-allow-private-urls: public addresses only, at most
  # MAX_BYTES, TIMEOUT seconds per connection step, three redirects. The host
  # name is resolved here and every address it resolves to must be public; the
  # connection goes to the checked address (never through a proxy, which would
  # resolve the name itself), and each redirect is checked the same way.
  module ImageFetch
    MAX_BYTES = 20 * 1024**2
    TIMEOUT = 15
    BLOCKED = %w[
      0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.0.0.0/24 192.168.0.0/16
      198.18.0.0/15 224.0.0.0/4 240.0.0.0/4
      ::/96 ::1/128 64:ff9b::/96 64:ff9b:1::/48 100::/64 2002::/16 fc00::/7 fe80::/10 fec0::/10 ff00::/8
    ].map { |net| IPAddr.new(net) }.freeze
    # Above: this network, private (RFC 1918), carrier-grade NAT (Tailscale),
    # loopback, link-local, IETF protocol assignments, benchmarking, multicast,
    # reserved and broadcast; IPv6 unspecified and IPv4-compatible, loopback,
    # NAT64 and 6to4 (both embed an IPv4 address), discard, unique-local,
    # link-local, site-local and multicast. IPv4-mapped IPv6 is checked as IPv4.

    def self.fetch(url, redirects = 3)
      uri = URI.parse(url)
      raise ArgumentError, 'image URLs must be data:, http: or https:' unless %w[http https].include?(uri.scheme) && uri.host
      http = Net::HTTP.new(uri.host, uri.port, nil)   # no proxy from the environment
      http.ipaddr = public_address(uri.hostname)   # connect to the address that was checked
      http.use_ssl = uri.scheme == 'https'
      http.open_timeout = http.read_timeout = TIMEOUT
      http.start do
        http.request(Net::HTTP::Get.new(uri)) do |response|
          if response.is_a?(Net::HTTPRedirection) && redirects.positive?
            raise ArgumentError, 'image URL redirected without a location' unless response['location']
            return fetch(URI.join(url, response['location']).to_s, redirects-1)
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

    def self.public_address(host)
      addresses = Addrinfo.getaddrinfo(host, nil, nil, :STREAM).map { |a| IPAddr.new(a.ip_address).native }.uniq
      raise ArgumentError, 'could not resolve the image host' if addresses.empty?
      if addresses.any? { |ip| blocked?(ip) }
        raise ArgumentError, 'image URLs may not point to local or private addresses'
      end
      addresses.first.to_s
    end

    def self.blocked?(ip) = BLOCKED.any? { |net| net.family == ip.family && net.include?(ip) }
  end
end
