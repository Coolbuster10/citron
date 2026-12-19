require 'minitest/autorun'
require 'minitest/mock'
require 'webrick'
require_relative '../lib/citron/image_fetch'

class ImageFetchTest < Minitest::Test
  Fetch = Citron::ImageFetch
  PUBLIC = '93.184.215.14'

  # Resolve host names to fixed answers.
  def resolving(answers, &block)
    lookup = lambda do |host, *|
      Array(answers.fetch(host) { raise SocketError, "unknown host #{host}" }).map { |ip| Addrinfo.tcp(ip, 0) }
    end
    Addrinfo.stub(:getaddrinfo, lookup, &block)
  end

  def refused(host, answers = {})
    resolving(answers) do
      assert_match(/local or private/, assert_raises(ArgumentError) { Fetch.public_address(host) }.message, host)
    end
  end

  def test_blocks_every_non_public_range
    %w[0.0.0.0 0.1.2.3 10.0.0.1 10.255.255.255 100.64.0.1 100.100.100.100 100.127.255.254 127.0.0.1 127.8.9.10
       169.254.169.254 172.16.0.1 172.31.255.255 192.0.0.8 192.168.1.2 198.18.0.1 198.19.255.255
       224.0.0.1 239.255.255.250 240.0.0.1 255.255.255.255].each { |ip| refused(ip, ip => ip) }
    %w[:: ::1 ::7f00:1 ::ffff:127.0.0.1 ::ffff:10.0.0.1 ::ffff:100.64.0.1 ::ffff:169.254.169.254
       64:ff9b::a00:1 64:ff9b:1::1 100::1 2002:a00:1::1 2002:7f00:1::1
       fc00::1 fd7a:115c:a1e0::1 fe80::1 febf::1 fec0::1 ff02::1].each { |ip| refused(ip, ip => ip) }
  end

  def test_public_addresses_pass
    %w[93.184.215.14 8.8.8.8 100.63.255.255 100.128.0.1 172.32.0.1 192.0.1.1 2606:2800:220:1:248:1893:25c8:1946
       ::ffff:8.8.8.8].each do |ip|
      resolving(ip => ip) { assert_equal IPAddr.new(ip).native.to_s, Fetch.public_address(ip) }
    end
  end

  # Names are resolved, and every address they resolve to must be public.
  def test_host_names_are_checked_by_their_resolved_addresses
    refused('localhost', 'localhost' => ['127.0.0.1', '::1'])
    refused('tailnet.example', 'tailnet.example' => '100.101.102.103')
    refused('rebind.example', 'rebind.example' => [PUBLIC, '10.0.0.7'])   # one private answer is enough
    refused('v6.example', 'v6.example' => [PUBLIC, 'fd00::7'])
    resolving('cdn.example' => [PUBLIC, '2606:4700::1']) { assert_equal PUBLIC, Fetch.public_address('cdn.example') }
    resolving({}) { assert_raises(SocketError) { Fetch.public_address('nowhere.example') } }
  end

  def test_only_http_and_https
    %w[file:///etc/passwd ftp://example.com/a.png gopher://example.com/ http:/a.png].each do |url|
      assert_raises(ArgumentError) { Fetch.fetch(url) }
    end
  end

  # A real server on loopback that the test lets through as "public.test" only.
  def with_server(routes)
    server = WEBrick::HTTPServer.new(BindAddress: '127.0.0.1', Port: 0, Logger: WEBrick::Log.new(File::NULL), AccessLog: [])
    routes.each { |path, handler| server.mount_proc(path) { |req, res| handler.(req, res) } }
    thread = Thread.new { server.start }
    port = server.config[:Port]
    original = Fetch.method(:public_address)
    checked = []
    gate = ->(host) { checked << host; host == 'public.test' ? '127.0.0.1' : original.(host) }
    proxy = ENV['http_proxy']
    ENV['http_proxy'] = 'http://10.9.9.9:3128'   # must be ignored
    Fetch.stub(:public_address, gate) { yield port, checked }
  ensure
    ENV['http_proxy'] = proxy
    server&.shutdown
    thread&.join
  end

  def test_fetches_through_the_checked_address_without_a_proxy
    with_server('/a.png' => ->(_, res) { res.body = 'PNGDATA' }) do |port, checked|
      assert_equal 'PNGDATA', Fetch.fetch("http://public.test:#{port}/a.png")
      assert_equal ['public.test'], checked
    end
  end

  def test_redirects_are_checked_like_the_first_url
    with_server('/to-private' => ->(_, res) { res.set_redirect(WEBrick::HTTPStatus::Found, 'http://10.0.0.5/a.png') },
                '/to-loopback' => ->(_, res) { res.set_redirect(WEBrick::HTTPStatus::Found, 'http://127.0.0.1:1/a.png') },
                '/to-v6' => ->(_, res) { res.set_redirect(WEBrick::HTTPStatus::MovedPermanently, 'http://[::ffff:192.168.0.1]/') },
                '/to-file' => ->(_, res) { res.set_redirect(WEBrick::HTTPStatus::Found, 'file:///etc/passwd') },
                '/nowhere' => ->(_, res) { res.status = 302 },
                '/loop' => ->(_, res) { res.set_redirect(WEBrick::HTTPStatus::Found, '/loop') }) do |port, checked|
      base = "http://public.test:#{port}"
      %w[/to-private /to-loopback /to-v6].each do |path|
        assert_match(/local or private/, assert_raises(ArgumentError) { Fetch.fetch(base + path) }.message, path)
      end
      assert_equal %w[public.test 10.0.0.5 public.test 127.0.0.1 public.test ::ffff:192.168.0.1], checked
      assert_raises(ArgumentError) { Fetch.fetch("#{base}/to-file") }
      assert_match(/without a location/, assert_raises(ArgumentError) { Fetch.fetch("#{base}/nowhere") }.message)
      assert_match(/HTTP 302/, assert_raises(ArgumentError) { Fetch.fetch("#{base}/loop") }.message)   # after three redirects
    end
  end

  def test_size_limit
    big = 'x' * (Fetch::MAX_BYTES + 1)
    with_server('/big' => ->(_, res) { res.body = big },
                '/chunked' => ->(_, res) { res.chunked = true; res.body = big }) do |port, _|
      %w[/big /chunked].each do |path|
        assert_match(/too large/, assert_raises(ArgumentError) { Fetch.fetch("http://public.test:#{port}#{path}") }.message)
      end
    end
  end
end
