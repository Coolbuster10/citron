# Minitest 6 no longer provides Object#stub. The tests only replace a method for
# the length of a block, so they bring their own when minitest lacks it.
unless Object.method_defined?(:stub)
  class Object
    def stub(name, value)
      own = singleton_class.instance_methods(false).include?(name) || singleton_class.private_instance_methods(false).include?(name)
      original = singleton_class.instance_method(name) if own
      define_singleton_method(name) do |*args, **kwargs, &block|
        value.respond_to?(:call) ? value.call(*args, **kwargs, &block) : value
      end
      yield self
    ensure
      if original
        singleton_class.define_method(name, original)
      else
        singleton_class.remove_method(name) if singleton_class.instance_methods(false).include?(name)
      end
    end
  end
end
