from types import SimpleNamespace

from harness.adapters.anthropic_adapter import AnthropicAdapter


def test_cached_input_counts_toward_compaction():
    usage = SimpleNamespace(
        input_tokens=100, cache_read_input_tokens=600,
        cache_creation_input_tokens=100, output_tokens=20,
    )
    message = SimpleNamespace(usage=usage)
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: message))
    adapter = AnthropicAdapter(client=client, context_limit=1000)

    result = adapter.complete("", [], [])

    assert result.input_tokens == 800
    assert result.cache_read_tokens == 600
    assert result.cache_creation_tokens == 100
    assert result.output_tokens == 20
    assert not adapter.should_compact([], usage.input_tokens)
    assert adapter.should_compact([], result.input_tokens)


def test_missing_or_null_cache_usage_defaults_to_zero():
    usage = SimpleNamespace(input_tokens=120, cache_read_input_tokens=None)
    message = SimpleNamespace(usage=usage)
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: message))
    adapter = AnthropicAdapter(client=client)

    result = adapter.complete("", [], [])

    assert result.input_tokens == 120
    assert result.cache_read_tokens == result.cache_creation_tokens == 0
