"""Tests for the prompt-cache TTL knob.

microsoft/amplifier#337:
  - cache_ttl config ("5m" default, "1h" opt-in) applied at every breakpoint
    site (system / tools), default byte-identical to prior output.
  - _cost.py prices the 1-hour cache-creation tier at 2x base input.

This branch is deliberately independent of the last-two-message breakpoint
placement fix (microsoft/amplifier#336, see fix/prompt-cache-message-breakpoints):
_cache_control() is used by _format_system_with_cache and
_apply_tool_cache_control here, but _apply_message_cache_control itself is
untouched on this branch (still marks only the last message).
"""

from decimal import Decimal
from typing import cast
from unittest.mock import MagicMock

import pytest

from amplifier_core import ModuleCoordinator

from amplifier_module_provider_anthropic import AnthropicProvider
from amplifier_module_provider_anthropic._cost import compute_cost

from tests._helpers import FakeCoordinator


def _make_provider(cache_ttl: str | None = None) -> AnthropicProvider:
    config: dict = {"use_streaming": False, "max_retries": 0}
    if cache_ttl is not None:
        config["cache_ttl"] = cache_ttl
    provider = AnthropicProvider(api_key="test-key", config=config)
    provider.coordinator = cast(ModuleCoordinator, FakeCoordinator())
    return provider


# ---------------------------------------------------------------------------
# cache_ttl knob
# ---------------------------------------------------------------------------
def test_cache_ttl_defaults_to_5m():
    assert _make_provider().cache_ttl == "5m"


def test_cache_control_5m_is_bare_ephemeral():
    """Default 5m must stay byte-identical to prior behaviour (no ttl key)."""
    assert _make_provider("5m")._cache_control() == {"type": "ephemeral"}


def test_cache_control_1h_adds_ttl():
    assert _make_provider("1h")._cache_control() == {
        "type": "ephemeral",
        "ttl": "1h",
    }


def test_ttl_applied_at_tool_breakpoint():
    for ttl, want in (("5m", {"type": "ephemeral"}),
                      ("1h", {"type": "ephemeral", "ttl": "1h"})):
        tools = _make_provider(ttl)._apply_tool_cache_control([{"name": "a"}, {"name": "b"}])
        assert tools[-1]["cache_control"] == want
        assert "cache_control" not in tools[0]


def test_ttl_applied_at_system_breakpoint():
    from amplifier_core.message_models import Message

    blocks = _make_provider("1h")._format_system_with_cache(
        [Message(role="system", content="frozen system prompt")]
    )
    assert blocks is not None
    assert blocks[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_caching_disabled_adds_no_markers():
    p = _make_provider("1h")
    p.enable_prompt_caching = False
    tools = p._apply_tool_cache_control([{"name": "a"}])
    assert "cache_control" not in tools[-1]
    msgs = p._apply_message_cache_control([{"role": "user", "content": "hi"}])
    assert msgs[-1]["content"] == "hi"  # untouched


# ---------------------------------------------------------------------------
# _cost.py 1-hour tier pricing
# ---------------------------------------------------------------------------
def test_cost_1h_tier_bills_2x_base_input():
    # fable-5 base input $10/MTok -> 1h write $20/MTok
    assert compute_cost(
        "claude-fable-5",
        cache_creation_input_tokens=1_000_000,
        cache_creation_1h_input_tokens=1_000_000,
    ) == Decimal("20.00")


def test_cost_5m_default_unchanged():
    # No 1h split -> prior 5m rate ($12.50 for fable).
    assert compute_cost(
        "claude-fable-5", cache_creation_input_tokens=1_000_000
    ) == Decimal("12.50")


def test_cost_mixed_5m_and_1h():
    # 500k @5m ($6.25) + 500k @1h ($10.00) = $16.25
    assert compute_cost(
        "claude-fable-5",
        cache_creation_input_tokens=1_000_000,
        cache_creation_1h_input_tokens=500_000,
    ) == Decimal("16.25")


def test_cost_1h_count_clamped_to_total():
    assert compute_cost(
        "claude-fable-5",
        cache_creation_input_tokens=1_000_000,
        cache_creation_1h_input_tokens=5_000_000,
    ) == Decimal("20.00")


def test_convert_extracts_1h_breakdown_from_usage():
    """_convert_to_chat_response reads usage.cache_creation.ephemeral_1h and
    prices it at the 1h tier."""
    p = _make_provider("1h")
    resp = MagicMock()
    resp.content = []
    resp.model = "claude-fable-5"
    resp.stop_reason = "end_turn"
    resp.usage.input_tokens = 0
    resp.usage.output_tokens = 0
    resp.usage.cache_read_input_tokens = 0
    resp.usage.cache_creation_input_tokens = 1_000_000
    resp.usage.cache_creation.ephemeral_1h_input_tokens = 1_000_000
    resp.usage.speed = None
    result = p._convert_to_chat_response(resp)
    assert result.usage.cost_usd == Decimal("20.00")


# ---------------------------------------------------------------------------
# cache_ttl validated at config load (fail-safe, not fail-late)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["2h", "1hr", "5m ", "1H", "", 3600])
def test_invalid_cache_ttl_falls_back_to_5m(bad):
    assert _make_provider(bad).cache_ttl == "5m"


def test_valid_cache_ttl_preserved():
    assert _make_provider("5m").cache_ttl == "5m"
    assert _make_provider("1h").cache_ttl == "1h"
