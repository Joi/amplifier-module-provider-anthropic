"""Prompt-cache breakpoint placement + ephemeral tail handling.

Kata amplifier-bundle-joi#9v3w: per-request ephemeral hook injections were
serialized before/at the cache breakpoint, so the cached conversation prefix
never re-hit (cache_read frozen while cache_write grew every call).

Contract under test:
  - Ephemeral messages (metadata={"ephemeral": True}) are excluded from
    system hoisting and from conversation conversion, and are appended AFTER
    the cache breakpoints as plain text blocks.
  - _apply_message_cache_control marks the last TWO real messages (skipping
    thinking blocks), so a mutated final message still re-hits at the
    second-to-last breakpoint.
"""

import asyncio
from typing import cast
from unittest.mock import AsyncMock, MagicMock

from amplifier_core import ModuleCoordinator
from amplifier_core.message_models import ChatRequest
from amplifier_core.message_models import Message
from amplifier_module_provider_anthropic import AnthropicProvider

from tests._helpers import DummyResponse, FakeCoordinator

CACHE = {"type": "ephemeral"}


def _make_provider(**config) -> AnthropicProvider:
    return AnthropicProvider(
        api_key="test-key", config={"use_streaming": False, **config}
    )


def create_raw_response_mock(response: DummyResponse):
    raw = MagicMock()
    raw.parse.return_value = response
    raw.headers = {}
    return AsyncMock(return_value=raw)


# ---------------------------------------------------------------------------
# _apply_message_cache_control
# ---------------------------------------------------------------------------


class TestApplyMessageCacheControl:
    def test_marks_last_two_messages(self):
        provider = _make_provider()
        messages = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": [{"type": "text", "text": "two"}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "out"}
                ],
            },
        ]
        out = provider._apply_message_cache_control(messages)
        # last message: breakpoint on its last block
        assert out[-1]["content"][-1]["cache_control"] == CACHE
        # second-to-last message also marked
        assert out[-2]["content"][-1]["cache_control"] == CACHE
        # first message untouched
        assert "cache_control" not in str(out[0])

    def test_string_content_converted_to_block(self):
        provider = _make_provider()
        out = provider._apply_message_cache_control(
            [{"role": "user", "content": "hello"}]
        )
        assert out[0]["content"] == [
            {"type": "text", "text": "hello", "cache_control": CACHE}
        ]

    def test_single_message_gets_one_breakpoint(self):
        provider = _make_provider()
        out = provider._apply_message_cache_control(
            [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        )
        assert out[0]["content"][-1]["cache_control"] == CACHE

    def test_thinking_block_never_marked(self):
        provider = _make_provider()
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}]},
        ]
        out = provider._apply_message_cache_control(messages)
        assert "cache_control" not in out[1]["content"][-1]
        # falls back to marking the earlier message
        assert out[0]["content"][-1]["cache_control"] == CACHE

    def test_disabled_caching_is_noop(self):
        provider = _make_provider(enable_prompt_caching=False)
        messages = [{"role": "user", "content": "hello"}]
        out = provider._apply_message_cache_control(messages)
        assert out == [{"role": "user", "content": "hello"}]


# ---------------------------------------------------------------------------
# _is_ephemeral_message / _append_ephemeral_tail
# ---------------------------------------------------------------------------


class TestEphemeralTail:
    def test_is_ephemeral_message(self):
        provider = _make_provider()
        assert provider._is_ephemeral_message(
            Message(role="system", content="x", metadata={"ephemeral": True})
        )
        assert not provider._is_ephemeral_message(Message(role="system", content="x"))
        assert not provider._is_ephemeral_message(
            Message(role="user", content="x", metadata={"other": 1})
        )

    def test_tail_appended_after_breakpoint_on_last_user_message(self):
        provider = _make_provider()
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "real", "cache_control": CACHE}],
            }
        ]
        tail = [
            Message(role="system", content="reminder A", metadata={"ephemeral": True}),
            Message(role="user", content="reminder B", metadata={"ephemeral": True}),
        ]
        out = provider._append_ephemeral_tail(messages, tail)
        blocks = out[-1]["content"]
        assert blocks[0]["cache_control"] == CACHE
        assert [b["text"] for b in blocks[1:]] == ["reminder A", "reminder B"]
        assert all("cache_control" not in b for b in blocks[1:])

    def test_tail_after_string_content_user_message(self):
        provider = _make_provider()
        out = provider._append_ephemeral_tail(
            [{"role": "user", "content": "real"}],
            [Message(role="system", content="eph", metadata={"ephemeral": True})],
        )
        assert out[-1]["content"] == [
            {"type": "text", "text": "real"},
            {"type": "text", "text": "eph"},
        ]

    def test_tail_after_assistant_becomes_new_user_message(self):
        provider = _make_provider()
        out = provider._append_ephemeral_tail(
            [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}],
            [Message(role="system", content="eph", metadata={"ephemeral": True})],
        )
        assert out[-1] == {"role": "user", "content": [{"type": "text", "text": "eph"}]}

    def test_empty_tail_is_noop(self):
        provider = _make_provider()
        messages = [{"role": "user", "content": "x"}]
        assert provider._append_ephemeral_tail(messages, []) == messages


# ---------------------------------------------------------------------------
# Integration through complete(): partition + placement
# ---------------------------------------------------------------------------


class TestCompleteEphemeralPlacement:
    def _run(self, messages: list[Message]):
        provider = _make_provider()
        provider.client.messages.with_raw_response.create = create_raw_response_mock(
            DummyResponse()
        )
        provider.coordinator = cast(ModuleCoordinator, FakeCoordinator())
        asyncio.run(provider.complete(ChatRequest(messages=messages)))
        call = provider.client.messages.with_raw_response.create.await_args
        assert call is not None
        return call.kwargs if call.kwargs else call[1]

    def test_system_role_ephemeral_not_hoisted_and_rides_after_breakpoint(self):
        params = self._run(
            [
                Message(role="system", content="REAL SYSTEM PROMPT"),
                Message(role="user", content="user question"),
                Message(
                    role="system",
                    content="EPHEMERAL STATUS 14:32:05",
                    metadata={"ephemeral": True},
                ),
                Message(
                    role="user",
                    content="EPHEMERAL TODO REMINDER",
                    metadata={"ephemeral": True},
                ),
            ]
        )
        # System block contains ONLY the real system prompt
        assert len(params["system"]) == 1
        assert params["system"][0]["text"] == "REAL SYSTEM PROMPT"
        assert "EPHEMERAL" not in params["system"][0]["text"]

        # Last API message: real user content carries the breakpoint,
        # ephemeral blocks ride after it with no cache_control
        blocks = params["messages"][-1]["content"]
        assert blocks[0]["text"] == "user question"
        assert blocks[0]["cache_control"] == CACHE
        assert [b["text"] for b in blocks[1:]] == [
            "EPHEMERAL STATUS 14:32:05",
            "EPHEMERAL TODO REMINDER",
        ]
        assert all("cache_control" not in b for b in blocks[1:])

    def test_no_ephemeral_messages_unchanged_behavior(self):
        params = self._run(
            [
                Message(role="system", content="sys"),
                Message(role="user", content="hi"),
            ]
        )
        blocks = params["messages"][-1]["content"]
        assert blocks[-1]["cache_control"] == CACHE
        assert blocks[-1]["text"] == "hi"
