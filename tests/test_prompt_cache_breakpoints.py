"""Tests for the last-two-message prompt-cache breakpoint placement.

microsoft/amplifier#336:
  - _apply_message_cache_control marks the last TWO messages so a stable
    (stored) breakpoint survives when the final message is a volatile
    ephemeral injection (see the companion loop-streaming fix that
    consolidates ephemeral injections into exactly one trailing message).
  - _mark_message_cache_control never stamps cache_control on a
    thinking/redacted_thinking block (the API 400s on that), walking back
    to the last eligible block instead.
  - _count_cache_breakpoints / _enforce_cache_breakpoint_budget keep the
    total cache_control marker count within Anthropic's 4-breakpoint limit,
    dropping our own message markers (penultimate first) rather than risk
    a hard 400 when a caller-supplied breakpoint pushes the count to 5.
"""

from typing import cast

from amplifier_core import ModuleCoordinator
from amplifier_module_provider_anthropic import AnthropicProvider
from tests._helpers import FakeCoordinator


def _make_provider() -> AnthropicProvider:
    provider = AnthropicProvider(
        api_key="test-key",
        config={"use_streaming": False, "max_retries": 0},
    )
    provider.coordinator = cast(ModuleCoordinator, FakeCoordinator())
    return provider


# ---------------------------------------------------------------------------
# Last-two-message breakpoint placement
# ---------------------------------------------------------------------------
def _cc(msg: dict) -> dict | None:
    content = msg.get("content")
    if isinstance(content, list) and content:
        return content[-1].get("cache_control")
    return None


def test_breakpoints_on_last_two_messages():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {"role": "user", "content": [{"type": "text", "text": "u1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
            {"role": "tool", "content": [{"type": "text", "text": "stable"}]},
            {"role": "user", "content": [{"type": "text", "text": "EPHEMERAL"}]},
        ]
    )
    # Last two marked; earlier ones untouched.
    assert _cc(msgs[-1]) == {"type": "ephemeral"}
    assert _cc(msgs[-2]) == {"type": "ephemeral"}
    assert _cc(msgs[-3]) is None
    assert _cc(msgs[-4]) is None
    # A stable (non-final) message now carries a breakpoint -- the whole point.
    assert msgs[-2]["content"][-1]["text"] == "stable"


def test_penultimate_string_content_converted_and_marked():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {"role": "tool", "content": "stable-str"},
            {"role": "user", "content": "ephemeral-str"},
        ]
    )
    for i in (-1, -2):
        assert isinstance(msgs[i]["content"], list)
        assert msgs[i]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_single_message_only_marks_one():
    p = _make_provider()
    msgs = p._apply_message_cache_control([{"role": "user", "content": "solo"}])
    assert len(msgs) == 1
    assert msgs[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_total_breakpoints_within_limit():
    """system + tools + last-two messages == 4, the Anthropic maximum."""
    p = _make_provider()
    tools = p._apply_tool_cache_control([{"name": "t"}])
    msgs = p._apply_message_cache_control(
        [
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "b"}]},
            {"role": "user", "content": [{"type": "text", "text": "c"}]},
        ]
    )
    tool_bp = sum("cache_control" in t for t in tools)
    msg_bp = sum(1 for m in msgs if _cc(m) is not None)
    # 1 system (implicit) + tool_bp + msg_bp must not exceed 4
    assert tool_bp == 1
    assert msg_bp == 2
    assert 1 + tool_bp + msg_bp == 4


def test_caching_disabled_leaves_messages_untouched():
    p = _make_provider()
    p.enable_prompt_caching = False
    msgs = p._apply_message_cache_control([{"role": "user", "content": "hi"}])
    assert msgs[-1]["content"] == "hi"  # untouched


# ---------------------------------------------------------------------------
# Never stamp cache_control on a thinking block (API 400s it). The
# last-two-message breakpoint can land the penultimate marker on an
# assistant turn whose converted content ends in a thinking/redacted_thinking
# block; walk back to an eligible block, or skip the message.
# ---------------------------------------------------------------------------
def _all_blocks(msgs):
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            yield from (b for b in c if isinstance(b, dict))


def _no_cache_control_on_thinking(msgs):
    return all(
        "cache_control" not in b
        for b in _all_blocks(msgs)
        if b.get("type") in ("thinking", "redacted_thinking")
    )


def test_thinking_only_penultimate_not_marked_but_final_is():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {"role": "user", "content": [{"type": "text", "text": "u1"}]},
            # penultimate: thinking-only assistant turn (empty content branch)
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"}
                ],
            },
            # final: the message being answered
            {"role": "user", "content": [{"type": "text", "text": "EPHEMERAL"}]},
        ]
    )
    assert _no_cache_control_on_thinking(msgs)
    # penultimate has no eligible block -> skipped entirely
    assert "cache_control" not in msgs[-2]["content"][0]
    # final still marked -> valid, non-degenerate payload
    assert msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_thinking_then_text_marks_the_text_block():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "reason", "signature": "s"},
                    {"type": "text", "text": "answer"},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
    )
    assert _no_cache_control_on_thinking(msgs)
    pen = msgs[-2]["content"]
    assert "cache_control" not in pen[0]  # thinking untouched
    assert pen[1]["cache_control"] == {"type": "ephemeral"}  # text marked


def test_thinking_then_tool_use_marks_the_tool_use_block():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "reason", "signature": "s"},
                    {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
    )
    assert _no_cache_control_on_thinking(msgs)
    assert msgs[-2]["content"][1]["cache_control"] == {"type": "ephemeral"}


def test_redacted_thinking_only_penultimate_skipped():
    p = _make_provider()
    msgs = p._apply_message_cache_control(
        [
            {
                "role": "assistant",
                "content": [{"type": "redacted_thinking", "data": "opaque"}],
            },
            {"role": "user", "content": [{"type": "text", "text": "final"}]},
        ]
    )
    assert _no_cache_control_on_thinking(msgs)
    assert "cache_control" not in msgs[-2]["content"][0]
    assert msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_non_dict_last_block_does_not_crash():
    """A non-dict trailing block must not TypeError; walk back to a dict block."""
    p = _make_provider()
    msg = p._mark_message_cache_control(
        {"role": "user", "content": [{"type": "text", "text": "ok"}, "stray-non-dict"]}
    )
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msg["content"][1] == "stray-non-dict"  # untouched


def test_all_non_dict_blocks_leaves_message_unmarked():
    p = _make_provider()
    msg = p._mark_message_cache_control({"role": "user", "content": ["a", "b"]})
    assert msg["content"] == ["a", "b"]  # nothing marked, no crash


# ---------------------------------------------------------------------------
# Breakpoint-budget guard (never exceed 4 -- would hard 400)
# ---------------------------------------------------------------------------
def _b(text, marked=True):
    blk = {"type": "text", "text": text}
    if marked:
        blk["cache_control"] = {"type": "ephemeral"}
    return {"content": [blk]}


def test_count_cache_breakpoints():
    p = _make_provider()
    params = {
        "system": [
            {"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}],
        "messages": [_b("m1"), _b("m2")],
    }
    assert p._count_cache_breakpoints(params) == 4


def test_budget_exactly_four_untouched():
    p = _make_provider()
    params = {
        "system": [
            {"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}],
        "messages": [_b("m2"), _b("m3")],
    }
    p._enforce_cache_breakpoint_budget(params)
    assert p._count_cache_breakpoints(params) == 4
    assert "cache_control" in params["messages"][-1]["content"][0]
    assert "cache_control" in params["messages"][-2]["content"][0]


def test_budget_over_drops_penultimate_first():
    """5 breakpoints (a caller-marked leading message pushes us over) -> the
    provider drops the penultimate message marker first, landing back at 4."""
    p = _make_provider()
    params = {
        "system": [
            {"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}
        ],
        "tools": [{"name": "t", "cache_control": {"type": "ephemeral"}}],
        "messages": [_b("caller"), _b("penult"), _b("last")],
    }
    assert p._count_cache_breakpoints(params) == 5
    p._enforce_cache_breakpoint_budget(params)
    assert p._count_cache_breakpoints(params) == 4
    # penultimate (our marker) dropped; last + caller's kept
    assert "cache_control" not in params["messages"][-2]["content"][0]
    assert "cache_control" in params["messages"][-1]["content"][0]
    assert "cache_control" in params["messages"][0]["content"][0]
