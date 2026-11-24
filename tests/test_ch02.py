"""Acceptance tests for Challenge 2: Conversation and Session Management."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from challenges.ch02_conversation.chat import ConversationDesk
from challenges.ch02_conversation.session_manager import (
    SessionData,
    SessionManager,
    apply_sliding_window,
    estimate_tokens,
)
from models.base_client import ChatMessage


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello") > 0
    assert estimate_tokens("a" * 40) == 10


def test_session_save_and_load(tmp_path: Path):
    manager = SessionManager(sessions_dir=tmp_path)

    session = SessionData(
        session_id="test-id-123",
        session_name="test_order_chat",
        provider="gpt",
        model="gpt-6.2-sol",
        created_at="2026-11-24T12:00:00Z",
        updated_at="2026-11-24T12:05:00Z",
        messages=[
            ChatMessage(role="user", content="Hi Desk"),
            ChatMessage(role="assistant", content="Hello! How can I help with Meridian supplies?"),
        ],
        turn_count=1,
        running_input_tokens=150,
        running_output_tokens=30,
        running_total_tokens=180,
        running_cost_usd=0.000675,
    )

    saved_path = manager.save_session(session)
    assert saved_path.exists()
    assert saved_path.name == "test_order_chat.json"

    loaded = manager.load_session("test_order_chat")
    assert loaded.session_id == "test-id-123"
    assert loaded.session_name == "test_order_chat"
    assert len(loaded.messages) == 2
    assert loaded.messages[0].content == "Hi Desk"
    assert loaded.running_total_tokens == 180


def test_sliding_window_pin_system_prompt():
    system_prompt = "You are Desk, an operations assistant for Meridian Supply Co."
    sys_tokens = estimate_tokens(system_prompt)

    # Create several messages with known token sizes
    messages = [
        ChatMessage(role="user", content="Turn 1: " + "alpha " * 30),      # ~37 tokens
        ChatMessage(role="assistant", content="Reply 1: " + "beta " * 30),  # ~37 tokens
        ChatMessage(role="user", content="Turn 2: " + "gamma " * 30),      # ~37 tokens
        ChatMessage(role="assistant", content="Reply 2: " + "delta " * 30), # ~37 tokens
        ChatMessage(role="user", content="Turn 3: " + "omega " * 10),      # ~15 tokens
    ]

    # Provide a budget that accommodates Turn 2, Reply 2, and Turn 3, but requires dropping Turn 1 and Reply 1
    budget = sys_tokens + 125

    trimmed = apply_sliding_window(
        messages=messages,
        max_tokens=budget,
        pinned_system_prompt=system_prompt,
    )

    # Must preserve latest messages while trimming oldest turns from front
    assert len(trimmed) < len(messages)
    assert len(trimmed) >= 2
    assert trimmed[-1].content.startswith("Turn 3:")
    assert trimmed[-2].content.startswith("Reply 2:")
    # First message in trimmed history must be user role (not orphaned assistant)
    assert trimmed[0].role == "user"


def test_sliding_window_within_budget():
    system_prompt = "You are Desk."
    messages = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi!"),
    ]

    result = apply_sliding_window(messages=messages, max_tokens=1000, pinned_system_prompt=system_prompt)
    assert len(result) == 2


def test_conversation_desk_flow_with_mock():
    mock_client = MagicMock()
    mock_client.provider_name = "gpt"
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.calculate_cost.return_value = 0.0001
    mock_client.stream.return_value = iter(["We have ", "50 ball valves ", "in stock."])

    desk = ConversationDesk(client=mock_client)

    # Send first message
    continue_loop = desk.handle_user_input("Do you have 2-inch ball valves in stock?")
    assert continue_loop is True
    assert desk.session.turn_count == 1
    assert len(desk.session.messages) == 2
    assert desk.session.messages[0].content == "Do you have 2-inch ball valves in stock?"
    assert desk.session.messages[1].content == "We have 50 ball valves in stock."
    assert desk.session.running_total_tokens > 0

    # Test /reset
    desk.handle_user_input("/reset")
    assert desk.session.turn_count == 0
    assert len(desk.session.messages) == 0
    assert desk.session.running_total_tokens == 0

    # Test /exit
    should_continue = desk.handle_user_input("/exit")
    assert should_continue is False


def test_conversation_desk_turn_cap():
    mock_client = MagicMock()
    mock_client.provider_name = "gpt"
    mock_client.model_name = "gpt-6.2-sol"
    mock_client.stream.return_value = iter(["Response 1"])
    mock_client.calculate_cost.return_value = 0.0001

    # Initialize desk with turn cap = 1
    desk = ConversationDesk(client=mock_client, max_turns=1)

    # Turn 1 succeeds
    assert desk.handle_user_input("First query") is True
    assert desk.session.turn_count == 1
    assert mock_client.stream.call_count == 1

    # Turn 2 hits the turn cap and does NOT call model stream
    assert desk.handle_user_input("Second query") is True
    assert desk.session.turn_count == 1
    # stream call count remains 1 because turn cap prevented call
    assert mock_client.stream.call_count == 1

