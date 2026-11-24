"""Challenge 2 – Conversation: Interactive streaming chat loop with session management and sliding window."""

import argparse
import sys
import uuid
from datetime import datetime, timezone
from typing import Optional

from challenges.ch01_one_call.desk import DESK_SYSTEM_PROMPT
from challenges.ch02_conversation.session_manager import (
    SessionData,
    SessionManager,
    apply_sliding_window,
    estimate_tokens,
)
from config.settings import ConfigurationError, get_settings
from models import BaseModelClient, ChatMessage, ModelClientError, get_client


class ConversationDesk:
    """Interactive conversation controller for Desk."""

    def __init__(
        self,
        provider: Optional[str] = None,
        session_name: Optional[str] = None,
        client: Optional[BaseModelClient] = None,
        max_turns: Optional[int] = None,
    ):
        self.settings = get_settings()
        self.provider = (provider or self.settings.default_provider).lower()
        self.client = client or get_client(provider=self.provider)
        self.session_manager = SessionManager()
        self.max_turns = max_turns or self.settings.max_session_turns

        self.system_prompt = DESK_SYSTEM_PROMPT
        self.session_name = session_name or f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        self.session = SessionData(
            session_id=str(uuid.uuid4()),
            session_name=self.session_name,
            provider=self.client.provider_name,
            model=self.client.model_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            updated_at=datetime.now(timezone.utc).isoformat(),
            messages=[],
            turn_count=0,
            running_input_tokens=0,
            running_output_tokens=0,
            running_total_tokens=0,
            running_cost_usd=0.0,
        )

    def reset_conversation(self) -> None:
        """Reset conversation message history and token statistics while keeping pinned system prompt."""
        self.session.messages.clear()
        self.session.turn_count = 0
        self.session.running_input_tokens = 0
        self.session.running_output_tokens = 0
        self.session.running_total_tokens = 0
        self.session.running_cost_usd = 0.0
        self.session.updated_at = datetime.now(timezone.utc).isoformat()
        print("\n[Conversation reset. Pinned system prompt retained.]\n")

    def save_session(self, name: str) -> None:
        """Save current conversation state to JSON."""
        try:
            path = self.session_manager.save_session(self.session, name=name)
            print(f"\n[Session successfully saved to: {path}]\n")
        except Exception as e:
            print(f"\n[Error saving session: {e}]\n")

    def load_session(self, name: str) -> None:
        """Load conversation state from JSON."""
        try:
            loaded = self.session_manager.load_session(name)
            self.session = loaded
            print(f"\n[Session '{name}' loaded: {len(self.session.messages)} messages, {self.session.turn_count} turns]\n")
        except FileNotFoundError:
            available = self.session_manager.list_sessions()
            print(f"\n[Session '{name}' not found. Available sessions: {', '.join(available) or 'none'}]\n")
        except Exception as e:
            print(f"\n[Error loading session: {e}]\n")

    def print_stats(self) -> None:
        """Display running token and cost statistics."""
        print("\n" + "=" * 50)
        print(f"Session:          {self.session.session_name}")
        print(f"Provider:         {self.client.provider_name} ({self.client.model_name})")
        print(f"Turns:            {self.session.turn_count} / {self.max_turns} max")
        print(f"Stored Messages:  {len(self.session.messages)}")
        print(f"Running In Tok:   {self.session.running_input_tokens}")
        print(f"Running Out Tok:  {self.session.running_output_tokens}")
        print(f"Running Total:    {self.session.running_total_tokens} tokens")
        print(f"Total Est. Cost:  ${self.session.running_cost_usd:.6f}")
        print("=" * 50 + "\n")

    def handle_user_input(self, user_text: str) -> bool:
        """Handle user input turn. Returns False if user wants to exit, True otherwise."""
        cmd = user_text.strip()
        if not cmd:
            return True

        # Slash commands
        if cmd in ("/exit", "/quit"):
            print("Exiting Desk conversation. Goodbye!")
            return False

        if cmd == "/reset":
            self.reset_conversation()
            return True

        if cmd.startswith("/save"):
            parts = cmd.split(maxsplit=1)
            name = parts[1].strip() if len(parts) > 1 else self.session.session_name
            self.save_session(name)
            return True

        if cmd.startswith("/load"):
            parts = cmd.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print("\n[Usage: /load <session_name>]\n")
                return True
            self.load_session(parts[1].strip())
            return True

        if cmd == "/stats":
            self.print_stats()
            return True

        if cmd.startswith("/"):
            print(f"\n[Unknown command '{cmd}'. Available: /reset, /save <name>, /load <name>, /stats, /exit]\n")
            return True

        # Check turn cap to prevent runaway token usage or infinite loops
        if self.session.turn_count >= self.max_turns:
            print(
                f"\n[Session turn cap reached ({self.session.turn_count}/{self.max_turns}). "
                f"To protect your token budget, use /reset to start a fresh session or /save <name> to preserve this conversation.]\n"
            )
            return True

        # Standard conversation turn
        user_msg = ChatMessage(role="user", content=user_text)
        self.session.messages.append(user_msg)

        # Apply sliding window (pinning the system prompt)
        windowed_messages = apply_sliding_window(
            messages=self.session.messages,
            max_tokens=self.settings.max_context_tokens,
            pinned_system_prompt=self.system_prompt,
        )

        print("\nDesk: ", end="", flush=True)

        full_response_text = ""
        try:
            # Stream response tokens
            for chunk in self.client.stream(messages=windowed_messages, system=self.system_prompt):
                print(chunk, end="", flush=True)
                full_response_text += chunk
            print()  # Newline after stream finishes
        except ModelClientError as e:
            print(f"\n[Model Error: {e}]\n")
            return True
        except Exception as e:
            print(f"\n[Error: {e}]\n")
            return True

        # Append assistant response to message history
        assistant_msg = ChatMessage(role="assistant", content=full_response_text)
        self.session.messages.append(assistant_msg)

        # Calculate turn token counts
        turn_input_tokens = sum(estimate_tokens(m.content) for m in windowed_messages) + estimate_tokens(self.system_prompt)
        turn_output_tokens = estimate_tokens(full_response_text)
        turn_total_tokens = turn_input_tokens + turn_output_tokens
        turn_cost = self.client.calculate_cost(turn_input_tokens, turn_output_tokens)

        # Update running session totals
        self.session.turn_count += 1
        self.session.running_input_tokens += turn_input_tokens
        self.session.running_output_tokens += turn_output_tokens
        self.session.running_total_tokens += turn_total_tokens
        self.session.running_cost_usd += turn_cost
        self.session.updated_at = datetime.now(timezone.utc).isoformat()

        # Telemetry per turn
        print(
            f"\n[Turn: {self.session.turn_count} | In: {turn_input_tokens} | Out: {turn_output_tokens} | "
            f"Turn Total: {turn_total_tokens} | Running: {self.session.running_total_tokens} (${self.session.running_cost_usd:.5f})]\n"
        )
        return True

    def start_loop(self) -> None:
        """Start interactive conversation REPL."""
        print("=" * 65)
        print("  AI Hackathon 2026 - Desk Assistant (Challenge 2)")
        print(f"  Provider: {self.client.provider_name.upper()} | Model: {self.client.model_name}")
        print("  Commands: /reset, /save <name>, /load <name>, /stats, /exit")
        print("=" * 65 + "\n")

        while True:
            try:
                user_input = input("You: ")
                should_continue = self.handle_user_input(user_input)
                if not should_continue:
                    break
            except (KeyboardInterrupt, EOFError):
                print("\n\nSession terminated. Goodbye!")
                break


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 2 interactive chat."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch02_conversation.chat",
        description="Desk Assistant - Challenge 2: Interactive Conversation",
    )
    parser.add_argument(
        "--provider",
        "-p",
        type=str,
        choices=["gpt", "claude"],
        default=None,
        help="Model provider to use (default: from DEFAULT_PROVIDER in .env)",
    )
    parser.add_argument(
        "--session",
        "-s",
        type=str,
        default=None,
        help="Optional initial session name to load or resume",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum turns for this conversation session (default: from MAX_SESSION_TURNS in .env or 25)",
    )

    parsed = parser.parse_args(args)

    try:
        desk = ConversationDesk(
            provider=parsed.provider,
            session_name=parsed.session,
            max_turns=parsed.max_turns,
        )
        if parsed.session:
            # Attempt to resume existing session if it exists
            try:
                desk.load_session(parsed.session)
            except Exception:
                pass
        desk.start_loop()
        return 0
    except ConfigurationError as e:
        print(f"\nConfiguration Error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"\nError initializing chat: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

