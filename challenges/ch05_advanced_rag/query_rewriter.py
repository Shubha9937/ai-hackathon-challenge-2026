"""Query Rewriter for Challenge 5 Advanced RAG.

Transforms conversational follow-up questions and ambiguous pronouns into
standalone search queries using conversation history.
"""

from typing import List, Optional
from models.base_client import BaseModelClient, ChatMessage

REWRITE_SYSTEM_PROMPT = """You are a search query reformulation assistant.
Given a conversation history and a customer's follow-up question, your job is to rewrite
the follow-up into a complete, self-contained search query.

RULES:
1. Resolve all pronouns (it, they, those, that) to the specific entities mentioned previously.
2. If the user asks a brief follow-up like 'what about for pumps?' or 'what about bulk?', include the main topic (e.g. return window, warranty, restocking fee).
3. Do NOT answer the question. Output ONLY the reformulated search query as a single line of text.
"""


class QueryRewriter:
    """Reformulates ambiguous conversational queries into standalone search queries."""

    def __init__(self, client: Optional[BaseModelClient] = None):
        self.client = client

    def rewrite(self, question: str, history: Optional[List[ChatMessage]] = None) -> str:
        """Rewrite follow-up into standalone search query.

        If history is empty or question is already self-contained, returns question as-is.
        """
        if not history or len(history) == 0:
            return question.strip()

        # Check if question is likely a follow-up
        q_lower = question.lower().strip()
        is_followup = (
            q_lower.startswith(("what about", "how about", "and for", "and what", "what if", "can i also"))
            or len(q_lower.split()) <= 4
            or any(p in q_lower.split() for p in ["it", "them", "those", "that", "these", "they"])
        )

        if not is_followup:
            return question.strip()

        # If LLM client is provided, query it for precision
        if self.client:
            history_text = "\n".join([f"{m.role.upper()}: {m.content}" for m in history[-4:]])
            prompt = (
                f"CONVERSATION HISTORY:\n{history_text}\n\n"
                f"CUSTOMER FOLLOW-UP:\n{question}\n\n"
                f"STANDALONE SEARCH QUERY:"
            )
            try:
                resp = self.client.generate(prompt=prompt, system=REWRITE_SYSTEM_PROMPT, max_tokens=60)
                rewritten = resp.content.strip().replace('"', "")
                if rewritten:
                    return rewritten
            except Exception:
                pass

        # Heuristic rule-based fallback if offline / no LLM
        last_user_msg = next((m.content for m in reversed(history) if m.role == "user"), "")
        if last_user_msg and ("return" in last_user_msg.lower() or "policy" in last_user_msg.lower()):
            return f"{question} {last_user_msg}".strip()

        return question.strip()
