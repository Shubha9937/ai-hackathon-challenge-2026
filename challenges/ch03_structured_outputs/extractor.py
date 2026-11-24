"""Extractor module to prompt LLM and extract structured JSON from email text."""

import json
import re
from typing import Any, Dict, Optional, Tuple

from challenges.ch03_structured_outputs.schemas import OrderRequest
from models import BaseModelClient, ChatMessage, ModelResponse, get_client

EXTRACTION_SYSTEM_PROMPT = """You are Desk's Precision Extraction Engine for Meridian Supply Co.
Your job is to analyze incoming customer emails and extract structured order and inquiry information.

CRITICAL RULES:
1. Output MUST be strictly valid JSON conforming to the OrderRequest schema.
2. Allowed intents:
   - "order": Customer wants to purchase or place an order for materials.
   - "status": Customer is asking for an update or tracking on an existing order.
   - "complaint": Customer reports a problem, damaged goods, late delivery, or discrepancy.
   - "return": Customer is asking to return items or requesting an RMA.
   - "other": General inquiries, credit application, catalog requests, etc.
3. Multi-Intent Handling:
   - Identify the primary intent (hierarchy: order > complaint > return > status > other).
   - Place all additional concurrent intents into "secondary_intents".
4. SKU Discipline:
   - Do NOT invent or fabricate product SKUs.
   - If the customer does NOT explicitly supply an SKU matching the MS-XXX-YYYY format, set "sku" to null.
   - Capture the natural language item description in "product_description".
5. Confidence Score:
   - Assign a confidence float between 0.0 and 1.0 based on clarity and completeness of customer input.
6. Urgency:
   - "critical" for plant shutdowns, emergencies, safety hazards, severe delays.
   - "high" for damaged goods, rush jobs, urgent deadlines.
   - "medium" for standard orders and inquiries.
   - "low" for future questions, credit setup, policy inquiries.
"""


def clean_json_text(raw_text: str) -> str:
    """Strip markdown code fences and extraneous text surrounding JSON."""
    text = raw_text.strip()
    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()

    # Match outer braces { ... }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1].strip()

    return text


class EmailExtractor:
    """Extracts structured JSON data from email communications."""

    def __init__(self, client: Optional[BaseModelClient] = None, provider: Optional[str] = None):
        self.client = client or get_client(provider=provider)

    def extract(self, email_text: str) -> Tuple[Dict[str, Any], ModelResponse]:
        """Send email to LLM and parse candidate JSON dictionary.

        Args:
            email_text: Raw email content (headers and body).

        Returns:
            Tuple of (parsed dictionary, ModelResponse).
        """
        user_prompt = (
            f"Extract the customer operations data from the following email into JSON matching OrderRequest schema:\n\n"
            f"```\n{email_text}\n```\n\n"
            f"Return ONLY the valid JSON object."
        )

        try:
            # First try native structured generation if supported
            response = self.client.generate_structured(
                prompt=user_prompt,
                schema=OrderRequest,
                system=EXTRACTION_SYSTEM_PROMPT,
            )
        except Exception:
            # Fall back to standard prompt with schema instructions
            response = self.client.generate(
                prompt=user_prompt,
                system=EXTRACTION_SYSTEM_PROMPT,
            )

        cleaned = clean_json_text(response.content)
        parsed_dict = json.loads(cleaned)
        return parsed_dict, response

