"""Pydantic schemas and models for structured order extraction.

Business Rules & Intent Definition:
- Allowed intents: 'order', 'status', 'complaint', 'return', 'other'.
- Multi-Intent Handling:
    When an email contains multiple customer requests (e.g., ordering new parts while
    inquiring about the status of a past order, or filing a complaint and asking for an RMA return),
    the primary 'intent' captures the dominant operational action required.
    Priority hierarchy for primary intent: 'order' > 'complaint' > 'return' > 'status' > 'other'.
    All additional concurrent customer intents are captured in 'secondary_intents'.
- SKU Discipline:
    Do NOT invent product SKUs. If the customer does not provide an explicit SKU
    (e.g., MS-VLV-0200), 'sku' MUST be set to None (null). The requested item is
    documented strictly in 'product_description'.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

AllowedIntent = Literal["order", "status", "complaint", "return", "other"]
UrgencyLevel = Literal["low", "medium", "high", "critical"]


class LineItem(BaseModel):
    """Line item requested or referenced in customer communication."""
    sku: Optional[str] = Field(
        default=None,
        description="Exact product SKU if explicitly stated by customer (e.g. MS-VLV-0200). Never fabricate an SKU; use None if only a description is provided.",
    )
    product_description: str = Field(
        description="Product description as provided by the customer or catalog title",
    )
    quantity: float = Field(
        gt=0,
        description="Quantity requested or referenced, must be greater than zero",
    )
    unit: Optional[str] = Field(
        default="each",
        description="Unit of measure (e.g. each, units, boxes, lengths, rolls, pairs)",
    )


class OrderRequest(BaseModel):
    """Structured extraction schema for customer operations emails."""
    customer: str = Field(
        description="Customer company name or contact person extracted from email",
    )
    intent: AllowedIntent = Field(
        description="Primary customer intent: order, status, complaint, return, or other",
    )
    secondary_intents: List[AllowedIntent] = Field(
        default_factory=list,
        description="Additional secondary intents present in multi-intent communications",
    )
    line_items: List[LineItem] = Field(
        default_factory=list,
        description="Extracted line items. Empty for non-order inquiries unless items are specified for return/status.",
    )
    requested_date: Optional[str] = Field(
        default=None,
        description="Customer's requested delivery date or deadline (YYYY-MM-DD format if date is mentioned), else None",
    )
    urgency: UrgencyLevel = Field(
        default="medium",
        description="Operational urgency level: low, medium, high, or critical",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score for this extraction between 0.0 and 1.0",
    )
    raw_summary: Optional[str] = Field(
        default=None,
        description="Concise one-sentence summary of customer communication",
    )

    @field_validator("customer")
    @classmethod
    def validate_customer_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Customer field cannot be empty.")
        return v.strip()

    @field_validator("secondary_intents")
    @classmethod
    def validate_secondary_intents(cls, v: List[AllowedIntent], info) -> List[AllowedIntent]:
        primary = info.data.get("intent")
        # Filter duplicates and ensure secondary doesn't duplicate primary
        return [intent for intent in set(v) if intent != primary]

