"""Validator and repair loop with needs_review routing for structured outputs."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import ValidationError

from challenges.ch03_structured_outputs.extractor import clean_json_text
from challenges.ch03_structured_outputs.schemas import OrderRequest
from models import BaseModelClient, ModelResponse

logger = logging.getLogger(__name__)
NEEDS_REVIEW_DIR = Path(__file__).resolve().parent.parent.parent / "outputs" / "needs_review"


class ValidationResult:
    """Represents the outcome of extraction validation and repair."""

    def __init__(
        self,
        is_valid: bool,
        order_request: Optional[OrderRequest] = None,
        raw_dict: Optional[Dict[str, Any]] = None,
        errors: Optional[List[str]] = None,
        repair_attempts_made: int = 0,
        needs_review: bool = False,
        review_path: Optional[Path] = None,
    ):
        self.is_valid = is_valid
        self.order_request = order_request
        self.raw_dict = raw_dict
        self.errors = errors or []
        self.repair_attempts_made = repair_attempts_made
        self.needs_review = needs_review
        self.review_path = review_path


class ExtractionValidator:
    """Validates candidate extraction and executes repair attempts with model feedback."""

    def __init__(
        self,
        client: Optional[BaseModelClient] = None,
        max_repairs: int = 2,
        needs_review_dir: Optional[Path] = None,
    ):
        self.client = client
        self.max_repairs = max_repairs
        self.needs_review_dir = needs_review_dir or NEEDS_REVIEW_DIR
        self.needs_review_dir.mkdir(parents=True, exist_ok=True)

    def validate_dict(self, candidate_data: Any) -> Tuple[bool, Optional[OrderRequest], List[str]]:
        """Validate candidate dictionary against OrderRequest schema."""
        if not isinstance(candidate_data, dict):
            return False, None, [f"Extraction must be a JSON dictionary, got {type(candidate_data).__name__}"]

        try:
            order = OrderRequest.model_validate(candidate_data)
            return True, order, []
        except ValidationError as e:
            error_messages = [f"{err['loc']}: {err['msg']} (type={err['type']})" for err in e.errors()]
            return False, None, error_messages
        except Exception as e:
            return False, None, [str(e)]

    def escalate_to_needs_review(
        self,
        email_id: str,
        email_text: str,
        candidate_data: Any,
        errors: List[str],
        repair_history: List[Dict[str, Any]],
    ) -> Path:
        """Route failed extraction to outputs/needs_review/ directory."""
        review_file = self.needs_review_dir / f"{email_id}_failed.json"
        payload = {
            "email_id": email_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "needs_review",
            "email_text": email_text,
            "validation_errors": errors,
            "last_candidate_extraction": candidate_data,
            "repair_attempts_made": len(repair_history),
            "repair_history": repair_history,
        }

        with open(review_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return review_file

    def validate_and_repair(
        self,
        email_id: str,
        email_text: str,
        initial_candidate: Any,
        client: Optional[BaseModelClient] = None,
    ) -> ValidationResult:
        """Validate candidate data, and if invalid, perform up to max_repairs attempts.

        If still invalid after max_repairs attempts, routes to outputs/needs_review/.

        Args:
            email_id: Unique identifier for the email (e.g. 'email_01').
            email_text: Original raw email text.
            initial_candidate: Candidate parsed dictionary from first extraction attempt.
            client: Model client for sending repair prompts.

        Returns:
            ValidationResult with status, parsed OrderRequest, or needs_review metadata.
        """
        active_client = client or self.client
        is_valid, order, errors = self.validate_dict(initial_candidate)

        if is_valid and order:
            return ValidationResult(
                is_valid=True,
                order_request=order,
                raw_dict=initial_candidate,
                errors=[],
                repair_attempts_made=0,
                needs_review=False,
            )

        repair_history: List[Dict[str, Any]] = []
        current_candidate = initial_candidate
        current_errors = errors

        # Attempt up to max_repairs (e.g., 2 attempts)
        for repair_num in range(1, self.max_repairs + 1):
            if not active_client:
                break

            logger.info(f"Repair attempt {repair_num}/{self.max_repairs} for {email_id}...")

            repair_prompt = (
                f"Your previous JSON extraction for the customer email failed schema validation.\n\n"
                f"VALIDATION ERRORS:\n" + "\n".join(f"- {e}" for e in current_errors) + "\n\n"
                f"PREVIOUS INVALID OUTPUT:\n{json.dumps(current_candidate, indent=2)}\n\n"
                f"ORIGINAL EMAIL:\n```\n{email_text}\n```\n\n"
                f"CRITICAL: Fix all errors and return ONLY the corrected, valid JSON conforming to OrderRequest schema."
            )

            try:
                repair_response = active_client.generate(
                    prompt=repair_prompt,
                    system="You are an expert JSON repair assistant. Output ONLY valid JSON adhering strictly to OrderRequest schema.",
                )
                cleaned = clean_json_text(repair_response.content)
                new_candidate = json.loads(cleaned)

                repair_history.append({
                    "repair_attempt": repair_num,
                    "model_output": repair_response.content,
                    "errors_before": current_errors,
                })

                is_valid, order, new_errors = self.validate_dict(new_candidate)
                if is_valid and order:
                    return ValidationResult(
                        is_valid=True,
                        order_request=order,
                        raw_dict=new_candidate,
                        errors=[],
                        repair_attempts_made=repair_num,
                        needs_review=False,
                    )

                current_candidate = new_candidate
                current_errors = new_errors

            except Exception as e:
                current_errors.append(f"Repair attempt {repair_num} parsing failed: {e}")
                repair_history.append({
                    "repair_attempt": repair_num,
                    "exception": str(e),
                    "errors_before": current_errors,
                })

        # All repair attempts exhausted -> escalate to needs_review
        review_path = self.escalate_to_needs_review(
            email_id=email_id,
            email_text=email_text,
            candidate_data=current_candidate,
            errors=current_errors,
            repair_history=repair_history,
        )

        return ValidationResult(
            is_valid=False,
            order_request=None,
            raw_dict=current_candidate,
            errors=current_errors,
            repair_attempts_made=len(repair_history),
            needs_review=True,
            review_path=review_path,
        )

