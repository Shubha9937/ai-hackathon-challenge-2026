"""Acceptance tests for Challenge 3: Structured Outputs and Batch Processing."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from pydantic import ValidationError

from challenges.ch03_structured_outputs.batch_processor import AccuracyEvaluator, BatchProcessor
from challenges.ch03_structured_outputs.extractor import clean_json_text
from challenges.ch03_structured_outputs.schemas import LineItem, OrderRequest
from challenges.ch03_structured_outputs.validator import ExtractionValidator, ValidationResult
from models.base_client import ModelResponse, TokenUsage


def test_order_request_schema_valid():
    data = {
        "customer": "Apex Industrial Corp",
        "intent": "order",
        "secondary_intents": ["status"],
        "line_items": [
            {
                "sku": "MS-VLV-0200",
                "product_description": "High-Pressure Ball Valve 2-inch",
                "quantity": 10,
                "unit": "units",
            }
        ],
        "requested_date": "2026-10-15",
        "urgency": "medium",
        "confidence": 0.95,
        "raw_summary": "Order 10 ball valves with delivery by Oct 15.",
    }
    order = OrderRequest.model_validate(data)
    assert order.customer == "Apex Industrial Corp"
    assert order.intent == "order"
    assert order.secondary_intents == ["status"]
    assert len(order.line_items) == 1
    assert order.line_items[0].sku == "MS-VLV-0200"
    assert order.confidence == 0.95


def test_order_request_sku_discipline():
    # Customer provides only a description without SKU
    data = {
        "customer": "Vortex Energy Systems",
        "intent": "order",
        "secondary_intents": [],
        "line_items": [
            {
                "sku": None,  # Must be allowed to be None
                "product_description": "2-inch submersible sump pump with stainless casing",
                "quantity": 2,
                "unit": "units",
            }
        ],
        "requested_date": None,
        "urgency": "critical",
        "confidence": 0.90,
    }
    order = OrderRequest.model_validate(data)
    assert order.line_items[0].sku is None
    assert "submersible sump pump" in order.line_items[0].product_description


def test_order_request_schema_invalid():
    # Invalid intent
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({
            "customer": "Titan Pipeline",
            "intent": "unsupported_intent",
            "confidence": 0.9,
        })

    # Empty customer name
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({
            "customer": "",
            "intent": "status",
            "confidence": 0.9,
        })

    # Confidence out of [0.0, 1.0] range
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({
            "customer": "Blue Ridge",
            "intent": "complaint",
            "confidence": 1.5,
        })

    # Quantity <= 0
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({
            "customer": "Blue Ridge",
            "intent": "order",
            "confidence": 0.9,
            "line_items": [{"product_description": "Gasket", "quantity": 0}],
        })


def test_clean_json_text_helper():
    fenced = "```json\n{\"customer\": \"Apex\", \"intent\": \"order\"}\n```"
    assert clean_json_text(fenced) == '{"customer": "Apex", "intent": "order"}'

    surrounded = "Here is the result:\n{\"customer\": \"Apex\", \"intent\": \"status\"}\nHope this helps."
    assert clean_json_text(surrounded) == '{"customer": "Apex", "intent": "status"}'


def test_validator_repair_loop_success_on_attempt_1():
    # Initial candidate has invalid intent ("inquiry" instead of "other")
    initial_candidate = {
        "customer": "Great Lakes Fabrication",
        "intent": "inquiry",  # invalid
        "confidence": 0.95,
        "urgency": "low",
    }

    mock_client = MagicMock()
    # On repair attempt 1, LLM fixes intent to "other"
    fixed_json = json.dumps({
        "customer": "Great Lakes Fabrication",
        "intent": "other",
        "confidence": 0.95,
        "urgency": "low",
    })
    mock_client.generate.return_value = ModelResponse(
        content=fixed_json,
        usage=TokenUsage(input_tokens=100, output_tokens=30, total_tokens=130),
        latency_seconds=0.4,
        model="gpt-6.2-sol",
        provider="gpt",
    )

    validator = ExtractionValidator(client=mock_client, max_repairs=2)
    result = validator.validate_and_repair(
        email_id="email_09",
        email_text="Need credit application form.",
        initial_candidate=initial_candidate,
    )

    assert result.is_valid is True
    assert result.order_request is not None
    assert result.order_request.intent == "other"
    assert result.repair_attempts_made == 1
    assert result.needs_review is False


def test_validator_repair_loop_exhausted_to_needs_review(tmp_path: Path):
    # Candidate remains invalid even across repair attempts
    invalid_candidate = {
        "customer": "",  # invalid empty customer
        "intent": "order",
        "confidence": -0.5,  # invalid confidence
    }

    mock_client = MagicMock()
    # Mock continues to return invalid JSON
    mock_client.generate.return_value = ModelResponse(
        content=json.dumps(invalid_candidate),
        usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
        latency_seconds=0.2,
        model="gpt-6.2-sol",
        provider="gpt",
    )

    validator = ExtractionValidator(client=mock_client, max_repairs=2, needs_review_dir=tmp_path)
    result = validator.validate_and_repair(
        email_id="email_failed_test",
        email_text="Broken email content.",
        initial_candidate=invalid_candidate,
    )

    assert result.is_valid is False
    assert result.needs_review is True
    assert result.repair_attempts_made == 2
    assert result.review_path is not None
    assert result.review_path.exists()
    assert result.review_path.name == "email_failed_test_failed.json"

    with open(result.review_path, "r", encoding="utf-8") as f:
        review_data = json.load(f)
    assert review_data["status"] == "needs_review"
    assert review_data["repair_attempts_made"] == 2
    assert len(review_data["validation_errors"]) > 0


def test_accuracy_evaluator():
    ground_truth = [
        {
            "id": "email_01",
            "customer": "Apex Industrial Corp",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "line_items": [{"sku": "MS-VLV-0200", "product_description": "Ball Valve", "quantity": 10, "unit": "units"}],
        },
        {
            "id": "email_02",
            "customer": "Vortex Energy Systems",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "critical",
            "line_items": [{"sku": None, "product_description": "Sump Pump", "quantity": 2, "unit": "units"}],
        },
    ]

    order_1 = OrderRequest(
        customer="Apex Industrial Corp",
        intent="order",
        secondary_intents=[],
        urgency="medium",
        confidence=0.95,
        line_items=[LineItem(sku="MS-VLV-0200", product_description="Ball Valve", quantity=10, unit="units")],
    )

    order_2 = OrderRequest(
        customer="Vortex Energy Systems",
        intent="order",
        secondary_intents=[],
        urgency="critical",
        confidence=0.90,
        line_items=[LineItem(sku=None, product_description="Sump Pump", quantity=2, unit="units")],
    )

    results = {
        "email_01": ValidationResult(is_valid=True, order_request=order_1),
        "email_02": ValidationResult(is_valid=True, order_request=order_2),
    }

    evaluator = AccuracyEvaluator(ground_truth)
    metrics = evaluator.evaluate(results)

    assert metrics["total_emails"] == 2
    assert metrics["valid_extractions"] == 2
    assert metrics["field_accuracy"]["customer_accuracy"] == 100.0
    assert metrics["field_accuracy"]["primary_intent_accuracy"] == 100.0
    assert metrics["field_accuracy"]["sku_discipline_accuracy"] == 100.0


def test_batch_processor_workflow(tmp_path: Path):
    # Setup temporary email directory
    emails_dir = tmp_path / "emails"
    emails_dir.mkdir()
    email_file = emails_dir / "email_01.txt"
    email_file.write_text("From: John Miller <purchasing@apexind.com>\nSubject: Order\n\nOrder 5 valves.", encoding="utf-8")

    out_jsonl = tmp_path / "output.jsonl"

    # Mock client and responses
    mock_client = MagicMock()
    mock_client.provider_name = "gpt"
    mock_client.model_name = "gpt-6.2-sol"

    valid_dict = {
        "customer": "Apex Industrial Corp",
        "intent": "order",
        "secondary_intents": [],
        "line_items": [{"product_description": "valves", "quantity": 5}],
        "urgency": "medium",
        "confidence": 0.95,
    }
    mock_client.generate.return_value = ModelResponse(
        content=json.dumps(valid_dict),
        usage=TokenUsage(input_tokens=100, output_tokens=30, total_tokens=130),
        latency_seconds=0.2,
        model="gpt-6.2-sol",
        provider="gpt",
    )
    mock_client.generate_structured.return_value = mock_client.generate.return_value

    processor = BatchProcessor(client=mock_client, delay_seconds=0)
    assert processor.delay_seconds == 0
    results = processor.process_all(emails_dir=emails_dir, output_file=out_jsonl)

    assert "email_01" in results
    assert results["email_01"].is_valid is True
    assert out_jsonl.exists()

    with open(out_jsonl, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["email_id"] == "email_01"
    assert record["extraction"]["customer"] == "Apex Industrial Corp"

