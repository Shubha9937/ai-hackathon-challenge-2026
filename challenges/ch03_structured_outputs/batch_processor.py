"""Batch processor and accuracy evaluation for Challenge 3.

Processes all 30 customer emails in data/emails/, executes extraction + validation + repair loop,
writes valid outputs to outputs/ch03/extracted_orders.jsonl, routes failures to outputs/needs_review/,
and evaluates field-level accuracy against data/emails/ground_truth.json.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from challenges.ch03_structured_outputs.extractor import EmailExtractor
from challenges.ch03_structured_outputs.schemas import OrderRequest
from challenges.ch03_structured_outputs.validator import ExtractionValidator, ValidationResult
from config.settings import get_settings
from models import BaseModelClient, get_client

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
EMAILS_DIR = DATA_DIR / "emails"
GROUND_TRUTH_PATH = EMAILS_DIR / "ground_truth.json"

OUTPUTS_DIR = BASE_DIR / "outputs" / "ch03"
OUTPUT_JSONL_PATH = OUTPUTS_DIR / "extracted_orders.jsonl"
EVALUATION_REPORT_PATH = OUTPUTS_DIR / "evaluation_report.json"
NEEDS_REVIEW_DIR = BASE_DIR / "outputs" / "needs_review"


class AccuracyEvaluator:
    """Calculates field-level evaluation metrics against ground truth."""

    def __init__(self, ground_truth: List[Dict[str, Any]]):
        self.ground_truth_by_id = {item["id"]: item for item in ground_truth}

    def evaluate(self, results: Dict[str, ValidationResult]) -> Dict[str, Any]:
        """Compute field-level precision and accuracy metrics."""
        total_examples = len(self.ground_truth_by_id)
        valid_count = 0
        needs_review_count = 0

        correct_customer = 0
        correct_intent = 0
        correct_secondary_intents = 0
        correct_urgency = 0
        correct_sku_handling = 0
        sku_checks = 0

        eval_details = []

        for email_id, gt in self.ground_truth_by_id.items():
            res = results.get(email_id)
            if not res or not res.is_valid or not res.order_request:
                needs_review_count += 1
                eval_details.append({
                    "email_id": email_id,
                    "status": "needs_review",
                    "customer_match": False,
                    "intent_match": False,
                    "urgency_match": False,
                })
                continue

            valid_count += 1
            extracted = res.order_request

            # Customer match: check if customer name matches (case-insensitive substring or exact)
            gt_customer = gt["customer"].lower().strip()
            ext_customer = extracted.customer.lower().strip()
            cust_match = (gt_customer in ext_customer) or (ext_customer in gt_customer)
            if cust_match:
                correct_customer += 1

            # Intent match
            intent_match = (extracted.intent.lower() == gt["intent"].lower())
            if intent_match:
                correct_intent += 1

            # Secondary intents match (set comparison)
            gt_secondaries = set(gt.get("secondary_intents", []))
            ext_secondaries = set(extracted.secondary_intents)
            if gt_secondaries == ext_secondaries:
                correct_secondary_intents += 1

            # Urgency match
            urgency_match = (extracted.urgency.lower() == gt.get("urgency", "").lower())
            if urgency_match:
                correct_urgency += 1

            # SKU discipline check: if ground truth SKU is None, extracted SKU must NOT be fabricated!
            gt_items = gt.get("line_items", [])
            ext_items = extracted.line_items

            sku_ok = True
            for i, gt_item in enumerate(gt_items):
                sku_checks += 1
                gt_sku = gt_item.get("sku")
                if i < len(ext_items):
                    ext_sku = ext_items[i].sku
                    # If GT had no SKU, model must NOT have invented one
                    if gt_sku is None and ext_sku is not None and ext_sku != "":
                        sku_ok = False
                    elif gt_sku is not None and ext_sku is not None and gt_sku.upper() != ext_sku.upper():
                        sku_ok = False
                else:
                    sku_ok = False

            if sku_ok:
                correct_sku_handling += 1

            eval_details.append({
                "email_id": email_id,
                "status": "valid",
                "customer_match": cust_match,
                "intent_match": intent_match,
                "secondary_intents_match": (gt_secondaries == ext_secondaries),
                "urgency_match": urgency_match,
                "sku_handling_ok": sku_ok,
            })

        metrics = {
            "total_emails": total_examples,
            "valid_extractions": valid_count,
            "needs_review_escalations": needs_review_count,
            "field_accuracy": {
                "customer_accuracy": round((correct_customer / total_examples) * 100, 2),
                "primary_intent_accuracy": round((correct_intent / total_examples) * 100, 2),
                "secondary_intents_accuracy": round((correct_secondary_intents / total_examples) * 100, 2),
                "urgency_accuracy": round((correct_urgency / total_examples) * 100, 2),
                "sku_discipline_accuracy": round((correct_sku_handling / total_examples) * 100, 2),
            },
            "overall_valid_rate": round((valid_count / total_examples) * 100, 2),
            "details": eval_details,
        }
        return metrics


class BatchProcessor:
    """Processes customer emails, coordinates validator and writes outputs."""

    def __init__(
        self,
        client: Optional[BaseModelClient] = None,
        provider: Optional[str] = None,
        max_repairs: int = 2,
        delay_seconds: Optional[float] = None,
    ):
        self.client = client or get_client(provider=provider)
        self.extractor = EmailExtractor(client=self.client)
        self.validator = ExtractionValidator(client=self.client, max_repairs=max_repairs)
        settings = get_settings()
        self.delay_seconds = delay_seconds if delay_seconds is not None else settings.batch_delay_seconds

    def process_all(
        self,
        emails_dir: Optional[Path] = None,
        output_file: Optional[Path] = None,
    ) -> Dict[str, ValidationResult]:
        """Run batch extraction over all customer email text files."""
        src_dir = emails_dir or EMAILS_DIR
        out_path = output_file or OUTPUT_JSONL_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)

        email_files = sorted(src_dir.glob("email_*.txt"))
        if not email_files:
            raise FileNotFoundError(f"No email text files found in {src_dir}")

        results: Dict[str, ValidationResult] = {}
        valid_records: List[Dict[str, Any]] = []

        print(f"\nProcessing {len(email_files)} emails using {self.client.provider_name.upper()} ({self.client.model_name})...")
        if self.delay_seconds > 0:
            print(f"Throttling rate: {self.delay_seconds:.2f}s delay between requests to stay safely under 50k TPM.\n")
        else:
            print()

        for idx, email_path in enumerate(email_files, 1):
            email_id = email_path.stem
            with open(email_path, "r", encoding="utf-8") as f:
                email_text = f.read()

            print(f"[{idx:02d}/{len(email_files)}] Extracting {email_id}...", end="", flush=True)

            try:
                candidate_dict, model_resp = self.extractor.extract(email_text)
            except Exception as e:
                candidate_dict = {"_parse_error": str(e)}

            # Validate and run up to 2 repair attempts if needed
            val_result = self.validator.validate_and_repair(
                email_id=email_id,
                email_text=email_text,
                initial_candidate=candidate_dict,
                client=self.client,
            )
            results[email_id] = val_result

            if val_result.is_valid and val_result.order_request:
                rep_msg = f" (repaired in {val_result.repair_attempts_made} attempts)" if val_result.repair_attempts_made > 0 else ""
                print(f" VALID{rep_msg}")
                record = {
                    "email_id": email_id,
                    "extraction": val_result.order_request.model_dump(),
                }
                valid_records.append(record)
            else:
                print(f" ESCALATED TO NEEDS_REVIEW ({len(val_result.errors)} errors)")

            # Throttling delay between requests to stay comfortably within rate limits
            if self.delay_seconds > 0 and idx < len(email_files):
                time.sleep(self.delay_seconds)

        # Write valid extractions to JSONL
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in valid_records:
                f.write(json.dumps(rec) + "\n")

        print(f"\nSaved {len(valid_records)} valid extractions to {out_path}")
        return results

    def run_evaluation(
        self,
        results: Dict[str, ValidationResult],
        ground_truth_path: Optional[Path] = None,
        report_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate extraction results against ground truth and write report."""
        gt_file = ground_truth_path or GROUND_TRUTH_PATH
        rep_file = report_path or EVALUATION_REPORT_PATH
        rep_file.parent.mkdir(parents=True, exist_ok=True)

        if not gt_file.exists():
            raise FileNotFoundError(f"Ground truth file not found at {gt_file}")

        with open(gt_file, "r", encoding="utf-8") as f:
            ground_truth = json.load(f)

        evaluator = AccuracyEvaluator(ground_truth)
        metrics = evaluator.evaluate(results)

        with open(rep_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        print("\n" + "=" * 65)
        print("  Challenge 3: Field-Level Extraction Accuracy Report")
        print("=" * 65)
        print(f"Total Emails Processed:        {metrics['total_emails']}")
        print(f"Valid Extractions:             {metrics['valid_extractions']}")
        print(f"Needs Review Escalations:      {metrics['needs_review_escalations']}")
        print(f"Overall Valid Rate:            {metrics['overall_valid_rate']}%")
        print("-" * 65)
        fa = metrics["field_accuracy"]
        print(f"Customer Name Accuracy:        {fa['customer_accuracy']}%")
        print(f"Primary Intent Accuracy:       {fa['primary_intent_accuracy']}%")
        print(f"Secondary Intents Accuracy:    {fa['secondary_intents_accuracy']}%")
        print(f"Urgency Accuracy:              {fa['urgency_accuracy']}%")
        print(f"SKU Discipline (No Fake SKUs): {fa['sku_discipline_accuracy']}%")
        print("=" * 65)
        print(f"Report saved to: {rep_file}\n")

        return metrics


def main(args: Optional[list[str]] = None) -> int:
    """CLI entry point for Challenge 3 batch processor."""
    parser = argparse.ArgumentParser(
        prog="python -m challenges.ch03_structured_outputs.batch_processor",
        description="Desk Assistant - Challenge 3: Structured Outputs Batch Processor",
    )
    parser.add_argument(
        "--provider",
        "-p",
        type=str,
        choices=["gpt", "claude"],
        default=None,
        help="Model provider to use",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=True,
        help="Run field-level accuracy evaluation against ground truth (default: True)",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=2,
        help="Maximum repair attempts before escalating to needs_review (default: 2)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Throttling delay in seconds between consecutive requests (default: from BATCH_DELAY_SECONDS or 0.5)",
    )

    parsed = parser.parse_args(args)

    try:
        processor = BatchProcessor(
            provider=parsed.provider,
            max_repairs=parsed.max_repairs,
            delay_seconds=parsed.delay,
        )
        results = processor.process_all()
        if parsed.evaluate:
            processor.run_evaluation(results)
        return 0
    except Exception as e:
        print(f"\nBatch processing failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

