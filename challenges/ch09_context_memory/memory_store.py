"""Per-Customer Long-Term Memory Store for Challenge 9.

Stores persistent structured customer facts across sessions in `memory_store/customers/<slug>.json`.
Features:
- Tools: read_customer_memory, write_customer_memory, update_customer_memory
- Relevance-based lookup (retrieves only memories relevant to customer(s) mentioned in query)
- Stretch Safety Guard: Rejects storing secrets, API keys, passwords, credit cards, or SSNs.
"""

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CUSTOMERS_DIR = BASE_DIR / "memory_store" / "customers"


# Stretch rule: patterns that must NEVER be stored in long-term memory
FORBIDDEN_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "Social Security Number (SSN)"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "Credit/payment card number"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "API key or cloud credential"),
    (re.compile(r"(?i)\b(?:password|passwd|secret_key|bearer\s+[A-Za-z0-9._-]{10,})\b"), "Password or secret token"),
]


class ReadCustomerMemoryArgs(BaseModel):
    customer: str = Field(..., min_length=1, description="Customer company name or slug (e.g., 'Apex Industrial Corp', 'Apex').")


class WriteCustomerMemoryArgs(BaseModel):
    customer: str = Field(..., min_length=1, description="Customer company name (e.g., 'Apex Industrial Corp').")
    key: str = Field(..., min_length=1, description="Short fact key (e.g., 'preferred_courier', 'delivery_window', 'tax_exempt').")
    value: str = Field(..., min_length=1, description="Concise factual value worth remembering across sessions.")


class UpdateCustomerMemoryArgs(BaseModel):
    customer: str = Field(..., min_length=1, description="Customer company name.")
    key: str = Field(..., min_length=1, description="Existing fact key to update.")
    value: str = Field(..., min_length=1, description="Updated factual value.")


def _slugify_customer(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return clean or "unknown_customer"


def check_memory_safety(key: str, value: str) -> Optional[str]:
    """Return a violation reason if key/value contains sensitive PII/secrets that must never be stored."""
    combined = f"{key}: {value}"
    for pattern, label in FORBIDDEN_PATTERNS:
        if pattern.search(combined):
            return f"Blocked by memory safety policy: {label} must never be persisted in long-term memory."
    if any(forbidden in key.lower() for forbidden in ("password", "secret", "api_key", "credit_card", "ssn", "cvv")):
        return f"Blocked by memory safety policy: key '{key}' is not permitted."
    return None


class CustomerMemoryStore:
    """Manages persistent per-customer JSON memory records across restarts."""

    def __init__(self, customers_dir: Optional[Path] = None):
        self.customers_dir = customers_dir or CUSTOMERS_DIR
        self.customers_dir.mkdir(parents=True, exist_ok=True)

    def _find_matching_file(self, customer: str) -> Optional[Path]:
        slug = _slugify_customer(customer)
        exact = self.customers_dir / f"{slug}.json"
        if exact.exists():
            return exact
        # Partial match (e.g. 'Apex' -> 'apex_industrial_corp.json')
        for p in sorted(self.customers_dir.glob("*.json")):
            if slug in p.stem or p.stem in slug:
                return p
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                cname = str(data.get("customer", "")).lower()
                if customer.strip().lower() in cname:
                    return p
            except Exception:
                continue
        return None

    def read_memory(self, customer: str) -> Dict[str, Any]:
        path = self._find_matching_file(customer)
        if not path:
            return {
                "ok": True,
                "customer": customer,
                "found": False,
                "facts": {},
            }
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "customer": data.get("customer", customer),
            "found": True,
            "facts": data.get("facts", {}),
            "updated_at": data.get("updated_at"),
        }

    def write_memory(self, customer: str, key: str, value: str) -> Dict[str, Any]:
        violation = check_memory_safety(key, value)
        if violation:
            return {"ok": False, "error": violation}

        path = self._find_matching_file(customer) or (self.customers_dir / f"{_slugify_customer(customer)}.json")
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = {"customer": customer.strip(), "facts": {}, "history": []}

        clean_key = _slugify_customer(key)
        now = datetime.now().isoformat(timespec="seconds")
        data["facts"][clean_key] = value.strip()
        data["updated_at"] = now
        data.setdefault("history", []).append({"op": "write", "key": clean_key, "value": value.strip(), "ts": now})
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "customer": data["customer"],
            "key": clean_key,
            "value": value.strip(),
            "storage_path": str(path),
        }

    def update_memory(self, customer: str, key: str, value: str) -> Dict[str, Any]:
        violation = check_memory_safety(key, value)
        if violation:
            return {"ok": False, "error": violation}

        path = self._find_matching_file(customer)
        if not path:
            return {
                "ok": False,
                "error": f"No existing memory record found for customer '{customer}'. Use write_customer_memory first.",
            }

        data = json.loads(path.read_text(encoding="utf-8"))
        clean_key = _slugify_customer(key)
        now = datetime.now().isoformat(timespec="seconds")
        old_val = data.get("facts", {}).get(clean_key)
        data.setdefault("facts", {})[clean_key] = value.strip()
        data["updated_at"] = now
        data.setdefault("history", []).append(
            {"op": "update", "key": clean_key, "old_value": old_val, "value": value.strip(), "ts": now}
        )
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "customer": data["customer"],
            "key": clean_key,
            "old_value": old_val,
            "new_value": value.strip(),
        }

    def list_customers(self) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for p in sorted(self.customers_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                records.append({
                    "customer": data.get("customer", p.stem),
                    "fact_count": len(data.get("facts", {})),
                    "facts": data.get("facts", {}),
                    "updated_at": data.get("updated_at"),
                })
            except Exception:
                continue
        return records

    def retrieve_relevant_memories(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve ONLY memories whose customer name appears in the query (not dumped blindly)."""
        q_lower = query.lower()
        hits: List[Dict[str, Any]] = []
        for rec in self.list_customers():
            cname = rec["customer"].lower()
            # Match full customer name or distinct first word (e.g. 'apex' for 'Apex Industrial Corp')
            first_token = cname.split()[0] if cname.split() else ""
            if cname in q_lower or (len(first_token) >= 4 and first_token in q_lower):
                if rec["facts"]:
                    hits.append(rec)
        return hits
