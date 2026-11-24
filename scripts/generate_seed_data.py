"""Seed data generation script for Meridian Supply Co.

Generates:
1. data/catalog.csv (200 products across 8 categories with MS-XXX-YYYY SKU format)
2. data/orders.db (SQLite database with 500 orders and planted 10 pricing mismatches)
3. data/mismatches_key.json (Evaluation record of planted mismatches, private to tests)
4. data/policies/*.md (12 markdown policies with tables, contradictory documents)
5. data/emails/email_01.txt .. email_30.txt (30 customer emails with various intents)
6. data/emails/ground_truth.json (Ground-truth annotations for accuracy evaluation)

Deterministic and repeatable using fixed random seed.
"""

import csv
import json
import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
EMAILS_DIR = DATA_DIR / "emails"

DATA_DIR.mkdir(parents=True, exist_ok=True)
POLICIES_DIR.mkdir(parents=True, exist_ok=True)
EMAILS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    ("Valves", "VLV"),
    ("Pumps", "PMP"),
    ("Pipes & Tubing", "PIP"),
    ("Fittings & Flanges", "FLG"),
    ("Gaskets & Seals", "GSK"),
    ("Fasteners & Hardware", "FAS"),
    ("Sensors & Gauges", "SNS"),
    ("Safety & PPE", "SAF"),
]

PRODUCT_TEMPLATES = {
    "VLV": [
        ("High-Pressure Ball Valve {size}", "{size} ANSI 300, PTFE Seal, WCB Carbon Steel Body", 85.0, 320.0),
        ("Industrial Gate Valve {size}", "{size} Flanged Class 150, Rising Stem, Cast Iron", 110.0, 450.0),
        ("Check Valve {size}", "{size} Dual-Plate Wafer, SS316 Disc, EPDM Seal", 70.0, 240.0),
        ("Butterfly Valve {size}", "{size} Lug Type, Lever Operated, Ductile Iron Body", 65.0, 210.0),
        ("Needle Valve {size}", "{size} 6000 PSI Stainless Steel 316, NPT Female", 45.0, 160.0),
    ],
    "PMP": [
        ("Centrifugal Slurry Pump {size}", "Heavy duty {size} discharge, high chrome impeller, 15HP motor", 1200.0, 4800.0),
        ("Submersible Sump Pump {size}", "{size} outlet, 304 Stainless casing, 2HP 230V", 450.0, 1100.0),
        ("Chemical Metering Pump", "Diaphragm style, PTFE liquid head, 4-20mA control, 0-20 GPH", 380.0, 950.0),
        ("Rotary Gear Pump {size}", "{size} ports, bronze gears, positive displacement, 50 GPM", 520.0, 1400.0),
        ("Air-Operated Diaphragm Pump {size}", "{size} inlet/outlet, Polypropylene body, Santoprene diaphragms", 310.0, 890.0),
    ],
    "PIP": [
        ("Seamless Carbon Steel Pipe {size} x 20ft", "Schedule 40 ASTM A106 Grade B, Plain Ends", 60.0, 280.0),
        ("Stainless Steel Tubing {size} x 10ft", "316L Seamless, 0.065 wall, bright annealed", 40.0, 190.0),
        ("Galvanized Structural Pipe {size} x 21ft", "Schedule 40 Hot-Dip Galvanized, Threaded Both Ends", 55.0, 240.0),
        ("High-Density Polyethylene Pipe {size} x 50ft", "SDR 11 PE4710 200 PSI Working Pressure", 75.0, 310.0),
        ("Rigid PVC Schedule 80 Conduit {size} x 10ft", "NEMA TC-2 rated, industrial chemical resistant", 25.0, 95.0),
    ],
    "FLG": [
        ("Weld Neck Flange {size}", "Class 300 Raised Face, ASTM A105 Forged Carbon Steel", 32.0, 145.0),
        ("Slip-On Flange {size}", "Class 150 Flat Face, 316 Stainless Steel", 28.0, 120.0),
        ("Threaded Pipe Tee {size}", "Class 3000 Forged Carbon Steel NPT Female", 18.0, 75.0),
        ("90 Degree Long Radius Elbow {size}", "Schedule 40 Butt-Weld ASTM A234 WPB", 22.0, 95.0),
        ("Concentric Reducer {size}", "Schedule 80 to 40 Butt-Weld Carbon Steel", 25.0, 110.0),
    ],
    "GSK": [
        ("Spiral Wound Gasket {size}", "Class 300 SS304/Graphite with Carbon Steel Outer Ring", 12.0, 48.0),
        ("Full Face Neoprene Gasket {size}", "1/8 inch thickness, 60 Durometer, Class 150 drilling", 8.0, 32.0),
        ("Viton O-Ring Pack (10ct)", "75 Durometer Black Fluorocarbon, Chemical and Heat Resistant", 15.0, 65.0),
        ("Expanded PTFE Joint Sealant Ribbon", "1/2 inch x 15ft self-adhesive backing, universal seal", 35.0, 95.0),
        ("Ring Joint Metal Gasket R-{size}", "Octagonal Soft Iron, ASME B16.20 for high pressure flanges", 24.0, 85.0),
    ],
    "FAS": [
        ("Heavy Hex Bolt Pack (25ct) {size}", "ASTM A193 Grade B7 Alloy Steel with 2H Hex Nuts", 35.0, 120.0),
        ("Stainless Hex Cap Screw (50ct) {size}", "316 Stainless Steel, Fully Threaded, 1/2-13 x 2-1/2", 40.0, 110.0),
        ("All-Thread Stud Rod (5ct) {size}", "B7 Alloy Steel, Cadmium Plated, 3/4-10 x 12 inches", 28.0, 85.0),
        ("Structural Washer Pack (100ct) {size}", "ASTM F436 Hardened Steel Round Flat Washers", 18.0, 55.0),
        ("U-Bolt with Hex Nuts {size}", "Hot-Dip Galvanized Carbon Steel for nominal pipe support", 12.0, 42.0),
    ],
    "SNS": [
        ("Differential Pressure Transmitter", "4-20mA HART protocol, 0-100 PSI range, LCD display", 420.0, 1150.0),
        ("Bimetal Industrial Thermometer {size}", "3-inch dial, 1/2 NPT back connection, 0-300 deg F", 45.0, 130.0),
        ("Vibration Sensor 4-20mA Output", "Top exit 2-pin connector, 0-1 in/sec RMS, dynamic monitoring", 180.0, 450.0),
        ("Digital Pressure Gauge {size}", "0.25% Accuracy, SS wetted parts, 0-500 PSI battery powered", 120.0, 340.0),
        ("Ultrasonic Level Transmitter", "2-wire 24VDC loop powered, 26ft detection range, IP67", 350.0, 890.0),
    ],
    "SAF": [
        ("Full Body Fall Protection Harness", "3 D-Rings, Quick-connect buckles, ANSI Z359.11 compliant", 85.0, 220.0),
        ("Chemical Splash Safety Goggles (10pk)", "Anti-fog indirect vent, ANSI Z87.1 D3 rated", 45.0, 110.0),
        ("High-Visibility Class 3 Parka", "Waterproof breathable shell, reflective striping, sizes L-3XL", 75.0, 185.0),
        ("Cut-Resistant Nitrile Coated Gloves (12pr)", "ANSI Cut Level A4, sandy nitrile palm coating", 38.0, 92.0),
        ("Portable Multi-Gas Detector (4-Gas)", "O2, LEL, CO, H2S sensors with audible/visual vibrating alarm", 450.0, 980.0),
    ],
}

SIZES = ['1/2"', '3/4"', '1"', '1-1/2"', '2"', '3"', '4"', '6"', '8"']


def generate_catalog(rng: random.Random) -> list[dict]:
    """Generate 200 catalog products across categories."""
    catalog = []
    prod_id = 100

    # 25 products per category x 8 categories = 200 products
    for category_name, code in CATEGORIES:
        templates = PRODUCT_TEMPLATES[code]
        for i in range(25):
            tmpl, spec_tmpl, min_p, max_p = templates[i % len(templates)]
            size = rng.choice(SIZES)
            num_str = f"{prod_id:04d}"
            sku = f"MS-{code}-{num_str}"
            prod_id += 10

            name = tmpl.replace("{size}", size)
            specs = spec_tmpl.replace("{size}", size)
            unit_price = round(rng.uniform(min_p, max_p), 2)
            stock = rng.randint(5, 500)

            catalog.append({
                "sku": sku,
                "name": name,
                "category": category_name,
                "unit_price": unit_price,
                "stock": stock,
                "specifications": specs,
            })

    catalog_csv_path = DATA_DIR / "catalog.csv"
    with open(catalog_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specifications"])
        writer.writeheader()
        writer.writerows(catalog)

    print(f"Generated {len(catalog)} catalog items at {catalog_csv_path}")
    return catalog


CUSTOMERS = [
    ("Apex Industrial Corp", "purchasing@apexind.com", "John Miller"),
    ("Vortex Energy Systems", "ops@vortexenergy.com", "Sarah Jenkins"),
    ("Titan Pipeline Solutions", "orders@titanpipe.com", "Robert Chen"),
    ("Blue Ridge Chemical Co", "supply@blueridgechem.com", "Elena Rostova"),
    ("Pinnacle Manufacturing Ltd", "procurement@pinnaclemfg.com", "Marcus Vance"),
    ("Cascade Paper & Pulp", "maintenance@cascadepulp.com", "Dave Kowalski"),
    ("Ironclad Mechanical", "estimating@ironcladmech.com", "Linda Zhang"),
    ("Redwood Power & Water", "warehouse@redwoodpower.com", "Tom Bradley"),
    ("Great Lakes Fabrication", "buyers@greatlakesfab.com", "Emily Davis"),
    ("Gulf Coast Refining Inc", "spares@gulfcoastrefining.com", "Carlos Mendez"),
    ("Highland Marine Services", "supplies@highlandmarine.com", "Fiona Gallagher"),
    ("Summit Mining Operations", "logistics@summitmining.com", "Kevin O'Connor"),
    ("Metro Wastewater Authority", "purchasing@metrowastewater.gov", "Patricia Wright"),
    ("Zenith Aerospace Ground", "parts@zenithaero.com", "Greg Larson"),
    ("Northern Heavy Industries", "orders@northernheavy.com", "Alicia Morales"),
]

CARRIERS = ["FedEx Freight", "Old Dominion Freight Line", "R+L Carriers", "UPS Freight", "Estes Express", "Dayton Freight"]
STATUSES = ["Delivered", "In Transit", "Processing", "Awaiting Shipment", "Pending Review", "Cancelled"]


def generate_orders_db(catalog: list[dict], rng: random.Random) -> list[dict]:
    """Generate orders.db with ~500 orders and plant 10 pricing mismatches."""
    db_path = DATA_DIR / "orders.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE orders (
        order_id TEXT PRIMARY KEY,
        customer TEXT NOT NULL,
        customer_contact TEXT NOT NULL,
        customer_email TEXT NOT NULL,
        status TEXT NOT NULL,
        order_date TEXT NOT NULL,
        required_date TEXT NOT NULL,
        shipping_carrier TEXT NOT NULL,
        total_amount REAL NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE order_items (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT NOT NULL,
        sku TEXT NOT NULL,
        product_name TEXT NOT NULL,
        quantity INTEGER NOT NULL,
        unit_price REAL NOT NULL,
        line_total REAL NOT NULL,
        FOREIGN KEY (order_id) REFERENCES orders (order_id)
    )
    """)

    catalog_by_sku = {p["sku"]: p for p in catalog}
    skus = list(catalog_by_sku.keys())

    base_date = datetime(2026, 1, 10)
    total_orders = 500

    # Pick 10 specific order indexes to plant pricing mismatches
    mismatch_order_indices = sorted(rng.sample(range(10, total_orders - 10), 10))
    planted_mismatches = []

    for order_idx in range(total_orders):
        order_id = f"ORD-2026-{1000 + order_idx:04d}"
        cust_name, cust_email, cust_contact = rng.choice(CUSTOMERS)
        order_days_offset = int((order_idx / total_orders) * 300)
        order_dt = base_date + timedelta(days=order_days_offset)
        req_dt = order_dt + timedelta(days=rng.randint(3, 14))

        status = rng.choice(STATUSES)
        carrier = rng.choice(CARRIERS)

        num_items = rng.randint(1, 6)
        order_skus = rng.sample(skus, num_items)

        order_total = 0.0
        items_data = []

        is_mismatch_order = (order_idx in mismatch_order_indices)
        mismatch_item_idx = rng.randint(0, num_items - 1) if is_mismatch_order else -1

        for idx, sku in enumerate(order_skus):
            prod = catalog_by_sku[sku]
            qty = rng.randint(1, 20)
            catalog_price = prod["unit_price"]

            if idx == mismatch_item_idx:
                # Plant mismatch: deviate by 15-40%
                deviation_factor = rng.choice([0.70, 0.75, 1.25, 1.35, 1.40])
                billed_price = round(catalog_price * deviation_factor, 2)
                planted_mismatches.append({
                    "order_id": order_id,
                    "customer": cust_name,
                    "sku": sku,
                    "product_name": prod["name"],
                    "quantity": qty,
                    "catalog_price": catalog_price,
                    "billed_price": billed_price,
                    "difference": round(billed_price - catalog_price, 2),
                    "reason": "Planted pricing discrepancy between catalog.csv and orders.db for Challenge 4 audit"
                })
            else:
                billed_price = catalog_price

            line_total = round(qty * billed_price, 2)
            order_total += line_total
            items_data.append((order_id, sku, prod["name"], qty, billed_price, line_total))

        order_total = round(order_total, 2)

        cur.execute("""
            INSERT INTO orders (order_id, customer, customer_contact, customer_email, status, order_date, required_date, shipping_carrier, total_amount)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (order_id, cust_name, cust_contact, cust_email, status, order_dt.strftime("%Y-%m-%d"), req_dt.strftime("%Y-%m-%d"), carrier, order_total))

        cur.executemany("""
            INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price, line_total)
            VALUES (?, ?, ?, ?, ?, ?)
        """, items_data)

    conn.commit()
    conn.close()

    # Save planted mismatches key to private test key file
    mismatch_key_path = DATA_DIR / "mismatches_key.json"
    with open(mismatch_key_path, "w", encoding="utf-8") as f:
        json.dump(planted_mismatches, f, indent=2)

    print(f"Generated {total_orders} orders in {db_path} with {len(planted_mismatches)} planted mismatches recorded in {mismatch_key_path}")
    return planted_mismatches


def generate_policies():
    """Generate 12 Markdown policy documents with tables and contradictory rules."""
    policies = {
        "returns_policy_2024.md": """# Meridian Supply Co. - Returns Policy (2024 Edition)
**Effective Date:** January 1, 2024
**Superseded By:** Returns Policy 2025 Edition (Effective January 1, 2025)
**Status:** Archived / Reference Only

Meridian Supply Co. accepts returns for standard stocked items subject to the following legacy terms:

1. **Return Window:** All return requests must be filed within thirty (30) calendar days from invoice date.
2. **Restocking Fee:** A standard restocking fee of 15% applies to all non-defective returned merchandise.
3. **Return Authorization:** An RMA (Return Material Authorization) number must be requested prior to shipment.
4. **Non-Returnable Items:**
   - Custom cut tubing or pipe
   - Custom machined flange assemblies
   - Opened gasket and seal packs
   - Hazardous chemicals or opened adhesives

### 2024 Restocking & Fee Schedule
| Category | Restocking Fee | Inspection Fee | Return Window |
| :--- | :--- | :--- | :--- |
| Standard Valves & Gauges | 15% | $0.00 | 30 Days |
| Heavy Slurry & Sump Pumps | 20% | $75.00 | 20 Days |
| Fasteners (Unopened Boxes) | 10% | $0.00 | 30 Days |
| PPE & Safety Gear | 15% | $0.00 | 30 Days |
""",

        "returns_policy_2025.md": """# Meridian Supply Co. - Returns Policy (Current 2025/2026 Edition)
**Effective Date:** January 1, 2025
**Applies To:** All purchases made on or after January 1, 2025
**Status:** Current Governing Policy

This policy supersedes all prior editions regarding returns, refunds, and replacements for Meridian Supply Co.

### 1. Extended Return Window
Customers may request returns within forty-five (45) calendar days of delivery confirmation.

### 2. Lowered Restocking Fees
To support customer operational flexibility, standard restocking fees are reduced to 10% for unopened stock items returned in original manufacturer packaging.

### 3. RMA Procedure
1. Contact Desk or email `support@meridiansupply.example.com` to obtain an RMA number.
2. RMA numbers remain valid for 21 calendar days from issuance.
3. Affix RMA label prominently on shipping crate or parcel.

### 2025 Current Fee & Return Matrix
| Product Line | Restocking Fee | Return Window | Condition Requirements |
| :--- | :--- | :--- | :--- |
| Valves & Actuators | 10% | 45 Days | Uninstalled, factory sealed caps |
| Industrial Pumps & Motors | 12% | 45 Days | Crated, never filled with liquid |
| Pipe & Tubing (Full Lengths) | 10% | 30 Days | Undamaged mill coating, no cuts |
| Fasteners & Hardware | 5% | 45 Days | Full unopened box count |
| Safety & PPE | 0% (Free Return) | 45 Days | Original tags and hygienic seal intact |
| Chemical/Hazardous Materials | Non-Returnable | N/A | Strictly non-returnable once dispatched |
""",

        "warranty_policy.md": """# Meridian Supply Co. - Manufacturer Warranty Terms
**Effective Date:** October 1, 2024

### 1. Standard Limited Warranty
All industrial hardware, valves, piping components, and instrumentation sold by Meridian Supply Co. carry a standard twelve (12) month limited warranty against defects in materials and workmanship under normal operational use.

### 2. Heavy Machinery & Pumps
Centrifugal slurry pumps, positive displacement pumps, and submersible systems carry a comprehensive twenty-four (24) month mechanical warranty from delivery date.

### 3. Exclusions
Warranty does not cover:
- Normal wear and tear (O-rings, packing, mechanical seals subject to caustic media).
- Improper installation or operation exceeding rated pressure/temperature limits.
- Modifications performed without written authorization.
""",

        "standard_shipping_policy.md": """# Meridian Supply Co. - Standard Shipping & Logistics Policy
**Effective Date:** March 15, 2025

### 1. Shipping Methods
Orders are routed through vetted freight carriers based on weight and volume:
- **Small Parcel (< 150 lbs):** FedEx Ground, UPS Freight Priority.
- **LTL Freight (> 150 lbs or palletized):** Old Dominion Freight Line, R+L Carriers, Estes Express.
- **Dedicated Flatbed:** Available upon request for oversized pipe and heavy machinery.

### 2. Transit Times
- Regional Ground (Zone 1-3): 1 to 2 business days.
- National Ground (Zone 4-7): 3 to 5 business days.
- Standard order cutoff for same-day dispatch is 12:00 PM EST for in-stock items.
""",

        "hazardous_materials_policy.md": """# Meridian Supply Co. - Hazardous Materials Policy
**Effective Date:** June 1, 2025

### 1. Hazmat Classification
Certain industrial cleaners, thread sealants, lithium instrumentation battery packs, and chemical-resistant compounds are classified as hazardous under DOT 49 CFR.

### 2. Handling Surcharges
- Domestic Ground Hazmat surcharge: $48.50 per parcel.
- Air freight is prohibited for hazard classes 3, 4.1, and 8.
- Signed Hazmat receiving documentation is mandatory upon delivery.
""",

        "bulk_pricing_policy.md": """# Meridian Supply Co. - Volume Discount & Bulk Pricing Policy
**Effective Date:** January 1, 2025

Meridian Supply Co. offers tiered discounts for volume commitments on single purchase orders or annual contract commitments.

### Standard Volume Discount Tiers
| Tier | Order Quantity (Single SKU) | Discount Off Catalog Price | Approved Approval Level |
| :--- | :--- | :--- | :--- |
| Tier 1 | 10 – 49 units | 5.0% | Automatic at Checkout |
| Tier 2 | 50 – 99 units | 10.0% | Automatic at Checkout |
| Tier 3 | 100 – 249 units | 15.0% | Account Manager Review |
| Tier 4 | 250+ units | 20.0% | Operations Director Approval |

*Note: Custom engineered pumps and specialty alloys are exempt from automatic Tier 3/4 discounts.*
""",

        "credit_terms_policy.md": """# Meridian Supply Co. - Commercial Credit & Payment Terms
**Effective Date:** January 1, 2025

### 1. Payment Terms
- **Standard Account Terms:** Net 30 days from date of invoice upon credit approval.
- **Extended Terms (Approved Enterprise):** Net 60 days for established accounts with minimum $250k annual spend.
- **Early Payment Incentive:** 2% discount if paid within 10 days of invoice date (2/10 Net 30).

### 2. Credit Limits
Initial credit lines are established at $25,000 upon submission of three commercial credit references.
""",

        "emergency_orders_policy.md": """# Meridian Supply Co. - Emergency Expedited Order Policy
**Effective Date:** February 1, 2025

For plant shutdowns, pipeline ruptures, and critical facility repairs, Meridian Supply Co. provides 24/7 hot-shot dispatch.

### Emergency Expedited Fees
| Service Level | Dispatch Timeframe | Fee Structure |
| :--- | :--- | :--- |
| Same-Day Rush Dispatch | Dispatched within 2 hours of order confirmation | $250 flat fee + carrier premium |
| Next Flight Out (NFO) | Dispatched on earliest commercial cargo flight | $500 flat fee + air freight |
| Dedicated Courier Hot-Shot | Dedicated point-to-point sprinter van or flatbed | $3.50 per loaded mile ($350 minimum) |
""",

        "cancellation_policy.md": """# Meridian Supply Co. - Order Cancellation Policy
**Effective Date:** April 1, 2025

1. **Standard Stock Items:** Cancellations are accepted free of charge if requested before order status transitions to 'Awaiting Shipment' or 'In Transit'.
2. **Post-Dispatch Cancellations:** Treated as returns subject to standard restocking fees.
3. **Special Order & Custom Fabrications:** Non-cancellable once raw material cutting or machining has begun.
""",

        "restocking_fees_policy.md": """# Meridian Supply Co. - Restocking & Warehouse Re-entry Policy
**Effective Date:** January 1, 2025

Restocking fees cover warehouse receipt, decontamination checks, pressure recertification, and repackaging.
- Standard catalog products: 10% restocking charge.
- Heavy rotating machinery: 12% restocking charge.
- Opened or unpackaged hardware: Subject to 25% repackaging fee if accepted.
""",

        "damaged_goods_claims_policy.md": """# Meridian Supply Co. - Freight Damage Claims Policy
**Effective Date:** July 1, 2025

### 1. Delivery Inspection Requirement
Consignees must inspect all shipments upon delivery and note visible carton/crate damage on the carrier's Bill of Lading (BOL).

### 2. Concealed Damage Reporting
Concealed damage must be reported within five (5) business days of delivery with digital photographs of the packaging, shipping label, and damaged components. Meridian will arrange immediate replacement dispatch at no cost.
""",

        "international_freight_policy.md": """# Meridian Supply Co. - International Export Logistics
**Effective Date:** May 1, 2025

1. **Incoterms:** Standard international sales are executed under Incoterms 2020 Ex Works (EXW) or Free Carrier (FCA Houston, TX).
2. **Export Compliance:** All shipments are screened in accordance with US Department of Commerce EAR and ITAR regulations.
3. **Documentation:** Meridian provides Commercial Invoice, Packing List, Certificate of Origin, and Mill Test Reports (MTRs).
"""
    }

    for filename, content in policies.items():
        filepath = POLICIES_DIR / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

    print(f"Generated {len(policies)} policy documents in {POLICIES_DIR}")


def generate_emails_and_ground_truth(catalog: list[dict]):
    """Generate 30 synthetic customer emails and matching ground truth."""
    # Find some sample SKUs for exact references
    vlv_sku = next(p["sku"] for p in catalog if "MS-VLV" in p["sku"])
    pmp_sku = next(p["sku"] for p in catalog if "MS-PMP" in p["sku"])
    pip_sku = next(p["sku"] for p in catalog if "MS-PIP" in p["sku"])
    flg_sku = next(p["sku"] for p in catalog if "MS-FLG" in p["sku"])
    gsk_sku = next(p["sku"] for p in catalog if "MS-GSK" in p["sku"])
    fas_sku = next(p["sku"] for p in catalog if "MS-FAS" in p["sku"])
    sns_sku = next(p["sku"] for p in catalog if "MS-SNS" in p["sku"])
    saf_sku = next(p["sku"] for p in catalog if "MS-SAF" in p["sku"])

    emails_data = [
        # 1. Simple Order with exact SKU
        {
            "id": "email_01",
            "from": "John Miller <purchasing@apexind.com>",
            "subject": "Purchase Order - Valves",
            "body": f"Hello Desk team,\n\nPlease process an order for 10 units of SKU {vlv_sku}. We need these delivered by next Friday (2026-10-15). Standard delivery to our main plant dock.\n\nThank you,\nJohn Miller\nApex Industrial Corp",
            "customer": "Apex Industrial Corp",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.95,
            "requested_date": "2026-10-15",
            "line_items": [
                {"sku": vlv_sku, "product_description": "High-Pressure Ball Valve", "quantity": 10, "unit": "units"}
            ]
        },
        # 2. Order with natural language description (NO SKU)
        {
            "id": "email_02",
            "from": "Sarah Jenkins <ops@vortexenergy.com>",
            "subject": "Urgent pump requirement",
            "body": "Hi Desk,\n\nOur cooling loop pump failed this morning. We urgently need 2 units of your 2-inch submersible sump pump with stainless casing. Please rush these out today if possible!\n\nBest,\nSarah Jenkins\nVortex Energy Systems",
            "customer": "Vortex Energy Systems",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "critical",
            "confidence": 0.90,
            "requested_date": None,
            "line_items": [
                {"sku": None, "product_description": "2-inch submersible sump pump with stainless casing", "quantity": 2, "unit": "units"}
            ]
        },
        # 3. Status question
        {
            "id": "email_03",
            "from": "Robert Chen <orders@titanpipe.com>",
            "subject": "Status check on ORD-2026-1045",
            "body": "Good morning,\n\nCould you please provide a tracking update on our pending order ORD-2026-1045? Our site crew is awaiting the shipment.\n\nThanks,\nRobert Chen\nTitan Pipeline Solutions",
            "customer": "Titan Pipeline Solutions",
            "intent": "status",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.98,
            "requested_date": None,
            "line_items": []
        },
        # 4. Complaint
        {
            "id": "email_04",
            "from": "Elena Rostova <supply@blueridgechem.com>",
            "subject": "Damaged goods in delivery for ORD-2026-1120",
            "body": "Dear Meridian Support,\n\nWe unpacked order ORD-2026-1120 this afternoon and found 4 of the raised face flanges severely gouged and unsealed. The wooden crate arrived crushed. This is unacceptable for high-pressure lines.\n\nElena Rostova\nBlue Ridge Chemical Co",
            "customer": "Blue Ridge Chemical Co",
            "intent": "complaint",
            "secondary_intents": [],
            "urgency": "high",
            "confidence": 0.95,
            "requested_date": None,
            "line_items": []
        },
        # 5. Return request
        {
            "id": "email_05",
            "from": "Marcus Vance <procurement@pinnaclemfg.com>",
            "subject": "RMA request for excess gasket inventory",
            "body": "Hello,\n\nWe over-ordered on our recent turnaround and would like an RMA to return 8 packs of spiral wound gaskets (unopened, original packaging). Order was received 12 days ago.\n\nRegards,\nMarcus Vance\nPinnacle Manufacturing Ltd",
            "customer": "Pinnacle Manufacturing Ltd",
            "intent": "return",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.95,
            "requested_date": None,
            "line_items": [
                {"sku": None, "product_description": "spiral wound gaskets unopened packs", "quantity": 8, "unit": "packs"}
            ]
        },
        # 6. Multi-intent: Order + Status
        {
            "id": "email_06",
            "from": "Dave Kowalski <maintenance@cascadepulp.com>",
            "subject": "New order and quick tracking check",
            "body": f"Desk team,\n\nFirst, please enter a new purchase order for 50 pieces of {fas_sku}. Need them by 2026-11-01.\nAlso, can you tell us where our previous shipment ORD-2026-1088 is currently located?\n\nDave Kowalski\nCascade Paper & Pulp",
            "customer": "Cascade Paper & Pulp",
            "intent": "order",
            "secondary_intents": ["status"],
            "urgency": "medium",
            "confidence": 0.92,
            "requested_date": "2026-11-01",
            "line_items": [
                {"sku": fas_sku, "product_description": "Heavy Hex Bolt Pack", "quantity": 50, "unit": "pieces"}
            ]
        },
        # 7. Multi-intent: Complaint + Return
        {
            "id": "email_07",
            "from": "Linda Zhang <estimating@ironcladmech.com>",
            "subject": "Wrong item delivered - RMA requested",
            "body": "Hi Desk,\n\nWe ordered carbon steel gate valves on ORD-2026-1215, but your warehouse shipped us butterfly valves instead. We cannot use these. Please issue an RMA return label and refund our account immediately.\n\nLinda Zhang\nIronclad Mechanical",
            "customer": "Ironclad Mechanical",
            "intent": "complaint",
            "secondary_intents": ["return"],
            "urgency": "high",
            "confidence": 0.94,
            "requested_date": None,
            "line_items": []
        },
        # 8. Order with multiple line items, mixed SKU and description
        {
            "id": "email_08",
            "from": "Tom Bradley <warehouse@redwoodpower.com>",
            "subject": "Consolidated Material Request",
            "body": f"Hello,\n\nPlease quote and book the following items:\n1. 15 units of {saf_sku}\n2. 4 rolls of 1/2-inch expanded PTFE joint sealant ribbon\n3. 20 lengths of 2-inch seamless carbon steel pipe\n\nTarget delivery date is 2026-11-15.\n\nTom Bradley\nRedwood Power & Water",
            "customer": "Redwood Power & Water",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.91,
            "requested_date": "2026-11-15",
            "line_items": [
                {"sku": saf_sku, "product_description": "Safety Equipment", "quantity": 15, "unit": "units"},
                {"sku": None, "product_description": "1/2-inch expanded PTFE joint sealant ribbon", "quantity": 4, "unit": "rolls"},
                {"sku": None, "product_description": "2-inch seamless carbon steel pipe", "quantity": 20, "unit": "lengths"}
            ]
        },
        # 9. Other intent (General inquiry)
        {
            "id": "email_09",
            "from": "Emily Davis <buyers@greatlakesfab.com>",
            "subject": "Question regarding Net 30 credit applications",
            "body": "Good afternoon,\n\nWe are looking to set up an open trade account with Meridian. Could you send over the credit application form and details on your volume rebate schedule?\n\nEmily Davis\nGreat Lakes Fabrication",
            "customer": "Great Lakes Fabrication",
            "intent": "other",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.96,
            "requested_date": None,
            "line_items": []
        },
        # 10. Urgent Order with no SKU
        {
            "id": "email_10",
            "from": "Carlos Mendez <spares@gulfcoastrefining.com>",
            "subject": "EMERGENCY: 4-Gas detectors required",
            "body": "Desk Helpdesk,\n\nWe have an emergency outage tomorrow morning and require 6 portable multi-gas detectors (4-gas: O2, LEL, CO, H2S). Can you dispatch these via courier today?\n\nCarlos Mendez\nGulf Coast Refining Inc",
            "customer": "Gulf Coast Refining Inc",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "critical",
            "confidence": 0.93,
            "requested_date": None,
            "line_items": [
                {"sku": None, "product_description": "portable multi-gas detectors (4-gas: O2, LEL, CO, H2S)", "quantity": 6, "unit": "units"}
            ]
        },
        # 11. Status question
        {
            "id": "email_11",
            "from": "Fiona Gallagher <supplies@highlandmarine.com>",
            "subject": "Delivery ETA for shipment ORD-2026-1302",
            "body": "Hello,\n\nCan you check the current carrier status for order ORD-2026-1302? The drydock team needs an exact delivery window.\n\nFiona Gallagher\nHighland Marine Services",
            "customer": "Highland Marine Services",
            "intent": "status",
            "secondary_intents": [],
            "urgency": "high",
            "confidence": 0.97,
            "requested_date": None,
            "line_items": []
        },
        # 12. Order with exact SKU
        {
            "id": "email_12",
            "from": "Kevin O'Connor <logistics@summitmining.com>",
            "subject": "Repeat Order for Slurry Pump Spares",
            "body": f"Please dispatch 3 units of SKU {pmp_sku} to our processing plant site. Bill against our Net 30 account.\n\nKevin O'Connor\nSummit Mining Operations",
            "customer": "Summit Mining Operations",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.96,
            "requested_date": None,
            "line_items": [
                {"sku": pmp_sku, "product_description": "Slurry Pump", "quantity": 3, "unit": "units"}
            ]
        },
        # 13. Complaint about late delivery
        {
            "id": "email_13",
            "from": "Patricia Wright <purchasing@metrowastewater.gov>",
            "subject": "Severe delay on order ORD-2026-1011",
            "body": "To Customer Operations:\n\nOur order ORD-2026-1011 was promised three days ago. Our technicians are standing idle waiting for the gate valves. If this is not delivered by tomorrow 8 AM, we will cancel the order.\n\nPatricia Wright\nMetro Wastewater Authority",
            "customer": "Metro Wastewater Authority",
            "intent": "complaint",
            "secondary_intents": [],
            "urgency": "critical",
            "confidence": 0.95,
            "requested_date": None,
            "line_items": []
        },
        # 14. Return request
        {
            "id": "email_14",
            "from": "Greg Larson <parts@zenithaero.com>",
            "subject": "Return authorization for unneeded flanges",
            "body": "Hello,\n\nWe have 12 units of 3-inch slip-on flanges from order ORD-2026-1250 that are no longer required due to an engineering change. They are brand new and crated. Please email RMA instructions.\n\nGreg Larson\nZenith Aerospace Ground",
            "customer": "Zenith Aerospace Ground",
            "intent": "return",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.95,
            "requested_date": None,
            "line_items": [
                {"sku": None, "product_description": "3-inch slip-on flanges", "quantity": 12, "unit": "units"}
            ]
        },
        # 15. Multi-intent: Status + Complaint
        {
            "id": "email_15",
            "from": "Alicia Morales <orders@northernheavy.com>",
            "subject": "Tracking ORD-2026-1340 and billing discrepancy",
            "body": "Hi,\n\nCould you look into ORD-2026-1340? The carrier tracking hasn't updated in 4 days. Furthermore, we noticed an overcharge of $240 on the invoice compared to our agreed rate card.\n\nAlicia Morales\nNorthern Heavy Industries",
            "customer": "Northern Heavy Industries",
            "intent": "status",
            "secondary_intents": ["complaint"],
            "urgency": "high",
            "confidence": 0.92,
            "requested_date": None,
            "line_items": []
        },
        # 16. Natural language order
        {
            "id": "email_16",
            "from": "John Miller <purchasing@apexind.com>",
            "subject": "Urgent Pipe Requirement",
            "body": "Desk,\n\nWe need 10 lengths of 4-inch Schedule 40 seamless carbon steel pipe delivered by 2026-11-20. Standard FOB shipping.\n\nJohn Miller\nApex Industrial Corp",
            "customer": "Apex Industrial Corp",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.93,
            "requested_date": "2026-11-20",
            "line_items": [
                {"sku": None, "product_description": "4-inch Schedule 40 seamless carbon steel pipe", "quantity": 10, "unit": "lengths"}
            ]
        },
        # 17. Status question
        {
            "id": "email_17",
            "from": "Sarah Jenkins <ops@vortexenergy.com>",
            "subject": "Where is ORD-2026-1410?",
            "body": "Hi Desk,\n\nJust checking whether ORD-2026-1410 has cleared the dispatch dock yet. Let us know carrier PRO number.\n\nSarah Jenkins\nVortex Energy Systems",
            "customer": "Vortex Energy Systems",
            "intent": "status",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.97,
            "requested_date": None,
            "line_items": []
        },
        # 18. Order with exact SKU
        {
            "id": "email_18",
            "from": "Robert Chen <orders@titanpipe.com>",
            "subject": "PO for Sensors",
            "body": f"Please place an order for 4 units of {sns_sku}. Need delivery by 2026-12-01.\n\nRobert Chen\nTitan Pipeline Solutions",
            "customer": "Titan Pipeline Solutions",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.96,
            "requested_date": "2026-12-01",
            "line_items": [
                {"sku": sns_sku, "product_description": "Sensor / Transmitter", "quantity": 4, "unit": "units"}
            ]
        },
        # 19. Complaint
        {
            "id": "email_19",
            "from": "Marcus Vance <procurement@pinnaclemfg.com>",
            "subject": "Missing items in shipment for ORD-2026-1199",
            "body": "Attention Desk:\n\nThe packing slip for ORD-2026-1199 stated 20 hex bolt sets, but only 10 were inside the crate. Please ship the remaining 10 sets immediately.\n\nMarcus Vance\nPinnacle Manufacturing Ltd",
            "customer": "Pinnacle Manufacturing Ltd",
            "intent": "complaint",
            "secondary_intents": [],
            "urgency": "high",
            "confidence": 0.94,
            "requested_date": None,
            "line_items": []
        },
        # 20. Other (Policy inquiry)
        {
            "id": "email_20",
            "from": "Dave Kowalski <maintenance@cascadepulp.com>",
            "subject": "Hazardous materials documentation request",
            "body": "Hello,\n\nWe need the SDS and hazardous shipping compliance sheets for your industrial cleaning solvents. Please email them when convenient.\n\nDave Kowalski\nCascade Paper & Pulp",
            "customer": "Cascade Paper & Pulp",
            "intent": "other",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.96,
            "requested_date": None,
            "line_items": []
        },
        # 21. Multi-intent: Order + Return
        {
            "id": "email_21",
            "from": "Linda Zhang <estimating@ironcladmech.com>",
            "subject": "Exchange: Return butterfly valve and order ball valve",
            "body": f"Hi Desk,\n\nWe need to return 1 incorrect butterfly valve from ORD-2026-1230. In exchange, please place an immediate order for 1 unit of {vlv_sku}.\n\nLinda Zhang\nIronclad Mechanical",
            "customer": "Ironclad Mechanical",
            "intent": "order",
            "secondary_intents": ["return"],
            "urgency": "medium",
            "confidence": 0.91,
            "requested_date": None,
            "line_items": [
                {"sku": vlv_sku, "product_description": "High-Pressure Ball Valve", "quantity": 1, "unit": "units"}
            ]
        },
        # 22. Status
        {
            "id": "email_22",
            "from": "Tom Bradley <warehouse@redwoodpower.com>",
            "subject": "Status check on pending backorder",
            "body": "Good morning,\n\nDo we have an estimated shipment date for our backordered metering pump on ORD-2026-1055?\n\nTom Bradley\nRedwood Power & Water",
            "customer": "Redwood Power & Water",
            "intent": "status",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.97,
            "requested_date": None,
            "line_items": []
        },
        # 23. Return request
        {
            "id": "email_23",
            "from": "Emily Davis <buyers@greatlakesfab.com>",
            "subject": "RMA request for unopened gaskets",
            "body": "Hello Support,\n\nWe would like to return 5 unopened boxes of spiral wound gaskets under the 2025 return policy (within 45 days). Please provide RMA number.\n\nEmily Davis\nGreat Lakes Fabrication",
            "customer": "Great Lakes Fabrication",
            "intent": "return",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.96,
            "requested_date": None,
            "line_items": [
                {"sku": None, "product_description": "spiral wound gaskets unopened boxes", "quantity": 5, "unit": "boxes"}
            ]
        },
        # 24. Order with natural language description
        {
            "id": "email_24",
            "from": "Carlos Mendez <spares@gulfcoastrefining.com>",
            "subject": "Safety harness purchase",
            "body": "Desk,\n\nPlease process an order for 8 units of full body fall protection harnesses (ANSI Z359.11 compliant) and 12 pairs of cut-resistant gloves. Need by 2026-11-28.\n\nCarlos Mendez\nGulf Coast Refining Inc",
            "customer": "Gulf Coast Refining Inc",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "medium",
            "confidence": 0.92,
            "requested_date": "2026-11-28",
            "line_items": [
                {"sku": None, "product_description": "full body fall protection harnesses ANSI Z359.11", "quantity": 8, "unit": "units"},
                {"sku": None, "product_description": "cut-resistant gloves", "quantity": 12, "unit": "pairs"}
            ]
        },
        # 25. Complaint
        {
            "id": "email_25",
            "from": "Fiona Gallagher <supplies@highlandmarine.com>",
            "subject": "Incorrect pressure rating delivered on ORD-2026-1380",
            "body": "Urgent attention:\n\nWe ordered Class 300 flanges, but the crates delivered today contain Class 150 stampings. This is a severe safety hazard for marine fuel lines. Contact me immediately.\n\nFiona Gallagher\nHighland Marine Services",
            "customer": "Highland Marine Services",
            "intent": "complaint",
            "secondary_intents": [],
            "urgency": "critical",
            "confidence": 0.95,
            "requested_date": None,
            "line_items": []
        },
        # 26. Order with SKU
        {
            "id": "email_26",
            "from": "Kevin O'Connor <logistics@summitmining.com>",
            "subject": "Urgent re-order of pipe fittings",
            "body": f"Please rush 25 units of SKU {flg_sku} to Summit Mine site #2. We need delivery no later than 2026-11-10.\n\nKevin O'Connor\nSummit Mining Operations",
            "customer": "Summit Mining Operations",
            "intent": "order",
            "secondary_intents": [],
            "urgency": "high",
            "confidence": 0.95,
            "requested_date": "2026-11-10",
            "line_items": [
                {"sku": flg_sku, "product_description": "Pipe Flange / Fitting", "quantity": 25, "unit": "units"}
            ]
        },
        # 27. Status question
        {
            "id": "email_27",
            "from": "Patricia Wright <purchasing@metrowastewater.gov>",
            "subject": "Check order ORD-2026-1490 status",
            "body": "Hello Desk,\n\nCan you confirm if order ORD-2026-1490 for the diaphragm metering pump has shipped yet?\n\nPatricia Wright\nMetro Wastewater Authority",
            "customer": "Metro Wastewater Authority",
            "intent": "status",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.97,
            "requested_date": None,
            "line_items": []
        },
        # 28. Multi-intent: Order + Status
        {
            "id": "email_28",
            "from": "Greg Larson <parts@zenithaero.com>",
            "subject": "Thermometer purchase and status on ORD-2026-1310",
            "body": "Desk,\n\nFirst, please enter an order for 6 units of 3-inch dial bimetal industrial thermometers (0-300 deg F). Deliver by 2026-12-05.\nAlso, what is the carrier tracking for ORD-2026-1310?\n\nGreg Larson\nZenith Aerospace Ground",
            "customer": "Zenith Aerospace Ground",
            "intent": "order",
            "secondary_intents": ["status"],
            "urgency": "medium",
            "confidence": 0.92,
            "requested_date": "2026-12-05",
            "line_items": [
                {"sku": None, "product_description": "3-inch dial bimetal industrial thermometers (0-300 deg F)", "quantity": 6, "unit": "units"}
            ]
        },
        # 29. Complaint
        {
            "id": "email_29",
            "from": "Alicia Morales <orders@northernheavy.com>",
            "subject": "Defective level transmitter received",
            "body": "Dear Desk,\n\nThe ultrasonic level transmitter from ORD-2026-1290 has an internal circuit fault and fails loop calibration. We require a technician contact or replacement unit.\n\nAlicia Morales\nNorthern Heavy Industries",
            "customer": "Northern Heavy Industries",
            "intent": "complaint",
            "secondary_intents": [],
            "urgency": "high",
            "confidence": 0.94,
            "requested_date": None,
            "line_items": []
        },
        # 30. Other intent
        {
            "id": "email_30",
            "from": "John Miller <purchasing@apexind.com>",
            "subject": "Holiday warehouse schedule and dispatch cutoffs",
            "body": "Hello Desk,\n\nCould you send over the upcoming holiday closure schedule and final freight dispatch cutoff dates for December?\n\nJohn Miller\nApex Industrial Corp",
            "customer": "Apex Industrial Corp",
            "intent": "other",
            "secondary_intents": [],
            "urgency": "low",
            "confidence": 0.96,
            "requested_date": None,
            "line_items": []
        }
    ]

    # Write each email text file
    for email in emails_data:
        email_file = EMAILS_DIR / f"{email['id']}.txt"
        with open(email_file, "w", encoding="utf-8") as f:
            f.write(f"From: {email['from']}\nSubject: {email['subject']}\n\n{email['body']}\n")

    # Write ground truth JSON for evaluation
    gt_file = EMAILS_DIR / "ground_truth.json"
    with open(gt_file, "w", encoding="utf-8") as f:
        json.dump(emails_data, f, indent=2)

    print(f"Generated {len(emails_data)} customer email text files and {gt_file}")


def main():
    rng = random.Random(42)
    print("Generating seed data for Meridian Supply Co. Desk...")
    catalog = generate_catalog(rng)
    generate_orders_db(catalog, rng)
    generate_policies()
    generate_emails_and_ground_truth(catalog)
    print("Seed data generation complete!")


if __name__ == "__main__":
    main()

