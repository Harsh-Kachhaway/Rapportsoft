"""Seeded, zero-leakage Commercial Contract / SaaS SLA dataset generator.

Creates:
  - data/train.jsonl         : Paired extraction + grounded QA examples (short/medium)
  - data/val.jsonl           : Validation examples (distinct entities & templates)
  - data/test_short.jsonl    : Held-out short contracts (700-1,300 tokens)
  - data/test_extended.jsonl : Held-out extended contracts (2,300-3,700 tokens)
  - data/test_needle.jsonl   : Needle-in-a-haystack suite (10%/50%/90% depth x 1K/2K/3K/3.8K tokens)
  - data/samples/*.txt       : Sample contracts for instant Testing UI demos (short, extended, overflow)
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from schemas import ContractExtraction, get_extraction_schema_prompt

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "samples"

# --- Disjoint entity pools (zero overlap across train / val / test) ---

TRAIN_VENDORS = [
    "Northstar Cloud Systems Inc.", "Cobalt DataWorks LLC", "Meridian Compute Corp.",
    "Redwood SaaS Technologies Ltd.", "Granite Platform Solutions Inc.", "Helios Analytics GmbH",
    "Cascade Infrastructure Corp.", "VertexFlow Software Inc.", "Banyan Digital Services Pte. Ltd.",
    "Kestrel Telemetry Inc.", "Cinder Security Labs LLC", "Pinecone Enterprise Cloud Corp.",
    "Saffron AI Platforms Ltd.", "Harborline Hosting Inc.", "Ironbridge Software Systems LLC",
    "Silverleaf Data Services Corp.", "Monarch Workflow Inc.", "BeaconStack Technologies Ltd.",
]
VAL_VENDORS = [
    "Alderwood Cloud Corp.", "QuarryNet Systems Inc.", "Veridian Ops LLC", "Clearwater SaaS Ltd.",
]
TEST_VENDORS = [
    "Solstice Enterprise Systems Inc.", "Driftwood Analytics LLC", "Obsidian Hosting Corp.",
    "Tamarack Digital Platforms Ltd.", "Bluejay Compute Services Inc.", "Kodiak Security Systems LLC",
    "Opaline Cloud Technologies Corp.", "Copperline SaaS Solutions Inc.",
]

TRAIN_CUSTOMERS = [
    "Evergreen Retail Group Inc.", "Pacific Logistics Holdings LLC", "Summit Healthcare Partners",
    "Maple Leaf Manufacturing Corp.", "Crescent Financial Services Ltd.", "Horizon Media Networks Inc.",
    "Riverbend Foods Company", "Atlas Energy Corporation", "Crown Automotive Group LLC",
    "Lakeside Insurance Co.", "Broadstreet Pharma Inc.", "Beacon Education Trust",
    "Midtown Hospitality Group LLC", "Valley Biotech Labs Inc.", "Oakridge Telecom Corp.",
    "Sterling Aerospace Holdings", "Seaside Apparel Co.", "Heartland Agricultural Group",
]
VAL_CUSTOMERS = [
    "Briarwood Logistics Inc.", "Northgate Financial Corp.", "Windmill Energy Partners", "Crestview Health LLC",
]
TEST_CUSTOMERS = [
    "Falcon Manufacturing Group Inc.", "Harborview Insurance Holdings", "Marigold Retail Enterprises",
    "Sandstone Telecom Corp.", "Silverbrook Healthcare Partners", "Timberline Energy LLC",
    "Cornerstone Pharma Group Inc.", "Redbridge Financial Services Ltd.",
]

TITLES_TRAIN = [
    "Master SaaS Services Agreement",
    "Enterprise Cloud Subscription Agreement",
    "Commercial Software-as-a-Service Agreement",
]
TITLES_TEST = [
    "Master Subscription and Service Level Agreement",
    "Enterprise Platform Services Agreement",
    "Cloud Software Hosting and Support Agreement",
]

JURISDICTIONS_TRAIN = [
    "State of Delaware", "State of New York", "State of California",
    "England and Wales", "State of Texas", "Province of Ontario",
]
JURISDICTIONS_TEST = [
    "State of Massachusetts", "Commonwealth of Virginia", "State of Illinois",
    "Republic of Singapore", "State of Washington",
]

LIABILITY_CAPS_TRAIN = [
    ("12 months of fees paid", "twelve (12) months of fees actually paid or payable prior to the claim"),
    ("6 months of fees paid", "six (6) months of subscription fees paid preceding the event giving rise to liability"),
    ("2x annual contract value", "two times (2x) the total annual contract value for the then-current term"),
    ("$500,000 fixed cap", "an aggregate maximum of $500,000 USD across all claims"),
    ("100% of prior 12 months fees", "one hundred percent (100%) of the fees paid during the twelve (12) months immediately preceding the claim"),
]
LIABILITY_CAPS_TEST = [
    ("18 months of fees paid", "eighteen (18) months of aggregate fees paid prior to the first claim"),
    ("$1,200,000 fixed cap", "a cumulative ceiling not to exceed $1,200,000 USD for all causes of action"),
    ("3x quarterly subscription fees", "three times (3x) the fees invoiced during the preceding calendar quarter"),
    ("24 months of fees paid", "the total amounts received by Vendor in the twenty-four (24) months prior to the dispute"),
]

PENALTY_POOL = [
    ("10% monthly credit if uptime < 99.5%", "a 10% service credit on monthly fees if uptime drops below 99.5%"),
    ("25% monthly credit if uptime < 99.0%", "a 25% service credit on the affected monthly fee if uptime falls below 99.0%"),
    ("1.5% monthly late payment interest", "late payment interest of 1.5% per month on undisputed overdue balances"),
    ("2% monthly late fee after 15 days grace", "a late fee of 2.0% per month applied after a 15-day grace period"),
    ("15% credit for Sev-1 SLA breach", "a 15% invoice credit for each Severity-1 outage exceeding two (2) consecutive hours"),
    ("$5,000 per missed regulatory deadline", "liquidated damages of $5,000 USD per missed regulatory reporting milestone"),
    ("5% credit for uptime 99.5%-99.89%", "a 5% monthly service credit when monthly availability measures between 99.5% and 99.89%"),
]

RISK_POOL = [
    ("Unilateral pricing increase up to 8% at renewal", "Vendor may increase renewal subscription fees by up to 8% upon written notice without Customer consent"),
    ("Broad IP assignment for feedback", "Customer grants Vendor a perpetual, irrevocable license to commercialize all product feedback and derived analytics"),
    ("No termination for convenience", "Customer has no right to terminate this Agreement for convenience during the initial term"),
    ("Auto-renewal with short opt-out window", "Failure to submit written non-renewal notice strictly prior to the deadline locks Customer into a full renewal cycle"),
    ("Unilateral subprocessor changes", "Vendor may engage new subprocessors with only 10 business days of email notice"),
    ("Data deletion delayed up to 90 days", "Backups containing Customer Data may persist for up to ninety (90) days following contract termination"),
    ("One-sided indemnification carve-out", "Vendor disclaims indemnification for claims arising from Customer-supplied configurations or third-party APIs"),
    ("Exclusive venue favors Vendor", "Any litigation must be brought exclusively in the courts located in Vendor's home jurisdiction"),
]

# Boilerplate paragraphs (~90-130 words each) used to vary length realistically.
# Split cleanly so train and test use disjoint boilerplate clauses.
TRAIN_BOILERPLATE = [
    ("Definitions and Interpretation",
     "Capitalized terms not otherwise defined in the Order Form shall carry the meanings assigned in this Section. "
     "'Authorized User' denotes an employee, contractor, or agent of Customer provisioned with unique credentials to access "
     "the Subscription Service solely for internal business operations. 'Customer Data' encompasses all electronic records, "
     "files, transaction logs, and configuration metadata uploaded or transmitted by Authorized Users into the platform. "
     "'Documentation' means the publicly maintained user manuals, API specifications, and security whitepapers published by "
     "Vendor from time to time. Headings are inserted solely for convenience and shall not affect the legal construction of "
     "any provision, and references to 'including' shall be construed as 'including without limitation.'"),
    ("Acceptable Use Restrictions",
     "Customer shall not, and shall not permit any Authorized User or third party to: (a) reverse engineer, decompile, "
     "disassemble, or attempt to extract source code or underlying model weights from the Subscription Service; (b) copy, "
     "modify, frame, or create derivative works based on the platform or Documentation; (c) sublicense, resell, lease, or "
     "provide service-bureau access to unaffiliated third parties; (d) transmit malicious code, ransomware, or unauthorized "
     "automated scraping traffic; or (e) utilize the platform in violation of export control statutes, sanctions lists, or "
     "applicable privacy laws. Vendor may temporarily suspend compromised accounts after providing prompt notice whenever "
     "commercially practicable to prevent ongoing harm to shared infrastructure."),
    ("Confidentiality Obligations",
     "Each receiving party shall protect Confidential Information disclosed by the other party using at least the same "
     "degree of care it employs for its own proprietary materials of similar sensitivity, and never less than reasonable care. "
     "Confidential Information excludes information that is or becomes publicly available through no breach of this Agreement, "
     "was rightfully possessed prior to disclosure without restriction, is independently developed without reference to the "
     "disclosing party's materials, or is lawfully obtained from a third party free of confidentiality duties. Compelled "
     "disclosures pursuant to subpoena or regulatory order require prompt advance notice, where legally permissible, so the "
     "disclosing party may seek protective relief at its own expense."),
    ("Intellectual Property Ownership",
     "As between the parties, Vendor retains all right, title, and interest—including patents, copyrights, trademarks, and "
     "trade secrets—in and to the Subscription Service, platform architecture, software updates, templates, and Documentation. "
     "Customer retains exclusive ownership of all Customer Data, generated reports, and business outputs stored within its "
     "tenant environment. Vendor is granted a limited, non-exclusive, revocable license during the Term strictly to host, "
     "process, transmit, and back up Customer Data solely as necessary to deliver and support the Subscription Service in "
     "accordance with this Agreement and any executed Data Processing Addendum."),
    ("Audit and Compliance Records",
     "Vendor shall maintain SOC 2 Type II and ISO/IEC 27001 certifications or substantially equivalent independent third-party "
     "audit reports throughout the Term. Upon written request made no more than once per twelve-month period and subject to "
     "confidentiality obligations, Vendor will furnish executive summaries of its most recent audit reports and penetration "
     "testing attestations. If those materials fail to resolve a reasonable, documented compliance concern arising from a "
     "security incident or regulatory inquiry, Customer may conduct a targeted remote review during normal business hours "
     "upon thirty (30) days advance notice at Customer's sole expense."),
    ("Force Majeure and Business Continuity",
     "Neither party shall be liable for failure or delay in performing obligations (other than payment obligations) caused by "
     "events beyond its reasonable control, including natural disasters, utility grid failures, acts of war or terrorism, "
     "widespread telecommunications outages, labor strikes, or governmental embargoes. The affected party must promptly notify "
     "the other party in writing and deploy commercially reasonable disaster recovery procedures. Vendor maintains geographically "
     "redundant cloud availability zones with documented recovery point objectives and conducts annual failover exercises "
     "across primary and secondary production regions."),
]

TEST_BOILERPLATE = [
    ("Scope of Subscription License",
     "Subject to timely remittance of applicable Order Form fees and ongoing compliance with this contract, Vendor extends "
     "to Customer a non-exclusive, non-transferable, worldwide right during the Subscription Term to permit named seats to "
     "access the hosted software environment solely for internal enterprise workflows. Usage metrics are metered monthly "
     "against contracted capacity tiers including API request throughput, active tenant environments, and encrypted object "
     "storage allocations. Overage consumption exceeding contracted baselines by more than ten percent (10%) will be billed "
     "at the pro-rata list rate specified on the active Order Form unless upgraded via mutual written amendment prior to the "
     "next billing cycle."),
    ("Data Portability and Transition Assistance",
     "Upon expiration or effective termination of this Agreement for any reason, Vendor shall maintain read-only administrative "
     "access for thirty (30) calendar days enabling Customer to export all structured records in open, machine-readable formats "
     "including JSON, CSV, and Parquet archives. Extended migration engineering assistance exceeding twenty (20) consulting hours "
     "shall be quoted separately under a mutually signed Statement of Work at Vendor's standard time-and-materials rates. "
     "Following the export window, Vendor will initiate cryptographic erasure of active production tenant volumes and issue a "
     "signed certificate of destruction upon written request from Customer's privacy officer."),
    ("Insurance Coverage Requirements",
     "Throughout the Term and for one (1) year thereafter, Vendor agrees to maintain commercial general liability insurance "
     "with minimum limits of $2,000,000 per occurrence, technology errors and omissions plus cyber liability coverage of at "
     "least $5,000,000 in the aggregate, and statutory workers' compensation insurance as mandated by applicable law. All "
     "policies shall be underwritten by insurers rated A- or higher by A.M. Best. Upon Customer's annual request, Vendor shall "
     "deliver updated certificates of insurance evidencing continuous active coverage without material reduction in limits or "
     "deductibles during the contract period."),
    ("Subcontracting and Third-Party Integrations",
     "Customer acknowledges that optional third-party connectors, identity providers, and payment gateways invoked through "
     "the platform are governed solely by Customer's separate agreements with those external vendors. Vendor remains fully "
     "responsible for the acts and omissions of authorized infrastructure subprocessors performing core hosting functions to "
     "the same extent as if performed directly by Vendor personnel. An updated register of approved subprocessors identifying "
     "service categories and hosting jurisdictions will be maintained continuously at Vendor's public trust portal."),
    ("Publicity and Export Compliance",
     "Neither party shall issue press releases, publish case studies, or display the other party's trademarks in external "
     "marketing collateral without obtaining prior written authorization, which may be revoked upon reasonable notice. Both "
     "parties represent that neither they nor their controlling beneficial owners appear on any restricted-party sanctions list "
     "maintained by the United States, European Union, United Kingdom, or United Nations. Customer shall not export, re-export, "
     "or access the hosted platform from embargoed jurisdictions or for prohibited military, nuclear, or surveillance end uses."),
    ("Notices, Assignment, and Severability",
     "All formal legal notices under this Agreement must be delivered in writing via nationally recognized overnight courier "
     "or verified electronic mail to the legal department addresses designated in the Order Form. Neither party may assign "
     "this Agreement without the other's prior written consent, except to an affiliate or successor in connection with a merger, "
     "reorganization, or sale of substantially all assets. If a court of competent jurisdiction declares any clause unenforceable, "
     "that clause shall be modified to the minimum extent required to preserve its commercial intent, and the remainder of the "
     "Agreement shall continue in full force and effect. Failure to enforce any right shall not constitute a continuing waiver."),
    ("Support Tiers and Escalation Matrix",
     "Standard technical support operates 24x7x365 for Severity-1 production-down incidents with an initial engineering "
     "acknowledgment target of fifteen (15) minutes, and business-hours coverage for Severity-2 degraded functionality and "
     "Severity-3 general configuration inquiries. Dedicated customer success engineers conduct quarterly operational reviews "
     "examining incident trends, feature adoption metrics, API latency histograms, and upcoming platform deprecation schedules. "
     "Major version releases introducing breaking API changes require at least ninety (90) days of advance developer notices "
     "alongside automated migration tooling."),
    ("Environmental and Accessibility Commitments",
     "Vendor affirms that primary cloud data center partners operate under published carbon-neutrality roadmaps and procure "
     "renewable energy matching at least eighty percent (80%) of regional compute load. User-facing web consoles are engineered "
     "against Web Content Accessibility Guidelines (WCAG) 2.1 Level AA standards, with annual Voluntary Product Accessibility "
     "Templates (VPAT) published for enterprise procurement review. Accessibility defects categorized as blocking core keyboard "
     "navigation are prioritized within standard security and reliability remediation sprints."),
]

# Needle facts for RoPE context-length degradation evaluation
NEEDLE_TEMPLATES = [
    ("project_code", "Internal Deployment Codename", "Under the special engineering addendum, the designated deployment codename is {val}.", "What is the designated deployment codename mentioned in the special engineering addendum?"),
    ("escrow_agent", "Source Code Escrow Agent", "Pursuant to the continuity schedule, source code deposits are held exclusively by {val}.", "Who is the source code escrow agent named in the continuity schedule?"),
    ("dpo_email", "Data Protection Officer Contact", "All privacy escalation notices must be copied directly to the Data Protection Officer at {val}.", "What email address should privacy escalation notices be copied to?"),
    ("audit_cap", "Annual Audit Reimbursement Cap", "Customer's reimbursement obligation for extra onsite audits is capped strictly at {val}.", "What is the strict reimbursement cap for extra onsite audits?"),
]

NEEDLE_VALUES = {
    "project_code": ["ORION-742", "FALCON-918", "COBALT-305", "DELTA-629", "LYRA-554", "KESTREL-881"],
    "escrow_agent": ["IronVault Escrow LLP", "Meridian Custody Trust", "SafeKeep Depository Corp.", "Granite Vault Partners"],
    "dpo_email": ["dpo-escalations@solstice.example", "privacy-desk@copperline.example", "compliance@tamarack.example", "gdpr-office@opaline.example"],
    "audit_cap": ["$14,500 USD", "$22,000 USD", "$9,750 USD", "$18,200 USD"],
}


def approx_tokens(text: str) -> int:
    """Fast heuristic (~3.8 chars/token for legal prose)."""
    return max(1, int(len(text) / 3.8))


def _random_date(rng: random.Random) -> str:
    start = date(2023, 1, 1)
    d = start + timedelta(days=rng.randint(0, 1400))
    return d.isoformat()


def _format_long_date(iso_str: str, rng: random.Random) -> str:
    d = date.fromisoformat(iso_str)
    if rng.random() < 0.5:
        return d.strftime("%B %d, %Y")
    return iso_str


def build_contract(rng: random.Random, split: str, target_tokens: int) -> dict[str, Any]:
    """Construct a contract document with Beginning/Middle/End facts + ground-truth schema."""
    if split == "train":
        vendor = rng.choice(TRAIN_VENDORS)
        customer = rng.choice(TRAIN_CUSTOMERS)
        title = rng.choice(TITLES_TRAIN)
        law = rng.choice(JURISDICTIONS_TRAIN)
        cap_label, cap_prose = rng.choice(LIABILITY_CAPS_TRAIN)
        bp_pool = TRAIN_BOILERPLATE
    elif split == "val":
        vendor = rng.choice(VAL_VENDORS)
        customer = rng.choice(VAL_CUSTOMERS)
        title = rng.choice(TITLES_TRAIN)
        law = rng.choice(JURISDICTIONS_TRAIN)
        cap_label, cap_prose = rng.choice(LIABILITY_CAPS_TRAIN)
        bp_pool = TRAIN_BOILERPLATE
    else:
        vendor = rng.choice(TEST_VENDORS)
        customer = rng.choice(TEST_CUSTOMERS)
        title = rng.choice(TITLES_TEST)
        law = rng.choice(JURISDICTIONS_TEST)
        cap_label, cap_prose = rng.choice(LIABILITY_CAPS_TEST)
        bp_pool = TEST_BOILERPLATE

    effective_date = _random_date(rng)
    eff_prose = _format_long_date(effective_date, rng)
    initial_term = rng.choice([12, 24, 36, 48])
    payment_days = rng.choice([15, 30, 45, 60])
    uptime = rng.choice([99.5, 99.9, 99.95, 99.99])
    breach_hours = rng.choice([12, 24, 36, 48, 72])
    auto_renewal = rng.choice([True, False])
    term_notice = rng.choice([30, 45, 60, 90])

    chosen_penalties = rng.sample(PENALTY_POOL, k=2)
    chosen_risks = rng.sample(RISK_POOL, k=2)

    renewal_prose = (
        "Following the Initial Term, this Agreement shall automatically renew for successive twelve (12)-month renewal terms "
        "unless either party provides timely written notice of non-renewal."
        if auto_renewal
        else "This Agreement shall NOT automatically renew upon expiration of the Initial Term; any extension requires a mutually executed written renewal order."
    )

    # Distinct wording templates between train/val and test for generalization
    if split in ("train", "val"):
        begin_block = (
            f"{title.upper()}\n\n"
            f"1. Parties and Effective Date.\n"
            f"This {title} (\"Agreement\") is entered into as of {eff_prose} (the \"Effective Date\") "
            f"by and between {vendor} (\"Vendor\") and {customer} (\"Customer\").\n\n"
            f"2. Term and Payment Terms.\n"
            f"The initial subscription term is {initial_term} months commencing on the Effective Date. "
            f"All undisputed invoices issued by Vendor are due and payable within {payment_days} days (Net {payment_days}) "
            f"of the invoice date in U.S. dollars."
        )
        middle_block = (
            f"Service Level Agreement and Security Notice.\n"
            f"Vendor commits to maintaining a minimum monthly uptime availability of {uptime}% across the production platform, "
            f"excluding scheduled maintenance announced at least 48 hours in advance. "
            f"In the event of a confirmed security incident or unauthorized access affecting Customer Data, Vendor shall notify "
            f"Customer in writing within {breach_hours} hours of confirmation. "
            f"{renewal_prose} "
            f"Applicable service credits and financial penalties include: {chosen_penalties[0][1]}; and {chosen_penalties[1][1]}."
        )
        end_block = (
            f"Termination, Liability, and Governing Law.\n"
            f"Either party may decline renewal or terminate for material breach (or as otherwise specified) upon providing "
            f"at least {term_notice} days' prior written notice. "
            f"Except for excluded claims such as willful misconduct, each party's aggregate cumulative liability under this "
            f"Agreement shall not exceed {cap_prose}. "
            f"This Agreement shall be governed by and construed exclusively in accordance with the laws of the {law}, "
            f"without regard to conflict-of-laws principles.\n"
            f"Commercial Risk Notes: (1) {chosen_risks[0][1]}. (2) {chosen_risks[1][1]}."
        )
    else:
        begin_block = (
            f"=== {title} ===\n\n"
            f"Article I — Contracting Entities & Commencement.\n"
            f"Effective {eff_prose}, this {title} binds {vendor}, acting as service provider (\"Vendor\"), "
            f"and {customer}, acting as subscribing enterprise (\"Customer\").\n\n"
            f"Article II — Commercial Duration & Billing.\n"
            f"The committed initial term runs for {initial_term} consecutive months from the Effective Date. "
            f"Customer shall settle all valid invoices within Net {payment_days} calendar days from receipt."
        )
        middle_block = (
            f"Article — Availability Commitment, Breach Reporting & Remedies.\n"
            f"Production services are warranted at {uptime}% monthly uptime measured continuously from external synthetic probes. "
            f"Should a confirmed data breach compromise Customer Data, Vendor must deliver formal incident notification "
            f"within no more than {breach_hours} hours. "
            f"Renewal Mechanism: {renewal_prose} "
            f"Financial Remedies & Penalties: Customer is entitled to or subject to {chosen_penalties[0][1]}, as well as {chosen_penalties[1][1]}."
        )
        end_block = (
            f"Article — Exit Notice, Liability Ceiling & Legal Forum.\n"
            f"Advance written notice of {term_notice} days is strictly required to prevent renewal or exercise permitted termination. "
            f"Maximum aggregate liability of either party arising under or relating to this contract is capped at {cap_prose}. "
            f"Legal disputes shall be interpreted under the substantive laws of the {law}.\n"
            f"Schedule of Special Conditions: First, {chosen_risks[0][1]}. Second, {chosen_risks[1][1]}."
        )

    # Assemble boilerplate filler around middle_block to hit target_tokens
    section_num = 3
    pre_sections: list[str] = []
    post_sections: list[str] = []
    current_tokens = approx_tokens(begin_block) + approx_tokens(middle_block) + approx_tokens(end_block)

    pool_idx = rng.randint(0, len(bp_pool) - 1)
    toggle = True
    while current_tokens < target_tokens:
        heading, body = bp_pool[pool_idx % len(bp_pool)]
        pool_idx += 1
        chunk = f"Section {section_num}. {heading}.\n{body}"
        section_num += 1
        if toggle:
            pre_sections.append(chunk)
        else:
            post_sections.append(chunk)
        toggle = not toggle
        current_tokens += approx_tokens(chunk) + 2

    parts = [begin_block] + pre_sections + [middle_block] + post_sections + [end_block]
    full_text = "\n\n".join(parts)

    extraction = ContractExtraction(
        agreement_title=title,
        vendor_name=vendor,
        customer_name=customer,
        effective_date=effective_date,
        initial_term_months=initial_term,
        payment_terms_days=payment_days,
        sla_uptime_percent=uptime,
        data_breach_notice_hours=breach_hours,
        auto_renewal=auto_renewal,
        governing_law=law,
        liability_cap=cap_label,
        termination_notice_days=term_notice,
        key_penalties=[chosen_penalties[0][0], chosen_penalties[1][0]],
        notable_risks=[chosen_risks[0][0], chosen_risks[1][0]],
    )

    qa_pairs = [
        {
            "position": "beginning",
            "question": "Who is the vendor and what is the effective date of this agreement?",
            "answer": f"The vendor is {vendor} and the effective date is {effective_date}.",
            "expected_keywords": [vendor, effective_date],
        },
        {
            "position": "beginning",
            "question": "What are the initial contract term and payment terms?",
            "answer": f"The initial term is {initial_term} months with Net {payment_days} day payment terms.",
            "expected_keywords": [f"{initial_term}", f"{payment_days}"],
        },
        {
            "position": "middle",
            "question": "What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?",
            "answer": f"The guaranteed monthly SLA uptime is {uptime}%, and confirmed data breaches must be reported within {breach_hours} hours.",
            "expected_keywords": [f"{uptime}%", f"{breach_hours}"],
        },
        {
            "position": "middle",
            "question": "Does the agreement automatically renew?",
            "answer": f"{'Yes' if auto_renewal else 'No'}, the agreement {'automatically renews for 12-month terms unless notice is given' if auto_renewal else 'does not automatically renew'}.",
            "expected_keywords": ["yes" if auto_renewal else "no", "renew"],
        },
        {
            "position": "end",
            "question": "What is the governing law and advance termination notice period?",
            "answer": f"The agreement is governed by the {law} and requires {term_notice} days' prior written notice.",
            "expected_keywords": [law, f"{term_notice}"],
        },
        {
            "position": "end",
            "question": "What is the limitation of liability cap?",
            "answer": f"The limitation of liability cap is {cap_label}.",
            "expected_keywords": [cap_label.split()[0], cap_label.split()[-1]],
        },
    ]

    return {
        "document": full_text,
        "approx_tokens": approx_tokens(full_text),
        "extraction": extraction.model_dump(),
        "qa_pairs": qa_pairs,
    }


def build_extraction_prompt(document: str) -> str:
    return (
        "Extract the structured fields from the commercial contract below and return ONLY valid JSON "
        "matching this exact schema:\n"
        f"{get_extraction_schema_prompt()}\n\n"
        f"CONTRACT:\n{document}"
    )


def build_qa_prompt(document: str, question: str) -> str:
    return (
        "Answer the question using ONLY facts stated in the contract below. "
        "Be concise, exact, and cite specific numbers/dates/jurisdictions.\n\n"
        f"CONTRACT:\n{document}\n\n"
        f"QUESTION: {question}"
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_needle_suite(rng: random.Random) -> list[dict[str, Any]]:
    """Generate needle-in-a-haystack examples across lengths and B/M/E positions."""
    rows: list[dict[str, Any]] = []
    lengths = [1024, 2048, 3072, 3840]
    depths = [("beginning", 0.10), ("middle", 0.50), ("end", 0.90)]
    case_id = 0

    for target_len in lengths:
        for pos_label, depth in depths:
            for key, label, clause_tpl, question in NEEDLE_TEMPLATES[:2]:
                val = rng.choice(NEEDLE_VALUES[key])
                # Build filler sections matching TEST_BOILERPLATE
                filler_sections: list[str] = []
                cur = 0
                idx = rng.randint(0, len(TEST_BOILERPLATE) - 1)
                sec = 1
                while cur < target_len - 180:
                    h, b = TEST_BOILERPLATE[idx % len(TEST_BOILERPLATE)]
                    idx += 1
                    chunk = f"Section {sec}. {h}.\n{b}"
                    sec += 1
                    filler_sections.append(chunk)
                    cur += approx_tokens(chunk) + 2

                needle = f"Special Addendum — {label}.\n{clause_tpl.format(val=val)}"
                insert_at = max(0, min(len(filler_sections), int(len(filler_sections) * depth)))
                filler_sections.insert(insert_at, needle)
                doc = "\n\n".join(filler_sections)

                rows.append({
                    "id": f"needle_{case_id:03d}",
                    "task": "needle_qa",
                    "target_tokens": target_len,
                    "approx_tokens": approx_tokens(doc),
                    "position": pos_label,
                    "depth": depth,
                    "needle_key": key,
                    "expected_value": val,
                    "question": question,
                    "document": doc,
                })
                case_id += 1
    return rows


def main() -> None:
    rng = random.Random(42)

    # 1. Training set (kept compact ~500-950 tokens for fast FP16 LoRA training on 4 GB VRAM)
    train_rows: list[dict[str, Any]] = []
    for i in range(140):
        c = build_contract(rng, split="train", target_tokens=rng.randint(380, 680))
        train_rows.append({
            "id": f"train_ext_{i:03d}",
            "task": "extract",
            "system": "You are a precise legal contract extraction assistant. Output strictly valid JSON with no extra text.",
            "user": build_extraction_prompt(c["document"]),
            "assistant": json.dumps(c["extraction"], ensure_ascii=False),
            "approx_tokens": c["approx_tokens"],
        })
    for i in range(100):
        c = build_contract(rng, split="train", target_tokens=rng.randint(400, 750))
        qa = rng.choice(c["qa_pairs"])
        train_rows.append({
            "id": f"train_qa_{i:03d}",
            "task": "qa",
            "system": "You are a precise legal contract QA assistant. Answer concisely using only facts from the contract.",
            "user": build_qa_prompt(c["document"], qa["question"]),
            "assistant": qa["answer"],
            "position": qa["position"],
            "approx_tokens": c["approx_tokens"],
        })
    rng.shuffle(train_rows)

    # 2. Validation set (disjoint entities)
    val_rows: list[dict[str, Any]] = []
    for i in range(24):
        c = build_contract(rng, split="val", target_tokens=rng.randint(420, 760))
        val_rows.append({
            "id": f"val_ext_{i:03d}",
            "task": "extract",
            "system": "You are a precise legal contract extraction assistant. Output strictly valid JSON with no extra text.",
            "user": build_extraction_prompt(c["document"]),
            "assistant": json.dumps(c["extraction"], ensure_ascii=False),
            "approx_tokens": c["approx_tokens"],
        })
    for i in range(16):
        c = build_contract(rng, split="val", target_tokens=rng.randint(420, 760))
        qa = rng.choice(c["qa_pairs"])
        val_rows.append({
            "id": f"val_qa_{i:03d}",
            "task": "qa",
            "system": "You are a precise legal contract QA assistant. Answer concisely using only facts from the contract.",
            "user": build_qa_prompt(c["document"], qa["question"]),
            "assistant": qa["answer"],
            "position": qa["position"],
            "approx_tokens": c["approx_tokens"],
        })

    # 3. Held-out test_short (800-1,300 tokens)
    test_short: list[dict[str, Any]] = []
    for i in range(12):
        c = build_contract(rng, split="test", target_tokens=rng.randint(850, 1250))
        test_short.append({"id": f"short_ext_{i:02d}", "task": "extract", **c})
    for i in range(12):
        c = build_contract(rng, split="test", target_tokens=rng.randint(850, 1250))
        qa = c["qa_pairs"][i % len(c["qa_pairs"])]
        test_short.append({"id": f"short_qa_{i:02d}", "task": "qa", "document": c["document"], "approx_tokens": c["approx_tokens"], **qa})

    # 4. Held-out test_extended (2,300-3,500 tokens — exceeds TinyLlama native 2,048 context!)
    test_extended: list[dict[str, Any]] = []
    for i in range(12):
        c = build_contract(rng, split="test", target_tokens=rng.randint(2350, 3450))
        test_extended.append({"id": f"ext_ext_{i:02d}", "task": "extract", **c})
    for i in range(12):
        c = build_contract(rng, split="test", target_tokens=rng.randint(2350, 3450))
        qa = c["qa_pairs"][i % len(c["qa_pairs"])]
        test_extended.append({"id": f"ext_qa_{i:02d}", "task": "qa", "document": c["document"], "approx_tokens": c["approx_tokens"], **qa})

    # 5. Needle-in-a-haystack suite
    test_needle = generate_needle_suite(rng)

    write_jsonl(ROOT / "train.jsonl", train_rows)
    write_jsonl(ROOT / "val.jsonl", val_rows)
    write_jsonl(ROOT / "test_short.jsonl", test_short)
    write_jsonl(ROOT / "test_extended.jsonl", test_extended)
    write_jsonl(ROOT / "test_needle.jsonl", test_needle)

    # 6. Sample contracts for instant Testing UI demos
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    short_sample = build_contract(rng, split="test", target_tokens=1050)
    ext_sample = build_contract(rng, split="test", target_tokens=3100)
    overflow_sample = build_contract(rng, split="test", target_tokens=5100)

    (SAMPLES_DIR / "sample_short_1k.txt").write_text(short_sample["document"], encoding="utf-8")
    (SAMPLES_DIR / "sample_extended_3k.txt").write_text(ext_sample["document"], encoding="utf-8")
    (SAMPLES_DIR / "sample_overflow_5k.txt").write_text(overflow_sample["document"], encoding="utf-8")
    (SAMPLES_DIR / "samples_meta.json").write_text(
        json.dumps(
            {
                "short": {"filename": "sample_short_1k.txt", "approx_tokens": short_sample["approx_tokens"], "expected": short_sample["extraction"]},
                "extended": {"filename": "sample_extended_3k.txt", "approx_tokens": ext_sample["approx_tokens"], "expected": ext_sample["extraction"]},
                "overflow": {"filename": "sample_overflow_5k.txt", "approx_tokens": overflow_sample["approx_tokens"], "expected": overflow_sample["extraction"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Generated train={len(train_rows)}, val={len(val_rows)}, test_short={len(test_short)}, test_extended={len(test_extended)}, test_needle={len(test_needle)}")
    print(f"Sample tokens: short={short_sample['approx_tokens']}, extended={ext_sample['approx_tokens']}, overflow={overflow_sample['approx_tokens']}")


if __name__ == "__main__":
    main()
