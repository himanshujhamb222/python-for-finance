"""Backend helpers for Module 05: Production AI Finance Workflows (OpenAI Client -> Gemini).

Uses the standard `openai` Python SDK pointed at Google Gemini's OpenAI-compatible
endpoint (including Vision via base64 `image_url`) across 4 live demo tabs:
  1. 5-Line AI Call (OpenAI Client -> Gemini)
  2. Bank Statement Transaction Categorizer (Plaid Enrich / Perfios / Finbox pattern)
  3. Receipt Photo & Screenshot Policy Auditor (Ramp / Brex / Happay vision pattern)
  4. Earnings & Filing Signal Extractor (AlphaSense / Hebbia / Bloomberg AI pattern)
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RECEIPTS_DIR = Path(__file__).resolve().parent / "data" / "sample_receipts"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
]

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Tab 1 — 5-Line API Intro
# ---------------------------------------------------------------------------
INTRO_TOPIC_SUGGESTIONS = [
    "Compound Interest and SIP",
    "EMI and Loan Tenure",
    "Credit Score (CIBIL)",
    "Inflation and Purchasing Power",
]


def build_intro_prompt(topic: str = "Compound Interest and SIP") -> str:
    return (
        f"Explain {topic} in 3 short bullet points.\n"
        "Keep every line under 7 words.\n"
        "Include one rupee example."
    )


def offline_intro_response(topic: str = "Compound Interest and SIP") -> str:
    return (
        f"- **Core idea ({topic}):**\n"
        "  Returns earn extra returns over time.\n"
        "- **Why SIP works:**\n"
        "  Monthly investing removes market timing stress.\n"
        "- **Rupee example:**\n"
        "  Rs 5,000 monthly grows near Rs 11.6L."
    )


# ---------------------------------------------------------------------------
# Tab 2 — Use Case 1: Bank Statement Transaction Categorizer (Perfios / Plaid)
# ---------------------------------------------------------------------------
TRANSACTION_CATEGORIES = [
    "Salary / Income",
    "Loan EMI",
    "Investment / SIP",
    "Rent & Housing",
    "Food & Dining",
    "Utilities & Bills",
    "Travel & Shopping",
    "High-Risk / Gambling",
    "Bank Penalty / Bounce",
    "Other",
]

RISK_FLAGS = [
    "NONE",
    "EMI_BOUNCE",
    "GAMBLING",
    "OVERDUE_RECOVERY",
    "HIGH_CASH",
]

SAMPLE_BANK_CSV_DATASETS: dict[str, str] = {
    "Healthy — Salaried (Priya Sharma)": """\
Date,Description,Credit_INR,Debit_INR,Balance_INR
2026-10-01,NEFT CR-INFOSYS LTD PAYROLL-OCT26,145000,0,397800
2026-10-03,ACH DR-HDFC HOME LOAN EMI-LN8821,0,32000,365800
2026-10-05,NACH DR-ICICI CAR LOAN EMI,0,11500,354300
2026-10-07,UPI/ZERODHA COIN/NIFTY50 SIP,0,25000,329300
2026-10-11,UPI/BIGBASKET/GROCERIES,0,8400,320900
2026-10-15,BILLPAY-AIRTEL FIBER & ELECTRICITY,0,6200,314700
2026-10-21,POS/INDIGO AIRLINES DEL-BOM,0,14200,300500
2026-10-28,UPI/RENT-DLF PHASE 4,0,16000,284500
""",
    "Stressed — EMIs & Bounces (Rohan Verma)": """\
Date,Description,Credit_INR,Debit_INR,Balance_INR
2026-10-02,NEFT INWARD-APEX LOGISTICS SALARY OCT,95000,0,114200
2026-10-05,ACH DR-BAJAJ FINSERV PERSONAL LOAN EMI,0,28000,86200
2026-10-07,SI DR-SBI CREDIT CARD AUTOPAY EMI,0,18500,67700
2026-10-10,NACH DR-AXIS AUTO LOAN EMI,0,16500,51200
2026-10-12,UPI/DREAM11 FANTASY BETTING WALLET,0,12000,39200
2026-10-16,ATM WDL-CASH CONNAUGHT PLACE,0,15000,24200
2026-10-19,ECS RETURN CHG-NACH BOUNCE INSUFF BAL,0,590,23610
2026-10-22,UPI/CARD OVERDUE RECOVERY DEBIT,0,14620,8990
2026-10-27,CHQ/NACH RETURN FEE-INSUFFICIENT FUNDS,0,590,8400
""",
}

SAMPLE_BANK_STATEMENT_CSV = """\
Date,Description,Credit_INR,Debit_INR,Balance_INR
2026-10-01,NEFT CR-TATA CONSULTANCY SALARY OCT26,120000,0,185000
2026-10-03,ACH DR-SBI HOME LOAN EMI,0,28000,157000
2026-10-05,UPI/ZOMATO & SWIGGY FOOD ORDERS,0,6500,150500
2026-10-08,NACH DR-HDFC TWO WHEELER EMI,0,7500,143000
2026-10-12,UPI/GROWW NIFTY50 MUTUAL FUND SIP,0,15000,128000
2026-10-16,BILLPAY-ELECTRICITY & WIFI,0,4800,123200
2026-10-22,UPI/RENT PAYMENT SOUTH DELHI,0,22000,101200
2026-10-28,POS/MYNTRA SHOPPING,0,5200,96000
"""


def _normalize_tx_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names for any uploaded bank CSV."""
    col_map: dict[str, str] = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if "date" in low:
            col_map[col] = "date"
        elif any(k in low for k in ("desc", "narr", "partic", "detail", "remark")):
            col_map[col] = "description"
        elif "credit" in low or low in ("cr", "deposit"):
            col_map[col] = "credit_inr"
        elif "debit" in low or low in ("dr", "withdraw"):
            col_map[col] = "debit_inr"
        elif "bal" in low:
            col_map[col] = "balance_inr"

    out = df.rename(columns=col_map).copy()
    if "description" not in out.columns:
        raise ValueError("CSV needs a Description/Narration column.")
    if "date" not in out.columns:
        out["date"] = ""
    if "credit_inr" not in out.columns:
        out["credit_inr"] = 0.0
    if "debit_inr" not in out.columns:
        out["debit_inr"] = 0.0
    if "balance_inr" not in out.columns:
        out["balance_inr"] = 0.0

    for num_col in ("credit_inr", "debit_inr", "balance_inr"):
        out[num_col] = (
            out[num_col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("Rs", "", regex=False)
            .str.replace("INR", "", regex=False)
            .str.strip()
        )
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce").fillna(0.0)

    out["description"] = out["description"].astype(str).str.strip()
    out = out[out["description"] != ""].reset_index(drop=True)
    return out[["date", "description", "credit_inr", "debit_inr", "balance_inr"]]


def _parse_text_statement_to_df(text: str) -> pd.DataFrame:
    """Parse pipe- or line-formatted PDF/TXT bank statements into transaction rows."""
    rows: list[dict[str, Any]] = []
    date_pat = re.compile(r"^\s*(\d{2,4}[-/][A-Za-z0-9]{2,3}(?:[-/]\d{2,4})?)\s*[|\t ]+(.+)$")
    amt_pat = re.compile(r"([+-]?\d[\d,]*(?:\.\d{1,2})?)")

    for line in text.splitlines():
        m = date_pat.match(line)
        if not m:
            continue
        date_str, rest = m.group(1), m.group(2)
        upper = rest.upper()
        nums = [float(x.replace(",", "")) for x in amt_pat.findall(rest)]
        if not nums:
            continue
        balance = nums[-1] if len(nums) >= 2 else 0.0
        amount = abs(nums[-2]) if len(nums) >= 2 else abs(nums[0])
        is_credit = (" CR " in f" {upper} ") or ("+" in rest) or ("SALARY" in upper) or ("PAYROLL" in upper)
        desc = rest.split("|")[0].strip() if "|" in rest else re.sub(r"\s{2,}.*$", "", rest).strip()
        rows.append(
            {
                "date": date_str,
                "description": desc,
                "credit_inr": amount if is_credit else 0.0,
                "debit_inr": 0.0 if is_credit else amount,
                "balance_inr": balance,
            }
        )

    if not rows:
        raise ValueError("Could not detect transaction rows. Upload CSV.")
    return _normalize_tx_df(pd.DataFrame(rows))


def parse_bank_statement_file(file_name: str, file_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Read uploaded .csv, .pdf, or .txt bank statement into a clean transaction DataFrame."""
    ext = Path(file_name).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes))
        tx_df = _normalize_tx_df(df)
        return tx_df, f"CSV parsed ({len(tx_df)} rows)"
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf: pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise ValueError("PDF is password-protected.")
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        tx_df = _parse_text_statement_to_df(text)
        return tx_df, f"PDF parsed ({len(tx_df)} rows)"
    text = file_bytes.decode("utf-8", errors="replace")
    tx_df = _parse_text_statement_to_df(text)
    return tx_df, f"Text parsed ({len(tx_df)} rows)"


def load_sample_bank_df(sample_name: str) -> pd.DataFrame:
    csv_text = SAMPLE_BANK_CSV_DATASETS[sample_name]
    return _normalize_tx_df(pd.read_csv(io.StringIO(csv_text)))


def build_tx_categorization_prompt(tx_df: pd.DataFrame) -> str:
    """Build a short prompt asking Gemini ONLY for semantic labels (zero LLM math)."""
    lines = []
    for _, row in tx_df.iterrows():
        direction = "CREDIT" if float(row["credit_inr"]) > 0 else "DEBIT"
        lines.append(f'{direction} | {row["description"]}')
    rows_block = "\n".join(lines)
    cats = ", ".join(TRANSACTION_CATEGORIES)
    flags = ", ".join(RISK_FLAGS)
    return (
        "Classify each bank transaction in the exact same order. Do not calculate numbers.\n"
        'Return JSON only: {"transactions": [{"category", "merchant", "risk_flag"}]}\n'
        f"Categories: {cats}\n"
        f"Risk flags: {flags}\n\n"
        f"Transactions:\n{rows_block}"
    )


def offline_tx_categorization(tx_df: pd.DataFrame) -> dict[str, Any]:
    """Deterministic semantic replay when Offline Sample Mode is active."""
    labeled: list[dict[str, Any]] = []
    for _, row in tx_df.iterrows():
        desc = str(row["description"]).upper()
        is_cr = float(row["credit_inr"]) > 0

        if is_cr or any(k in desc for k in ("SALARY", "PAYROLL")):
            cat, flag = "Salary / Income", "NONE"
            merchant = (
                "Infosys Payroll"
                if "INFOSYS" in desc
                else "TCS Payroll"
                if "TATA" in desc or "TCS" in desc
                else "Apex Logistics Payroll"
                if "APEX" in desc
                else "Employer Payroll"
            )
        elif any(k in desc for k in ("RETURN CHG", "RETURN FEE", "BOUNCE", "INSUFF")):
            cat, merchant, flag = "Bank Penalty / Bounce", "Bank Bounce Fee", "EMI_BOUNCE"
        elif any(k in desc for k in ("DREAM11", "BETTING", "CASINO", "RUMMY")):
            cat, merchant, flag = "High-Risk / Gambling", "Dream11", "GAMBLING"
        elif "OVERDUE" in desc or "RECOVERY" in desc:
            cat, merchant, flag = "Loan EMI", "Card Overdue Recovery", "OVERDUE_RECOVERY"
        elif "EMI" in desc or "LOAN" in desc:
            cat, flag = "Loan EMI", "NONE"
            merchant = (
                "HDFC Home Loan"
                if "HDFC HOME" in desc
                else "ICICI Car Loan"
                if "ICICI CAR" in desc
                else "Bajaj Finserv Loan"
                if "BAJAJ" in desc
                else "SBI Card EMI"
                if "SBI CREDIT" in desc
                else "Axis Auto Loan"
                if "AXIS AUTO" in desc
                else "SBI Home Loan"
                if "SBI HOME" in desc
                else "HDFC Two-Wheeler Loan"
                if "TWO WHEELER" in desc
                else "Loan EMI"
            )
        elif any(k in desc for k in ("SIP", "ZERODHA", "GROWW", "MUTUAL FUND")):
            cat, flag = "Investment / SIP", "NONE"
            merchant = "Zerodha Coin SIP" if "ZERODHA" in desc else "Groww Mutual Fund"
        elif "RENT" in desc:
            cat, merchant, flag = "Rent & Housing", "House Rent", "NONE"
        elif any(k in desc for k in ("BIGBASKET", "ZOMATO", "SWIGGY", "FOOD", "GROCER")):
            cat, flag = "Food & Dining", "NONE"
            merchant = "BigBasket" if "BIGBASKET" in desc else "Zomato / Swiggy"
        elif any(k in desc for k in ("BILLPAY", "ELECTRICITY", "AIRTEL", "WIFI", "FIBER")):
            cat, flag = "Utilities & Bills", "NONE"
            merchant = "Airtel & Electricity" if "AIRTEL" in desc else "Electricity & WiFi"
        elif any(k in desc for k in ("INDIGO", "AIRLINE", "MYNTRA", "AMAZON", "FLIPKART")):
            cat, flag = "Travel & Shopping", "NONE"
            merchant = "IndiGo Airlines" if "INDIGO" in desc else "Myntra"
        elif "ATM" in desc or "CASH" in desc:
            cat, merchant, flag = "Other", "ATM Cash Withdrawal", "HIGH_CASH"
        else:
            cat, merchant, flag = "Other", desc[:24].title(), "NONE"

        labeled.append(
            {
                "category": cat,
                "merchant": merchant,
                "risk_flag": flag,
            }
        )
    return {"transactions": labeled}


def analyze_categorized_transactions(
    tx_df: pd.DataFrame,
    llm_payload: dict[str, Any],
) -> dict[str, Any]:
    """Align LLM semantic labels onto exact DataFrame and run deterministic Pandas math."""
    labels_list = llm_payload.get("transactions", [])
    labels_df = pd.DataFrame(labels_list)
    if labels_df.empty:
        raise ValueError("LLM JSON missing 'transactions' list.")

    for col in ("category", "merchant", "risk_flag"):
        if col not in labels_df.columns:
            labels_df[col] = None

    base = tx_df.reset_index(drop=True)
    aligned_labels = (
        labels_df[["category", "merchant", "risk_flag"]]
        .reset_index(drop=True)
        .reindex(range(len(base)))
    )
    merged = pd.concat([base, aligned_labels], axis=1)
    merged["category"] = merged["category"].fillna("Other")
    merged["merchant"] = merged["merchant"].fillna("Unknown")
    merged["risk_flag"] = merged["risk_flag"].fillna("NONE")

    monthly_income = float(
        merged.loc[merged["category"] == "Salary / Income", "credit_inr"].sum()
    )
    if monthly_income <= 0:
        monthly_income = float(merged["credit_inr"].sum())

    total_emi = float(merged.loc[merged["category"] == "Loan EMI", "debit_inr"].sum())
    total_sip = float(merged.loc[merged["category"] == "Investment / SIP", "debit_inr"].sum())
    total_debits = float(merged["debit_inr"].sum())
    closing_balance = float(merged["balance_inr"].iloc[-1]) if len(merged) > 0 else 0.0

    foir_pct = round((total_emi / monthly_income) * 100, 1) if monthly_income > 0 else 0.0
    sip_rate_pct = round((total_sip / monthly_income) * 100, 1) if monthly_income > 0 else 0.0
    net_flow = round(monthly_income - total_debits, 0)

    bounce_count = int((merged["risk_flag"] == "EMI_BOUNCE").sum())
    risk_rows = merged[merged["risk_flag"] != "NONE"].copy()
    risk_count = len(risk_rows)

    category_spend = (
        merged[merged["debit_inr"] > 0]
        .groupby("category", as_index=False)["debit_inr"]
        .sum()
        .sort_values("debit_inr", ascending=False)
        .reset_index(drop=True)
    )

    if bounce_count >= 1 or foir_pct > 50 or (merged["risk_flag"] == "GAMBLING").any():
        status_level = "HIGH RISK"
        verdict = "Decline or hold loan."
    elif foir_pct > 35 or risk_count > 0:
        status_level = "MEDIUM RISK"
        verdict = "Send for manual review."
    else:
        status_level = "HEALTHY"
        verdict = "Approve loan-ready borrower."

    return {
        "enriched_df": merged,
        "category_spend": category_spend,
        "risk_rows": risk_rows,
        "monthly_income": monthly_income,
        "total_emi": total_emi,
        "total_sip": total_sip,
        "closing_balance": closing_balance,
        "foir_pct": foir_pct,
        "sip_rate_pct": sip_rate_pct,
        "net_flow": net_flow,
        "bounce_count": bounce_count,
        "risk_count": risk_count,
        "status_level": status_level,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Tab 3 — Use Case 2: Receipt Photo & Screenshot Policy Auditor (Ramp / Brex)
# ---------------------------------------------------------------------------
DEFAULT_RECEIPT_BUDGET_LIMIT: float = 5_000.0
RECEIPT_MATH_TOLERANCE_INR: float = 2.0

SAMPLE_RECEIPT_META: list[dict[str, str]] = [
    {
        "file_name": "01_punjabi_angithi_gst_bill.png",
        "label": "Restaurant Tax Invoice",
    },
    {
        "file_name": "02_grand_meridian_hotel_folio.png",
        "label": "Hotel Folio (Mini-Bar)",
    },
    {
        "file_name": "03_upi_cab_screenshot.png",
        "label": "UPI Cab Screenshot",
    },
    {
        "file_name": "04_punjabi_angithi_reupload.png",
        "label": "Duplicate Scan Copy",
    },
]

_OFFLINE_RECEIPT_EXTRACTIONS: dict[str, dict[str, Any]] = {
    "01_punjabi_angithi_gst_bill.png": {
        "merchant": "Punjabi Angithi",
        "bill_id": "PA-88412",
        "date": "2026-11-04",
        "subtotal_inr": 3600,
        "tax_inr": 180,
        "total_inr": 3780,
        "has_gstin": True,
        "category": "Food & Dining",
        "non_reimbursable_items": [],
    },
    "02_grand_meridian_hotel_folio.png": {
        "merchant": "Grand Meridian Hotels",
        "bill_id": "GMH-9921",
        "date": "2026-11-12",
        "subtotal_inr": 24150,
        "tax_inr": 4347,
        "total_inr": 28497,
        "has_gstin": True,
        "category": "Hotel & Events",
        "non_reimbursable_items": ["Mini-Bar & Cocktails (Rs 4,150)"],
    },
    "03_upi_cab_screenshot.png": {
        "merchant": "Rajesh Kumar Cab",
        "bill_id": "UPI-4312985520",
        "date": "2026-11-08",
        "subtotal_inr": 1250,
        "tax_inr": 0,
        "total_inr": 1250,
        "has_gstin": False,
        "category": "Travel & Cab",
        "non_reimbursable_items": [],
    },
    "04_punjabi_angithi_reupload.png": {
        "merchant": "Punjabi Angithi",
        "bill_id": "PA-88412",
        "date": "2026-11-04",
        "subtotal_inr": 3600,
        "tax_inr": 180,
        "total_inr": 3780,
        "has_gstin": True,
        "category": "Food & Dining",
        "non_reimbursable_items": [],
    },
}


def load_sample_receipts() -> list[dict[str, Any]]:
    """Load the bundled sample receipt PNG images from disk."""
    items: list[dict[str, Any]] = []
    for meta in SAMPLE_RECEIPT_META:
        path = SAMPLE_RECEIPTS_DIR / meta["file_name"]
        if path.exists():
            items.append(
                {
                    "file_name": meta["file_name"],
                    "label": meta["label"],
                    "mime_type": "image/png",
                    "image_bytes": path.read_bytes(),
                }
            )
    return items


def build_receipt_vision_prompt() -> str:
    """Build the Vision extraction prompt matching the audit table columns."""
    return (
        "Extract receipt fields from this image and return JSON only:\n"
        '{"merchant", "bill_id", "date" (YYYY-MM-DD), "subtotal_inr", "tax_inr", "total_inr", '
        '"has_gstin" (bool), "category", "non_reimbursable_items" (list)}\n'
        "Categories: Food & Dining, Travel & Cab, Hotel & Events, Software & Tools, Other.\n"
        "List alcohol, mini-bar, tobacco, or personal items in non_reimbursable_items ([] if none)."
    )


def offline_receipt_vision_extraction(file_name: str) -> dict[str, Any]:
    """Return deterministic offline receipt extraction matching the Vision JSON schema."""
    if file_name in _OFFLINE_RECEIPT_EXTRACTIONS:
        return dict(_OFFLINE_RECEIPT_EXTRACTIONS[file_name])
    return {
        "merchant": "Uploaded Vendor",
        "bill_id": f"IMG-{abs(hash(file_name)) % 10000:04d}",
        "date": "2026-11-20",
        "subtotal_inr": 2000,
        "tax_inr": 360,
        "total_inr": 2360,
        "has_gstin": True,
        "category": "Other",
        "non_reimbursable_items": [],
    }


def _coerce_items_list(value: Any) -> list[str]:
    """Convert raw non_reimbursable_items values into a clean list of strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    return [text] if text else []


def _format_items_list(items: list[str]) -> str:
    """Format a list of non-reimbursable items for tabular display."""
    return ", ".join(items) if items else "None"


def audit_receipt_records(
    records: list[dict[str, Any]],
    budget_limit: float = DEFAULT_RECEIPT_BUDGET_LIMIT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply deterministic Pandas expense audit rules on Vision-extracted receipt records."""
    raw_df = pd.DataFrame(records).copy()
    if raw_df.empty:
        empty_cat = pd.DataFrame(columns=["category", "unique_spend_inr", "bill_count"])
        return raw_df, raw_df, empty_cat

    df = raw_df.copy()
    default_values: dict[str, Any] = {
        "file_name": "",
        "merchant": "Unknown",
        "bill_id": "",
        "date": "",
        "category": "Other",
        "subtotal_inr": 0.0,
        "tax_inr": 0.0,
        "total_inr": 0.0,
        "has_gstin": False,
        "non_reimbursable_items": None,
    }
    for col, fallback in default_values.items():
        if col not in df.columns:
            df[col] = fallback

    for col in ("subtotal_inr", "tax_inr", "total_inr"):
        numeric_col = pd.to_numeric(df[col], errors="coerce")
        df[col] = numeric_col.fillna(0.0)

    df["has_gstin"] = df["has_gstin"].fillna(False).astype(bool)
    parsed_items = df["non_reimbursable_items"].apply(_coerce_items_list)

    merchant_text = df["merchant"].astype(str)
    df["_merchant_key"] = merchant_text.str.strip().str.lower()
    bill_id_text = df["bill_id"].astype(str)
    df["_id_key"] = bill_id_text.str.strip().str.upper()

    bill_diff = (df["subtotal_inr"] + df["tax_inr"]) - df["total_inr"]
    df["math_ok"] = bill_diff.abs() <= RECEIPT_MATH_TOLERANCE_INR
    df["is_duplicate"] = df.duplicated(subset=["_merchant_key", "_id_key"], keep="first")
    df["over_budget"] = df["total_inr"] > budget_limit
    df["has_blocked_item"] = parsed_items.apply(len) > 0

    statuses: list[str] = []
    for _, row in df.iterrows():
        flags: list[str] = []
        if bool(row["is_duplicate"]):
            flags.append("DUPLICATE")
        if bool(row["has_blocked_item"]):
            flags.append("NON_REIMBURSABLE")
        if not bool(row["has_gstin"]):
            flags.append("NO_GSTIN")
        if bool(row["over_budget"]):
            flags.append("OVER_BUDGET")
        if not bool(row["math_ok"]):
            flags.append("MATH_MISMATCH")
        statuses.append(" | ".join(flags) if flags else "APPROVED")

    df["audit_status"] = statuses
    df["non_reimbursable_items"] = parsed_items.apply(_format_items_list)

    unique_df = df[~df["is_duplicate"]]
    grouped = unique_df.groupby("category", as_index=False)
    aggregated = grouped.agg(unique_spend_inr=("total_inr", "sum"), bill_count=("bill_id", "count"))
    sorted_summary = aggregated.sort_values("unique_spend_inr", ascending=False)
    category_summary = sorted_summary.reset_index(drop=True)

    audit_cols = [
        "file_name",
        "merchant",
        "bill_id",
        "date",
        "category",
        "subtotal_inr",
        "tax_inr",
        "total_inr",
        "has_gstin",
        "non_reimbursable_items",
        "math_ok",
        "audit_status",
    ]
    return raw_df, df[audit_cols].copy(), category_summary


# ---------------------------------------------------------------------------
# Tab 4 — Use Case 3: Earnings & Filing Signal Extractor (Plain English)
# ---------------------------------------------------------------------------
SAMPLE_EARNINGS_SOURCES: dict[str, str] = {
    "FreshMart Retail — Q2 Results (Above Expectations)": (
        "Simple classroom sample for a fictional retail chain (FreshMart Retail)."
    ),
    "QuickLoan Finance — Q2 Results (Below Expectations)": (
        "Simple classroom sample for a fictional lender (QuickLoan Finance)."
    ),
}

SAMPLE_EARNINGS_FILINGS: dict[str, str] = {
    "FreshMart Retail — Q2 Results (Above Expectations)": """\
FRESHMART RETAIL — Q2 QUARTERLY RESULTS UPDATE
Sales grew 14% to Rs 1,200 crore, beating our Rs 1,120 crore target.
Profit rose 18% to Rs 165 crore as store costs stayed under control.
We opened 22 new stores across smaller cities with strong customer visits.
CEO Note: "Customer demand is stronger than we expected, and we are ahead of our yearly sales plan."
CFO Note: "Profit margins improved, so we expect full-year profit to finish above expectations."
Caution Note: "Delivery fuel prices rose recently, which may slightly raise transport costs next quarter."
""",
    "QuickLoan Finance — Q2 Results (Below Expectations)": """\
QUICKLOAN FINANCE — Q2 QUARTERLY RESULTS UPDATE
Sales grew only 3% to Rs 410 crore, missing our Rs 460 crore target.
Profit fell 25% to Rs 38 crore because more borrowers paid their loans late.
Late loan repayments doubled from 2% to 4% of total loans in small towns.
CEO Note: "Repayments slowed in three states, so we are pausing new loans until collections improve."
CFO Note: "Our bank borrowing costs went up, so full-year profit will be below expectations."
""",
}

_OFFLINE_EARNINGS_EXTRACTIONS: dict[str, dict[str, Any]] = {
    "FreshMart Retail — Q2 Results (Above Expectations)": {
        "company": "FreshMart Retail",
        "quarter": "Q2",
        "management_tone": "Positive",
        "tone_score": 0.75,
        "vs_expectations": "Above Expectations",
        "headline_take": "Sales and profit beat targets.",
        "key_positives": [
            {
                "point": "Sales beat target by Rs 80 crore",
                "quote": "Sales grew 14% to Rs 1,200 crore, beating our Rs 1,120 crore target.",
            },
            {
                "point": "Profit rose 18% with steady costs",
                "quote": "Profit rose 18% to Rs 165 crore as store costs stayed under control.",
            },
            {
                "point": "Demand is stronger than expected",
                "quote": "Customer demand is stronger than we expected, and we are ahead of our yearly sales plan.",
            },
        ],
        "warning_signs": [
            {
                "risk": "Higher fuel prices may raise delivery costs",
                "severity": "Low",
                "quote": "Delivery fuel prices rose recently, which may slightly raise transport costs next quarter.",
            },
        ],
    },
    "QuickLoan Finance — Q2 Results (Below Expectations)": {
        "company": "QuickLoan Finance",
        "quarter": "Q2",
        "management_tone": "Negative",
        "tone_score": -0.75,
        "vs_expectations": "Below Expectations",
        "headline_take": "Missed sales target; late loans doubled.",
        "key_positives": [
            {
                "point": "Sales still grew 3% overall",
                "quote": "Sales grew only 3% to Rs 410 crore, missing our Rs 460 crore target.",
            },
            {
                "point": "Pausing new loans to protect quality",
                "quote": "Repayments slowed in three states, so we are pausing new loans until collections improve.",
            },
        ],
        "warning_signs": [
            {
                "risk": "Late loan repayments doubled to 4%",
                "severity": "High",
                "quote": "Late loan repayments doubled from 2% to 4% of total loans in small towns.",
            },
            {
                "risk": "Profit fell 25% due to late repayments",
                "severity": "High",
                "quote": "Profit fell 25% to Rs 38 crore because more borrowers paid their loans late.",
            },
            {
                "risk": "Higher borrowing costs lowered yearly profit outlook",
                "severity": "High",
                "quote": "Our bank borrowing costs went up, so full-year profit will be below expectations.",
            },
        ],
    },
}


def extract_text_from_pdf_or_txt(file_name: str, file_bytes: bytes, max_chars: int = 12_000) -> str:
    ext = Path(file_name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise ValueError("PDF is password-protected.")
        text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages)
    else:
        text = file_bytes.decode("utf-8", errors="replace")
    return text.strip()[:max_chars]


def build_earnings_signal_prompt(filing_text: str | None = None) -> str:
    """Build the earnings extraction prompt requiring verbatim contiguous quotes."""
    base = (
        "Read this company results update and return JSON only:\n"
        '{"company", "quarter", "management_tone" (Positive|Mixed|Negative), '
        '"tone_score" (-1.0 to 1.0), '
        '"vs_expectations" (Above Expectations|In Line|Below Expectations|Unclear), '
        '"headline_take" (<=7 words), '
        '"key_positives": [{"point", "quote"}], '
        '"warning_signs": [{"risk", "severity" (High|Medium|Low), "quote"}]}\n'
        "Use simple language. Every quote must be one exact contiguous substring copied word-for-word "
        "from the source (no paraphrasing, stitching, or ellipses)."
    )
    if filing_text:
        return f"{base}\n\nRESULTS UPDATE:\n{filing_text}"
    return base + "\nRead the attached image carefully."


def offline_earnings_extraction(sample_name: str | None = None, filing_text: str = "") -> dict[str, Any]:
    if sample_name and sample_name in _OFFLINE_EARNINGS_EXTRACTIONS:
        return dict(_OFFLINE_EARNINGS_EXTRACTIONS[sample_name])
    lower = filing_text.lower()
    if any(k in lower for k in ("missing", "below expectations", "late loan", "quickloan", "fell 25%")):
        return dict(_OFFLINE_EARNINGS_EXTRACTIONS["QuickLoan Finance — Q2 Results (Below Expectations)"])
    return dict(_OFFLINE_EARNINGS_EXTRACTIONS["FreshMart Retail — Q2 Results (Above Expectations)"])


def _normalize_quote_text(text: str) -> str:
    """Normalize whitespace, case, and smart quotes without altering word order."""
    normalized = text.replace("\u201c", '"').replace("\u201d", '"')
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'")
    collapsed = re.sub(r"\s+", " ", normalized)
    return collapsed.strip().lower()


def verify_earnings_citations(
    extracted: dict[str, Any],
    source_text: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Deterministically verify that every LLM quote is an exact substring of the source text."""
    norm_source = _normalize_quote_text(source_text or "")

    def _check_quote(quote: str) -> str:
        if not source_text:
            return "Image Source"
        q_norm = _normalize_quote_text(str(quote)).strip("\"'")
        if not q_norm:
            return "Missing Quote"
        if q_norm in norm_source:
            return "Verified"
        words = [w for w in re.findall(r"[a-z0-9.%]+", q_norm) if len(w) > 3]
        if words:
            matched_words = sum(1 for w in words if w in norm_source)
            if matched_words / len(words) >= 0.75:
                return "Not Exact (Words Only)"
        return "Not Found"

    pos_items = extracted.get("key_positives") or extracted.get("key_drivers") or []
    positive_rows = []
    for item in pos_items:
        q = str(item.get("quote", ""))
        positive_rows.append(
            {
                "Positive Point": str(item.get("point") or item.get("driver") or ""),
                "Exact Quote": q,
                "Quote Check": _check_quote(q),
            }
        )

    warn_items = extracted.get("warning_signs") or extracted.get("hidden_risks") or []
    risk_rows = []
    for item in warn_items:
        q = str(item.get("quote", ""))
        risk_rows.append(
            {
                "Warning Sign": str(item.get("risk", "")),
                "Risk Level": str(item.get("severity", "Medium")),
                "Exact Quote": q,
                "Quote Check": _check_quote(q),
            }
        )

    drivers_df = pd.DataFrame(positive_rows)
    risks_df = pd.DataFrame(risk_rows)
    all_checks = [r["Quote Check"] for r in positive_rows] + [r["Quote Check"] for r in risk_rows]
    stats = {
        "total_quotes": len(all_checks),
        "verified_quotes": sum(1 for s in all_checks if s == "Verified"),
    }
    return drivers_df, risks_df, stats


# ---------------------------------------------------------------------------
# Universal OpenAI Python Client -> Google Gemini API (Text + Vision)
# ---------------------------------------------------------------------------
def resolve_api_key(override: str | None = None) -> str | None:
    key = (
        override
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()
    return key or None


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _make_client(api_key: str | None = None):
    key = resolve_api_key(api_key)
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set. Use Offline Mode.")
    from openai import OpenAI

    return OpenAI(
        api_key=key,
        base_url=GEMINI_OPENAI_BASE_URL,
        timeout=45.0,
        max_retries=1,
    )


def call_llm(
    prompt: str,
    *,
    system_prompt: str = "You are a sharp finance AI assistant.",
    model: str = DEFAULT_MODEL,
    json_mode: bool = False,
    temperature: float = 0.1,
    api_key: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call Google Gemini text API via the standard `openai` Python SDK."""
    client = _make_client(api_key)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    text = response.choices[0].message.content or ""
    if json_mode:
        text = _strip_json_fences(text)

    usage: dict[str, Any] = {}
    if response.usage is not None:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return text, usage


def call_llm_vision(
    prompt: str,
    image_bytes: bytes,
    mime_type: str = "image/png",
    *,
    model: str = DEFAULT_MODEL,
    json_mode: bool = True,
    temperature: float = 0.1,
    api_key: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call Google Gemini Vision via the standard `openai` Python SDK (`image_url`)."""
    client = _make_client(api_key)
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_img}"

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    text = response.choices[0].message.content or ""
    if json_mode:
        text = _strip_json_fences(text)

    usage: dict[str, Any] = {}
    if response.usage is not None:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return text, usage
