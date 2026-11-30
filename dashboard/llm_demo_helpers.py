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
    out.insert(0, "row_id", range(1, len(out) + 1))
    return out[["row_id", "date", "description", "credit_inr", "debit_inr", "balance_inr"]]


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
    """Build prompt asking Gemini ONLY for semantic labels (zero LLM math)."""
    lines = []
    for _, row in tx_df.iterrows():
        direction = "CREDIT" if float(row["credit_inr"]) > 0 else "DEBIT"
        lines.append(f'{int(row["row_id"])} | {direction} | {row["description"]}')
    rows_block = "\n".join(lines)
    cats = ", ".join(TRANSACTION_CATEGORIES)
    flags = ", ".join(RISK_FLAGS)
    return (
        "You are a fintech transaction enrichment engine (like Plaid Enrich / Perfios).\n"
        "Classify EVERY transaction below. Do NOT sum or calculate any numbers.\n"
        "Return ONLY valid JSON with key \"transactions\" containing a list of objects:\n"
        "  \"row_id\": integer (exact row_id from input),\n"
        f"  \"category\": string (strictly one of: {cats}),\n"
        "  \"merchant\": string (short clean merchant or counterparty name),\n"
        f"  \"risk_flag\": string (strictly one of: {flags}).\n\n"
        "TRANSACTIONS:\n"
        f"{rows_block}"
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
                "row_id": int(row["row_id"]),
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
    """Merge LLM semantic labels onto exact DataFrame and run deterministic Pandas math."""
    labels_list = llm_payload.get("transactions", [])
    labels_df = pd.DataFrame(labels_list)
    if labels_df.empty or "row_id" not in labels_df.columns:
        raise ValueError("LLM JSON missing 'transactions' list.")

    merged = tx_df.merge(
        labels_df[["row_id", "category", "merchant", "risk_flag"]],
        on="row_id",
        how="left",
    )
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
        "policy_note": "Valid GST restaurant invoice.",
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
        "policy_note": "Alcohol line violates policy.",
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
        "policy_note": "Informal UPI screenshot; no GSTIN.",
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
        "policy_note": "Rescanned copy of bill PA-88412.",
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
    return (
        "You are a corporate expense policy auditor (like Ramp or Brex).\n"
        "Inspect this receipt photo or payment screenshot carefully.\n"
        "Return ONLY valid JSON with these 10 keys:\n"
        "  \"merchant\": string (clean vendor name),\n"
        "  \"bill_id\": string (invoice, folio, or UPI ref ID),\n"
        "  \"date\": string (YYYY-MM-DD),\n"
        "  \"subtotal_inr\": number (pre-tax subtotal, or total if no tax),\n"
        "  \"tax_inr\": number (GST/tax amount, 0 if none),\n"
        "  \"total_inr\": number (grand total paid),\n"
        "  \"has_gstin\": boolean (true only if a GSTIN or valid tax invoice is shown),\n"
        "  \"category\": string (Food & Dining, Travel & Cab, Hotel & Events, Software & Tools, Other),\n"
        "  \"non_reimbursable_items\": list of strings (alcohol, mini-bar, tobacco, personal items; [] if none),\n"
        "  \"policy_note\": string (max 6 words summarizing compliance)."
    )


def offline_receipt_vision_extraction(file_name: str) -> dict[str, Any]:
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
        "policy_note": "Offline sample fallback used.",
    }


def audit_receipt_records(
    records: list[dict[str, Any]],
    budget_limit: float = 15_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply deterministic Pandas expense audit rules on Vision-extracted receipt records."""
    raw_df = pd.DataFrame(records).copy()
    if raw_df.empty:
        empty_cat = pd.DataFrame(columns=["category", "unique_spend_inr", "bill_count"])
        return raw_df, raw_df, empty_cat

    df = raw_df.copy()
    for col in ("subtotal_inr", "tax_inr", "total_inr"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["has_gstin"] = df["has_gstin"].astype(bool)
    df["non_reimbursable_items"] = df["non_reimbursable_items"].apply(
        lambda v: v if isinstance(v, list) else ([str(v)] if v else [])
    )

    df["_merchant_key"] = df["merchant"].astype(str).str.strip().str.lower()
    df["_id_key"] = df["bill_id"].astype(str).str.strip().str.upper()

    df["math_ok"] = ((df["subtotal_inr"] + df["tax_inr"]) - df["total_inr"]).abs() <= 2.0
    df["is_duplicate"] = df.duplicated(subset=["_merchant_key", "_id_key"], keep="first")
    df["over_budget"] = df["total_inr"] > budget_limit
    df["has_blocked_item"] = df["non_reimbursable_items"].apply(lambda items: len(items) > 0)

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
    df["blocked_items"] = df["non_reimbursable_items"].apply(
        lambda items: ", ".join(items) if items else "None"
    )

    unique_df = df[~df["is_duplicate"]]
    category_summary = (
        unique_df.groupby("category", as_index=False)
        .agg(unique_spend_inr=("total_inr", "sum"), bill_count=("bill_id", "count"))
        .sort_values("unique_spend_inr", ascending=False)
        .reset_index(drop=True)
    )

    audit_cols = [
        "file_name",
        "merchant",
        "bill_id",
        "category",
        "total_inr",
        "has_gstin",
        "math_ok",
        "blocked_items",
        "audit_status",
    ]
    return raw_df, df[audit_cols].copy(), category_summary


# ---------------------------------------------------------------------------
# Tab 4 — Use Case 3: Earnings & Filing Signal Extractor (AlphaSense / Hebbia)
# ---------------------------------------------------------------------------
SAMPLE_EARNINGS_SOURCES: dict[str, str] = {
    "TCS Q2 FY27 — Steady Margins & Order Book": (
        "Synthetic classroom excerpt modeled on a typical TCS quarterly earnings "
        "press release (illustrative figures, not an official NSE/BSE filing)."
    ),
    "Apex MicroFin NBFC Q2 FY27 — Margin & Asset Stress": (
        "Synthetic classroom excerpt for a fictional Indian NBFC (Apex MicroFinance Ltd), "
        "modeled on typical microfinance quarterly results and management concalls."
    ),
}

SAMPLE_EARNINGS_FILINGS: dict[str, str] = {
    "TCS Q2 FY27 — Steady Margins & Order Book": """\
TATA CONSULTANCY SERVICES — Q2 FY27 EARNINGS PRESS RELEASE (EXCERPT)
Revenue grew 6.4% YoY in constant currency to Rs 66,420 crore.
Operating margin expanded 40 bps sequentially to 24.8% despite annual wage hikes.
Total Contract Value (TCV) stood strong at $9.8 billion, led by BFSI cloud modernization.
CEO Commentary: "Client decision cycles in North America BFSI have stabilized, and AI-led
data modernization pipelines are converting faster into multi-year engagements."
CFO Commentary: "We maintain our full-year aspirational operating margin band of 26%-28%
while continuing disciplined subcontractor optimization."
Key Caution Note: "Discretionary retail spending in Europe remains soft, and elevated onsite
visa compliance costs may create a 30 bps margin headwind in Q3."
""",
    "Apex MicroFin NBFC Q2 FY27 — Margin & Asset Stress": """\
APEX MICROFINANCE LTD — Q2 FY27 QUARTERLY UPDATE & MANAGEMENT CALL (EXCERPT)
Net Interest Income rose 9% YoY, but Net Profit fell 22% YoY due to elevated credit costs.
Gross NPA increased sharply from 2.1% to 3.8% as borrower over-leveraging hit rural collections.
Credit cost guidance for FY27 is revised upward from 2.2% to 3.5%-4.0%.
MD Commentary: "Field collection efficiency slipped in three northern states due to extreme heat
and overlapping loans from multiple lenders; we are tightening new disbursements immediately."
CFO Commentary: "Following RBI risk-weight tightening on unsecured lending, our incremental bank
borrowing cost increased by 65 bps, compressing Net Interest Margin to 9.4%."
Management withdrew its earlier 25% AUM growth target and now expects 10%-12% growth for FY27.
""",
}

_OFFLINE_EARNINGS_EXTRACTIONS: dict[str, dict[str, Any]] = {
    "TCS Q2 FY27 — Steady Margins & Order Book": {
        "company": "Tata Consultancy Services",
        "quarter": "Q2 FY27",
        "management_tone": "Bullish",
        "tone_score": 0.65,
        "guidance_direction": "Maintained",
        "headline_take": "Strong BFSI deals; steady margins.",
        "key_drivers": [
            {
                "driver": "Strong $9.8B order book in BFSI",
                "quote": "Total Contract Value (TCV) stood strong at $9.8 billion, led by BFSI cloud modernization.",
            },
            {
                "driver": "AI pipelines converting faster",
                "quote": "AI-led data modernization pipelines are converting faster into multi-year engagements.",
            },
            {
                "driver": "Margin expanded despite wage hikes",
                "quote": "Operating margin expanded 40 bps sequentially to 24.8% despite annual wage hikes.",
            },
        ],
        "hidden_risks": [
            {
                "risk": "Soft European retail discretionary spend",
                "severity": "Medium",
                "quote": "Discretionary retail spending in Europe remains soft",
            },
            {
                "risk": "Onsite visa cost headwind in Q3",
                "severity": "Low",
                "quote": "elevated onsite visa compliance costs may create a 30 bps margin headwind in Q3.",
            },
        ],
    },
    "Apex MicroFin NBFC Q2 FY27 — Margin & Asset Stress": {
        "company": "Apex MicroFinance Ltd",
        "quarter": "Q2 FY27",
        "management_tone": "Defensive",
        "tone_score": -0.75,
        "guidance_direction": "Cut",
        "headline_take": "GNPA spiked; AUM growth guidance slashed.",
        "key_drivers": [
            {
                "driver": "Top-line NII still grew 9% YoY",
                "quote": "Net Interest Income rose 9% YoY, but Net Profit fell 22% YoY due to elevated credit costs.",
            },
            {
                "driver": "Tightening new loan underwriting",
                "quote": "we are tightening new disbursements immediately.",
            },
        ],
        "hidden_risks": [
            {
                "risk": "Sharp GNPA jump from over-leveraging",
                "severity": "High",
                "quote": "Gross NPA increased sharply from 2.1% to 3.8% as borrower over-leveraging hit rural collections.",
            },
            {
                "risk": "RBI risk-weight rule raised borrowing cost",
                "severity": "High",
                "quote": "Following RBI risk-weight tightening on unsecured lending, our incremental bank borrowing cost increased by 65 bps",
            },
            {
                "risk": "AUM growth target cut in half",
                "severity": "High",
                "quote": "Management withdrew its earlier 25% AUM growth target and now expects 10%-12% growth for FY27.",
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
    base = (
        "You are an institutional equity research analyst (like AlphaSense / Hebbia).\n"
        "Extract management sentiment, guidance shifts, and hidden risks.\n"
        "Every quote MUST be copied verbatim from the source.\n"
        "Return ONLY valid JSON with these 8 keys:\n"
        "  \"company\": string,\n"
        "  \"quarter\": string,\n"
        "  \"management_tone\": string (Bullish, Cautious, or Defensive),\n"
        "  \"tone_score\": number (between -1.0 and +1.0),\n"
        "  \"guidance_direction\": string (Raised, Maintained, Cut, or Not Given),\n"
        "  \"headline_take\": string (max 7 words),\n"
        "  \"key_drivers\": list of {\"driver\": string, \"quote\": string},\n"
        "  \"hidden_risks\": list of {\"risk\": string, \"severity\": \"High\"|\"Medium\"|\"Low\", \"quote\": string}.\n"
    )
    if filing_text:
        return f"{base}\nEARNINGS FILING:\n{filing_text}"
    return base + "\nRead the attached filing screenshot carefully."


def offline_earnings_extraction(sample_name: str | None = None, filing_text: str = "") -> dict[str, Any]:
    if sample_name and sample_name in _OFFLINE_EARNINGS_EXTRACTIONS:
        return dict(_OFFLINE_EARNINGS_EXTRACTIONS[sample_name])
    lower = filing_text.lower()
    if "npa" in lower or "microfin" in lower or "withdrew" in lower:
        return dict(_OFFLINE_EARNINGS_EXTRACTIONS["Apex MicroFin NBFC Q2 FY27 — Margin & Asset Stress"])
    return dict(_OFFLINE_EARNINGS_EXTRACTIONS["TCS Q2 FY27 — Steady Margins & Order Book"])


def verify_earnings_citations(
    extracted: dict[str, Any],
    source_text: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Deterministically verify whether LLM quotes actually exist in the source text."""
    norm_source = re.sub(r"\s+", " ", (source_text or "")).lower()

    def _check_quote(quote: str) -> str:
        if not source_text:
            return "Image Source"
        q_norm = re.sub(r"\s+", " ", str(quote)).strip().lower()
        if not q_norm:
            return "Missing Quote"
        if q_norm in norm_source:
            return "Verified"
        words = [w for w in re.findall(r"[a-z0-9.%]+", q_norm) if len(w) > 3]
        if words and sum(1 for w in words if w in norm_source) / len(words) >= 0.75:
            return "Verified"
        return "Check Source"

    driver_rows = []
    for item in extracted.get("key_drivers", []):
        q = str(item.get("quote", ""))
        driver_rows.append(
            {
                "Driver": str(item.get("driver", "")),
                "Verbatim Quote": q,
                "Grounding": _check_quote(q),
            }
        )

    risk_rows = []
    for item in extracted.get("hidden_risks", []):
        q = str(item.get("quote", ""))
        risk_rows.append(
            {
                "Hidden Risk": str(item.get("risk", "")),
                "Severity": str(item.get("severity", "Medium")),
                "Verbatim Quote": q,
                "Grounding": _check_quote(q),
            }
        )

    drivers_df = pd.DataFrame(driver_rows)
    risks_df = pd.DataFrame(risk_rows)
    all_checks = [r["Grounding"] for r in driver_rows] + [r["Grounding"] for r in risk_rows]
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
