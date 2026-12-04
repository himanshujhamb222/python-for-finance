"""Build data/credit_applications.csv from the raw loan dataset.

Input:  ../Loan Approval/loan_demo/loan_approval_dataset.csv (left untouched)
Output: data/credit_applications.csv (same 32,581 rows, same order)
"""

from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[1]
SOURCE_CSV_PATH = REPO_DIR.parent / "Loan Approval" / "loan_demo" / "loan_approval_dataset.csv"
OUTPUT_CSV_PATH = REPO_DIR / "data" / "credit_applications.csv"

RENAMED_COLUMNS = {
    "person_age": "age",
    "person_income": "yearly_income",
    "person_home_ownership": "home_ownership",
    "person_emp_length": "employment_years",
    "loan_intent": "loan_purpose",
    "loan_amnt": "loan_amount",
    "loan_percent_income": "loan_pct_income",
    "cb_person_default_on_file": "past_default",
    "loan_grade": "loan_grade",
    "loan_int_rate": "interest_rate",
}

OUTPUT_COLUMNS = [
    "age",
    "yearly_income",
    "home_ownership",
    "employment_years",
    "loan_purpose",
    "loan_amount",
    "loan_pct_income",
    "past_default",
    "loan_grade",
    "interest_rate",
    "repaid",
]

READABLE_PURPOSES = {
    "EDUCATION": "education",
    "MEDICAL": "medical",
    "VENTURE": "venture",
    "PERSONAL": "personal",
    "DEBTCONSOLIDATION": "debt_consolidation",
    "HOMEIMPROVEMENT": "home_improvement",
}

READABLE_HOME_OWNERSHIP = {
    "RENT": "rent",
    "MORTGAGE": "mortgage",
    "OWN": "own",
    "OTHER": "other",
}


def load_source(csv_path: Path) -> pd.DataFrame:
    """Load the raw loan dataset without changing it."""
    raw_df = pd.read_csv(csv_path)
    return raw_df


def add_repaid_target(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add repaid = 1 - loan_status, where loan_status 1 means defaulted."""
    working_df = raw_df.copy()
    repaid = 1 - working_df["loan_status"]
    working_df["repaid"] = repaid
    return working_df


def rename_and_relabel(working_df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to plain English and lower-case the category values."""
    renamed_df = working_df.rename(columns=RENAMED_COLUMNS)
    purposes = renamed_df["loan_purpose"].map(READABLE_PURPOSES)
    renamed_df["loan_purpose"] = purposes
    ownership = renamed_df["home_ownership"].map(READABLE_HOME_OWNERSHIP)
    renamed_df["home_ownership"] = ownership
    output_df = renamed_df[OUTPUT_COLUMNS]
    return output_df


def main() -> None:
    """Build and save the teaching dataset."""
    raw_df = load_source(SOURCE_CSV_PATH)
    with_target_df = add_repaid_target(raw_df)
    output_df = rename_and_relabel(with_target_df)
    output_df.to_csv(OUTPUT_CSV_PATH, index=False)
    repaid_share = output_df["repaid"].mean()
    print(f"Saved {OUTPUT_CSV_PATH.name}: {len(output_df)} rows, {repaid_share:.1%} repaid")


if __name__ == "__main__":
    main()
