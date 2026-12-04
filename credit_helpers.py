"""Helpers for the credit-risk notebook: data split, model building, parameters, and credit-approval system."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parent / "data" / "credit_applications.csv"
TARGET = "repaid"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TREE_MAX_DEPTH = 5
POLICY_MAX_LOAN_PCT_INCOME = 0.5
MAX_EMPLOYMENT_GAP_YEARS = 14
DEFAULT_TOP_N = 3

NUMERIC_COLUMNS = [
    "age",
    "yearly_income",
    "employment_years",
    "loan_amount",
    "loan_pct_income",
    "interest_rate",
]
CATEGORICAL_COLUMNS = [
    "home_ownership",
    "loan_purpose",
    "past_default",
    "loan_grade",
]
REFERENCE_FEATURES = [
    "yearly_income",
    "loan_amount",
    "loan_pct_income",
    "past_default",
    "age",
    "employment_years",
    "home_ownership",
    "loan_purpose",
]
HOME_OWNERSHIP_OPTIONS = [
    "rent",
    "mortgage",
    "own",
    "other",
]
LOAN_PURPOSE_OPTIONS = [
    "education",
    "medical",
    "venture",
    "personal",
    "debt_consolidation",
    "home_improvement",
]


def load_applications(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the credit applications dataset from CSV."""
    applications = pd.read_csv(csv_path)
    return applications


def reference_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and impossible employment lengths for the preview model."""
    deduped = df.drop_duplicates()
    max_employment = deduped["age"] - MAX_EMPLOYMENT_GAP_YEARS
    impossible = deduped["employment_years"] > max_employment
    cleaned = deduped[~impossible]
    result = cleaned.reset_index(drop=True)
    return result


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split applications into stratified training and test tables."""
    target_values = df[TARGET]
    train_part, test_part = train_test_split(
        df,
        test_size=test_size,
        stratify=target_values,
        random_state=random_state,
    )
    train_df = train_part.reset_index(drop=True)
    test_df = test_part.reset_index(drop=True)
    return train_df, test_df


def _make_preprocessor(features: list[str]) -> ColumnTransformer:
    """Impute and scale numeric columns, and impute and one-hot encode categories."""
    numeric = []
    categorical = []
    for col in features:
        if col in NUMERIC_COLUMNS:
            numeric.append(col)
        if col in CATEGORICAL_COLUMNS:
            categorical.append(col)
    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_steps, numeric),
            ("cat", categorical_steps, categorical),
        ]
    )
    return preprocessor


def _make_classifier(model_type: str) -> LogisticRegression | DecisionTreeClassifier:
    """Return an untrained classifier for the chosen model type."""
    if model_type == "logistic":
        return LogisticRegression(max_iter=1000)
    if model_type == "tree":
        return DecisionTreeClassifier(
            max_depth=TREE_MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
    raise ValueError("model_type must be 'logistic' or 'tree'")


def _as_model_input(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select feature columns with plain object dtype for categorical text."""
    model_input = df[features].copy()
    for col in features:
        if col in CATEGORICAL_COLUMNS:
            model_input[col] = model_input[col].astype(object)
    return model_input


def predict_repayment_probs(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predict repayment probabilities (class 1) for every row in df."""
    features = list(model.feature_names_in_)
    model_input = _as_model_input(df, features)
    proba_matrix = model.predict_proba(model_input)
    repayment_probs = proba_matrix[:, 1]
    return repayment_probs


def build_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    model_type: str = "logistic",
) -> tuple[Pipeline, float]:
    """Train a preprocessing + classifier pipeline and return it with test accuracy (ROC-AUC)."""
    known_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    unknown = []
    for col in features:
        if col not in known_columns:
            unknown.append(col)
    if unknown:
        raise ValueError(f"Unknown feature(s): {unknown}")
    X_train = _as_model_input(train_df, features)
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]
    preprocessor = _make_preprocessor(features)
    classifier = _make_classifier(model_type)
    model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", classifier),
        ]
    )
    model.fit(X_train, y_train)
    test_probs = predict_repayment_probs(model, test_df)
    test_score = roc_auc_score(y_test, test_probs)
    rounded_score = round(float(test_score), 3)
    return model, rounded_score


def _original_feature(encoded_name: str, features: list[str]) -> str:
    """Map an encoded column such as cat__past_default_Y back to past_default."""
    for col in features:
        if encoded_name == f"num__{col}":
            return col
        if col in CATEGORICAL_COLUMNS and encoded_name.startswith(f"cat__{col}_"):
            return col
    return encoded_name


def _readable_feature_name(encoded_name: str, features: list[str]) -> str:
    """Turn an encoded sklearn column name into a clean label."""
    for col in features:
        if encoded_name == f"num__{col}":
            return col
        prefix = f"cat__{col}_"
        if col in CATEGORICAL_COLUMNS and encoded_name.startswith(prefix):
            category = encoded_name[len(prefix) :]
            return f"{col} = {category}"
    return encoded_name


def get_model_parameters(model: Pipeline) -> pd.DataFrame:
    """Return the learned feature weights of a logistic regression model."""
    clf = model.named_steps["clf"]
    if not isinstance(clf, LogisticRegression):
        raise ValueError("Model parameters table is only available for logistic regression.")
    prep = model.named_steps["prep"]
    features = list(model.feature_names_in_)
    encoded_names = prep.get_feature_names_out()
    weights = clf.coef_[0]
    rows = []
    for encoded_name, weight in zip(encoded_names, weights):
        label = _readable_feature_name(encoded_name, features)
        rounded_weight = round(float(weight), 3)
        if rounded_weight >= 0:
            effect = "raises repayment chance"
        else:
            effect = "lowers repayment chance"
        row = {
            "feature": label,
            "weight": rounded_weight,
            "effect": effect,
        }
        rows.append(row)
    params_df = pd.DataFrame(rows)
    sorted_df = params_df.sort_values("weight", ascending=False)
    result = sorted_df.reset_index(drop=True)
    return result


def _applicant_frame(applicant: dict, features: list[str]) -> pd.DataFrame:
    """Turn one applicant dictionary into a one-row DataFrame with every model feature."""
    row = {}
    for col in features:
        row[col] = applicant.get(col, np.nan)
    applicant_df = pd.DataFrame([row])
    return applicant_df


def _centered_weights(
    encoded_names: np.ndarray,
    weights: np.ndarray,
    features: list[str],
) -> np.ndarray:
    """Center one-hot weights within each categorical feature for fair reason ranking."""
    centered = weights.copy()
    for col in features:
        if col not in CATEGORICAL_COLUMNS:
            continue
        group_indices = []
        for idx, encoded_name in enumerate(encoded_names):
            if _original_feature(encoded_name, features) == col:
                group_indices.append(idx)
        if group_indices:
            group_mean = float(np.mean(centered[group_indices]))
            for idx in group_indices:
                centered[idx] = centered[idx] - group_mean
    return centered


def reason_codes(
    model: Pipeline,
    applicant: dict,
    top_n: int = DEFAULT_TOP_N,
) -> list[str]:
    """Return the top factors pushing this applicant's repayment score up or down."""
    features = list(model.feature_names_in_)
    applicant_df = _applicant_frame(applicant, features)
    model_input = _as_model_input(applicant_df, features)
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    encoded = prep.transform(model_input)
    encoded_row = encoded[0]
    encoded_names = prep.get_feature_names_out()
    totals = {}
    for col in features:
        totals[col] = 0.0
    if isinstance(clf, LogisticRegression):
        raw_weights = clf.coef_[0]
        weights = _centered_weights(encoded_names, raw_weights, features)
        for idx, encoded_name in enumerate(encoded_names):
            col = _original_feature(encoded_name, features)
            contribution = float(encoded_row[idx] * weights[idx])
            totals[col] = totals[col] + contribution
    else:
        importances = clf.feature_importances_
        for idx, encoded_name in enumerate(encoded_names):
            col = _original_feature(encoded_name, features)
            totals[col] = totals[col] + float(importances[idx])
    contributions = pd.Series(totals)
    abs_contributions = contributions.abs()
    ranked = abs_contributions.sort_values(ascending=False)
    top_columns = list(ranked.index[:top_n])
    reasons = []
    for col in top_columns:
        value = applicant_df.loc[0, col]
        if isinstance(clf, LogisticRegression):
            if contributions[col] >= 0:
                direction = "raises"
            else:
                direction = "lowers"
            text = f"{col} = {value} {direction} the repayment score"
        else:
            text = f"{col} = {value} is a key decision factor"
        reasons.append(text)
    return reasons


def score_applicant(
    model: Pipeline,
    applicant: dict,
    cutoff: float = 0.5,
) -> dict:
    """Score one applicant using the model, business cutoff, and 50% income policy rule."""
    income = max(applicant["yearly_income"], 1)
    loan_pct_income = round(applicant["loan_amount"] / income, 2)
    scored_applicant = dict(applicant)
    scored_applicant["loan_pct_income"] = loan_pct_income
    features = list(model.feature_names_in_)
    applicant_df = _applicant_frame(scored_applicant, features)
    probabilities = predict_repayment_probs(model, applicant_df)
    probability = float(probabilities[0])
    policy_decline = loan_pct_income > POLICY_MAX_LOAN_PCT_INCOME
    if policy_decline:
        decision = "Decline (policy: loan above 50% of income)"
    elif probability >= cutoff:
        decision = "Approve"
    else:
        decision = "Decline"
    top_reasons = reason_codes(model, scored_applicant)
    result = {
        "repayment_probability": round(probability, 3),
        "decision": decision,
        "reasons": top_reasons,
    }
    return result


def reference_model() -> Pipeline:
    """Train the reference credit model used in the opening preview."""
    applications = load_applications()
    cleaned = reference_clean(applications)
    train_df, test_df = split_data(cleaned)
    model, _ = build_model(train_df, test_df, REFERENCE_FEATURES)
    return model


def _result_html(result: dict, cutoff: float) -> str:
    """Format a scoring result as a small HTML summary card."""
    if result["decision"] == "Approve":
        colour = "#1b7a3a"
    else:
        colour = "#a51c30"
    reason_items = []
    for reason in result["reasons"]:
        reason_items.append(f"<li>{reason}</li>")
    reasons_html = "".join(reason_items)
    html = (
        f"<div style='font-size:15px;line-height:1.5'>"
        f"<b>Repayment probability:</b> {result['repayment_probability']:.1%} "
        f"(cutoff {cutoff:.0%})<br>"
        f"<b>Decision:</b> <span style='color:{colour}'><b>{result['decision']}</b></span><br>"
        f"<b>Top reasons:</b><ul>{reasons_html}</ul></div>"
    )
    return html


def launch_demo(model: Pipeline | None = None, cutoff: float = 0.5) -> None:
    """Show an interactive credit-approval system backed by the given model."""
    import ipywidgets as widgets
    from IPython.display import HTML
    from IPython.display import display

    if model is None:
        model = reference_model()
    style = {"description_width": "150px"}
    income = widgets.IntText(value=55_000, description="Yearly income ($)", style=style)
    amount = widgets.IntText(value=10_000, description="Loan amount ($)", style=style)
    age = widgets.IntSlider(value=30, min=20, max=80, description="Age", style=style)
    ownership = widgets.Dropdown(
        options=HOME_OWNERSHIP_OPTIONS,
        value="rent",
        description="Home ownership",
        style=style,
    )
    purpose = widgets.Dropdown(
        options=LOAN_PURPOSE_OPTIONS,
        value="personal",
        description="Loan purpose",
        style=style,
    )
    employment = widgets.IntSlider(value=4, min=0, max=40, description="Employment years", style=style)
    default = widgets.Dropdown(options=["N", "Y"], value="N", description="Past default", style=style)
    button = widgets.Button(description="Evaluate applicant", button_style="danger")
    output = widgets.Output()

    def on_click(_: widgets.Button) -> None:
        """Evaluate the applicant details entered in the credit-approval system."""
        safe_income = max(income.value, 1)
        burden = round(amount.value / safe_income, 2)
        applicant = {
            "yearly_income": income.value,
            "loan_amount": amount.value,
            "loan_pct_income": burden,
            "age": age.value,
            "home_ownership": ownership.value,
            "loan_purpose": purpose.value,
            "employment_years": employment.value,
            "past_default": default.value,
        }
        result = score_applicant(model, applicant, cutoff)
        output.clear_output()
        with output:
            display(HTML(_result_html(result, cutoff)))

    button.on_click(on_click)
    panel = widgets.VBox(
        [income, amount, age, ownership, purpose, employment, default, button, output]
    )
    display(panel)
