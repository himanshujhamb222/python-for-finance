"""Helpers for the credit-risk notebook: data split, model building, parameters, and credit-approval system."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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
MIN_WORKING_START_AGE = 14
DEFAULT_TOP_N = 3
CHART_COLOR = "#a51c30"
PIE_COLORS = ["#1b7a3a", "#a51c30", "#2b5c8f", "#d9822b", "#6c757d"]
DEFAULT_CUTOFFS = np.round(np.arange(0.05, 0.96, 0.05), 2)
DEFAULT_PROFIT_ON_GOOD = 0.15
DEFAULT_LOSS_ON_DEFAULT = 0.60

SAMPLE_APPLICANTS = {
    "Alex": {
        "yearly_income": 60_000,
        "loan_amount": 8_000,
        "age": 34,
        "home_ownership": "mortgage",
        "loan_purpose": "home_improvement",
        "employment_years": 8,
        "past_default": "N",
    },
    "Ben": {
        "yearly_income": 25_000,
        "loan_amount": 15_000,
        "age": 23,
        "home_ownership": "rent",
        "loan_purpose": "personal",
        "employment_years": 1,
        "past_default": "N",
    },
    "Chris": {
        "yearly_income": 30_000,
        "loan_amount": 10_000,
        "age": 26,
        "home_ownership": "rent",
        "loan_purpose": "debt_consolidation",
        "employment_years": 1,
        "past_default": "Y",
    },
}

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
CURRENCY_COLUMNS = {
    "yearly_income",
    "loan_amount",
}
REFERENCE_COLUMNS = [
    ("age", "Age in years", "Yes"),
    ("yearly_income", "Yearly income (USD)", "Yes"),
    ("home_ownership", "rent, mortgage, own, other", "Yes"),
    ("employment_years", "Years in current job", "Yes"),
    ("loan_purpose", "Reason for the loan", "Yes"),
    ("loan_amount", "Loan requested (USD)", "Yes"),
    ("loan_pct_income", "Loan divided by yearly income", "Yes"),
    ("past_default", "Missed a past loan (Y or N)", "Yes"),
    ("loan_grade", "Bank risk grade (A-G)", "?"),
    ("interest_rate", "Interest rate offered (%)", "?"),
    ("repaid", "Paid back (1 = yes, 0 = no)", "Only later"),
]


def _format_reference_value(column: str, applicant: dict) -> str:
    """Format one column value of a sample applicant for the reference table."""
    if column == TARGET:
        return "?"
    if column == "loan_pct_income":
        income = max(applicant["yearly_income"], 1)
        ratio = applicant["loan_amount"] / income
        return f"{ratio:.2f}"
    if column not in applicant:
        return "—"
    value = applicant[column]
    if column in CURRENCY_COLUMNS:
        return f"{value:,}"
    return str(value)


def reference_data() -> pd.DataFrame:
    """Return the column guide and sample applicants as a clean DataFrame."""
    rows = []
    for column, meaning, known in REFERENCE_COLUMNS:
        row = {
            "Column": column,
            "Meaning": meaning,
            "Known when applying?": known,
        }
        for name, applicant in SAMPLE_APPLICANTS.items():
            row[name] = _format_reference_value(column, applicant)
        rows.append(row)
    table = pd.DataFrame(rows)
    return table


def load_applications(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the credit applications dataset from CSV."""
    applications = pd.read_csv(csv_path)
    return applications


def reference_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and impossible employment lengths for the preview model."""
    deduped = df.drop_duplicates()
    max_employment = deduped["age"] - MIN_WORKING_START_AGE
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


def count_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Count repaid and defaulted loans with percentage shares."""
    counts = df[TARGET].value_counts()
    repaid_count = int(counts.get(1, 0))
    default_count = int(counts.get(0, 0))
    total = max(repaid_count + default_count, 1)
    rows = [
        {
            "outcome": "Repaid (1)",
            "count": repaid_count,
            "share_pct": round(100.0 * repaid_count / total, 1),
        },
        {
            "outcome": "Defaulted (0)",
            "count": default_count,
            "share_pct": round(100.0 * default_count / total, 1),
        },
    ]
    result = pd.DataFrame(rows)
    return result


def repayment_rate_by(
    df: pd.DataFrame,
    column: str,
    sort: bool = False,
) -> pd.DataFrame:
    """Calculate the repayment rate for each group in a column."""
    grouped = df.groupby(column, observed=True)
    rates = grouped[TARGET].mean()
    rounded_rates = rates.round(3)
    table = rounded_rates.reset_index()
    table.columns = [column, "repayment_rate"]
    if sort:
        table = table.sort_values("repayment_rate")
        table = table.reset_index(drop=True)
    return table


def default_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Calculate the default rate for each group in a column."""
    grouped = df.groupby(column, observed=True)
    repaid_rates = grouped[TARGET].mean()
    default_rates = 1.0 - repaid_rates
    rounded_rates = default_rates.round(2)
    table = rounded_rates.reset_index()
    table.columns = [column, "default_rate"]
    return table


def _string_labels(series: pd.Series) -> list[str]:
    """Convert a pandas Series into plain string labels for plotting."""
    labels = []
    for item in series:
        labels.append(str(item))
    return labels


def _draw_horizontal_bars(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
) -> None:
    """Draw a sorted horizontal bar chart for signed or wide-label values."""
    ordered = df.sort_values(y)
    labels = _string_labels(ordered[x])
    values = ordered[y].to_numpy()
    height = max(3.0, 0.35 * len(labels) + 1.0)
    plt.figure(figsize=(7, height))
    plt.barh(labels, values, color=CHART_COLOR)
    if float(np.min(values)) < 0:
        plt.axvline(0, color="black", linewidth=1)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    chart_type: str = "bar",
    title: str = "",
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    """Plot two DataFrame columns as a bar, line, or pie chart."""
    kind = chart_type.lower().strip()
    if x not in df.columns or y not in df.columns:
        raise ValueError(f"Columns '{x}' and '{y}' must exist in the DataFrame.")
    x_label = xlabel if xlabel is not None else x
    y_label = ylabel if ylabel is not None else y
    chart_title = title if title else f"{y} by {x}"
    y_values = df[y].to_numpy(dtype=float)
    min_y = float(np.min(y_values))
    max_y = float(np.max(y_values))
    if kind == "barh" or (kind == "bar" and min_y < 0):
        _draw_horizontal_bars(df, x, y, chart_title, y_label)
        return
    labels = _string_labels(df[x])
    if kind == "bar":
        plt.figure(figsize=(6, 3.5))
        plt.bar(labels, y_values, color=CHART_COLOR)
        if min_y >= 0 and max_y <= 1.0:
            plt.ylim(0, 1)
        longest = max(len(label) for label in labels)
        if longest > 10 or len(labels) >= 5:
            plt.xticks(rotation=25, ha="right")
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(chart_title)
        plt.tight_layout()
        plt.show()
        return
    if kind == "line":
        plt.figure(figsize=(6, 3.5))
        if pd.api.types.is_numeric_dtype(df[x]):
            x_values = df[x].to_numpy()
        else:
            x_values = labels
        plt.plot(x_values, y_values, color=CHART_COLOR, marker="o", linewidth=2)
        if min_y >= 0 and max_y <= 1.0:
            plt.ylim(0, 1)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(chart_title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        return
    if kind == "pie":
        plt.figure(figsize=(5, 4))
        colors = PIE_COLORS[: len(labels)]
        plt.pie(
            y_values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
        )
        plt.axis("equal")
        plt.title(chart_title)
        plt.tight_layout()
        plt.show()
        return
    raise ValueError("chart_type must be 'bar', 'line', or 'pie'")


def add_to_leaderboard(
    board: list,
    model_type: str,
    features: list[str],
    accuracy: float,
) -> pd.DataFrame:
    """Record one model run and return the leaderboard sorted by Accuracy (ROC-AUC)."""
    feature_text = ", ".join(features)
    row = {
        "model": model_type,
        "features": feature_text,
        "n_features": len(features),
        "accuracy (ROC-AUC)": accuracy,
    }
    board.append(row)
    table = pd.DataFrame(board)
    sorted_table = table.sort_values("accuracy (ROC-AUC)", ascending=False)
    result = sorted_table.reset_index(drop=True)
    return result


def business_confusion(
    y_true: pd.Series,
    probs: np.ndarray,
    cutoff: float,
) -> pd.DataFrame:
    """Count the four bank decision outcomes at one approval cutoff."""
    approve = probs >= cutoff
    repaid = y_true.to_numpy() == 1
    good_approved = int((approve & repaid).sum())
    wrong_approvals = int((approve & ~repaid).sum())
    wrong_rejections = int((~approve & repaid).sum())
    bad_declined = int((~approve & ~repaid).sum())
    rows = [
        {"outcome": "Good loans approved (earn interest)", "loans": good_approved},
        {"outcome": "Wrong approvals (unpaid defaults)", "loans": wrong_approvals},
        {"outcome": "Wrong rejections (good customers lost)", "loans": wrong_rejections},
        {"outcome": "Bad loans declined (loss avoided)", "loans": bad_declined},
    ]
    result = pd.DataFrame(rows)
    return result


def expected_profit(
    y_true: pd.Series,
    probs: np.ndarray,
    amounts: pd.Series,
    cutoff: float,
    profit_on_good: float = DEFAULT_PROFIT_ON_GOOD,
    loss_on_default: float = DEFAULT_LOSS_ON_DEFAULT,
) -> float:
    """Calculate total bank profit in dollars at one approval cutoff."""
    approve = probs >= cutoff
    repaid = y_true.to_numpy() == 1
    amount_values = amounts.to_numpy()
    good_loans = approve & repaid
    bad_loans = approve & ~repaid
    gains = amount_values * profit_on_good * good_loans
    losses = amount_values * loss_on_default * bad_loans
    total_profit = float(gains.sum() - losses.sum())
    return total_profit


def profit_curve(
    y_true: pd.Series,
    probs: np.ndarray,
    amounts: pd.Series,
    profit_on_good: float = DEFAULT_PROFIT_ON_GOOD,
    loss_on_default: float = DEFAULT_LOSS_ON_DEFAULT,
    cutoffs: np.ndarray = DEFAULT_CUTOFFS,
) -> pd.DataFrame:
    """Calculate expected bank profit ($m) for every candidate cutoff."""
    rows = []
    for cutoff in cutoffs:
        dollars = expected_profit(
            y_true,
            probs,
            amounts,
            float(cutoff),
            profit_on_good,
            loss_on_default,
        )
        row = {
            "cutoff": float(cutoff),
            "profit_m": round(dollars / 1e6, 2),
        }
        rows.append(row)
    result = pd.DataFrame(rows)
    return result


def best_cutoff_from(profits_df: pd.DataFrame) -> float:
    """Find the cutoff with the highest expected profit and print a summary."""
    best_index = int(profits_df["profit_m"].idxmax())
    best_cutoff = float(profits_df.loc[best_index, "cutoff"])
    best_profit = float(profits_df.loc[best_index, "profit_m"])
    print(f"Best cutoff: {best_cutoff} | Expected bank profit: ${best_profit:.2f}m")
    return best_cutoff


def score_applicants(
    model: Pipeline,
    applicants: dict,
    cutoff: float,
) -> pd.DataFrame:
    """Score a dictionary of named applicants and return a summary table."""
    rows = []
    for name, details in applicants.items():
        result = score_applicant(model, details, cutoff)
        prob_pct = f"{result['repayment_probability']:.1%}"
        reasons_text = "; ".join(result["reasons"])
        row = {
            "applicant": name,
            "repayment_prob": prob_pct,
            "decision": result["decision"],
            "top_reasons": reasons_text,
        }
        rows.append(row)
    summary = pd.DataFrame(rows)
    return summary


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
    result_view = widgets.HTML(value="")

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
        result_view.value = _result_html(result, cutoff)

    button.on_click(on_click)
    panel = widgets.VBox(
        [income, amount, age, ownership, purpose, employment, default, button, result_view]
    )
    display(panel)
