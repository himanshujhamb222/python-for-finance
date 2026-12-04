"""Generate the student and solutions versions of notebooks 00 and 04 from one source.

Outputs: 00_python_refresher.ipynb, 00_python_refresher_solutions.ipynb,
         04_credit.ipynb, 04_credit_solutions.ipynb

After generating, execute the solutions notebooks in place with nbconvert so they keep
their outputs as checkpoints; student notebooks ship without outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import nbformat

REPO_DIR = Path(__file__).resolve().parents[1]
STUDENT_STUB = "# TODO: write your answer here"
SETUP_CODE = """
# Colab setup
import os
import sys

if "google.colab" in str(get_ipython()):
    repo_dir = "/content/python-for-finance"
    if not os.path.exists(repo_dir):
        !git clone https://github.com/himanshujhamb222/python-for-finance.git /content/python-for-finance
    else:
        !git -C /content/python-for-finance pull --ff-only
    %cd /content/python-for-finance
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
"""


@dataclass
class TryIt:
    """A practice cell: scaffolded TODO stub for students, complete answer for solutions."""

    solution: str
    stub: str = STUDENT_STUB


def md(text: str) -> nbformat.NotebookNode:
    """Create a markdown cell from an indented block."""
    return nbformat.v4.new_markdown_cell(dedent(text).strip())


def code(text: str) -> nbformat.NotebookNode:
    """Create a code cell from an indented block."""
    return nbformat.v4.new_code_cell(dedent(text).strip())


def section(
    title: str,
    task: str,
    code_blocks: str | list[str],
    fundamentals: str | None = None,
    question: str | None = None,
    tryit: TryIt | None = None,
    reference_data: str | None = None,
) -> list:
    """Build one collapsible concept block with standalone headings."""
    cells = [md(f"## {title}")]
    if reference_data is not None:
        cells.append(md("### Reference data"))
        cells.append(md(reference_data))
    cells.append(md("### Task"))
    cells.append(md(task))
    if fundamentals is not None:
        cells.append(md("### Fundamentals"))
        cells.append(md(fundamentals))
    cells.append(md("### Code"))
    if isinstance(code_blocks, str):
        blocks = [code_blocks]
    else:
        blocks = code_blocks
    for block in blocks:
        cells.append(code(block))
    if question is not None:
        cells.append(md("### Question"))
        cells.append(md(question))
    if tryit is not None:
        cells.append(tryit)
    return cells


def render(cells: list, solutions: bool) -> nbformat.NotebookNode:
    """Turn a cell list into a notebook, resolving TryIt cells for the chosen version."""
    notebook = nbformat.v4.new_notebook()
    for cell in cells:
        if isinstance(cell, TryIt):
            source = cell.solution if solutions else cell.stub
            notebook.cells.append(code(source))
        else:
            notebook.cells.append(cell)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    return notebook


def answer(bullets: str, answer_code: str, explanation: str) -> str:
    """Question bullets followed by a Colab-safe click-to-reveal answer block."""
    code_block = ""
    if answer_code:
        code_block = f"```python\n{dedent(answer_code).strip()}\n```\n\n"
    text = (
        f"{dedent(bullets).strip()}\n\n"
        "<details>\n<summary><b>Click to reveal answer</b></summary>\n\n"
        f"{code_block}"
        f"{dedent(explanation).strip()}\n\n"
        "</details>"
    )
    return text


# ---------------------------------------------------------------------------
# 00 Python refresher
# ---------------------------------------------------------------------------


def refresher_cells() -> list:
    """All cells of the Python refresher aligned to 04_credit.ipynb."""
    cells = [
        code(SETUP_CODE),
        md(
            """
            # 0. Python Refresher for the Credit Project

            | Item | Details |
            | :--- | :--- |
            | **Scope** | All Python, pandas, NumPy, and plotting basics used in `04_credit.ipynb` |
            | **Data** | `data/credit_applications.csv` (32,581 US loans, `$`) |
            """
        ),
        md("## Setup: libraries and file path"),
        md("### Code"),
        code(
            """
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd

            DATA_PATH = "data/credit_applications.csv"
            """
        ),
    ]

    # 1. Reading a CSV
    cells += section(
        "Reading a CSV",
        "Load the CSV file and check its shape, columns, and first rows.",
        [
            """
            # load CSV and check size and column names
            applications = pd.read_csv(DATA_PATH)
            print(applications.shape)
            print(len(applications))
            print(list(applications.columns))
            """,
            """
            # preview first 5 rows
            applications.head()
            """,
        ],
        fundamentals="""
        | Code | What it returns |
        | :--- | :--- |
        | `pd.read_csv(path)` | DataFrame table from a CSV file |
        | `.shape` / `len(df)` | `(rows, columns)` / row count |
        | `.head(n)` / `.tail(n)` | First `n` / last `n` rows |
        | `list(df.columns)` | List of column names |
        """,
        question=answer(
            "- Show the last 3 applications.",
            "applications.tail(3)",
            "- Output: rows `32578`, `32579`, and `32580`.",
        ),
        tryit=TryIt(
            solution="applications.tail(3)",
            stub="""
            # TODO: replace head with tail for the last 3 rows
            last_rows = applications.head(3)
            last_rows
            """,
        ),
    )

    # 2. f-strings and numbers
    cells += section(
        "f-strings and numbers",
        "Format counts, dollar amounts, and percentages in labelled text.",
        [
            """
            # underscores act as visual commas in large numbers
            income_cap = 500_000
            n_rows = applications.shape[0]
            n_cols = applications.shape[1]
            print(f"Applications: {n_rows:,} rows, {n_cols} columns")
            print(f"Income cap: ${income_cap:,}")
            """,
        ],
        fundamentals="""
        | Syntax | Output format |
        | :--- | :--- |
        | `500_000` | Readable integer (`500000`) |
        | `{val:,}` | Thousands commas (`32,581`) |
        | `{share:.1%}` | 1-decimal percentage (`78.2%`) |
        | `{val:.2f}` | 2-decimal float (`2.67`) |
        """,
        question=answer(
            "- Print repaid share with 1 decimal.",
            """
            repaid_share = applications["repaid"].mean()
            print(f"Repaid: {repaid_share:.1%}")
            """,
            "- Output: `Repaid: 78.2%`.",
        ),
        tryit=TryIt(
            solution="""
            repaid_share = applications["repaid"].mean()
            print(f"Repaid: {repaid_share:.1%}")
            """,
            stub="""
            # TODO: replace 0 with applications["repaid"].mean()
            repaid_share = 0
            print(f"Repaid: {repaid_share:.1%}")
            """,
        ),
    )

    # 3. Selecting, counting, and adding columns
    cells += section(
        "Selecting, counting, and adding columns",
        "Select columns, count categories, sort values, and add a derived column.",
        [
            """
            # select one column and compute summary stats
            incomes = applications["yearly_income"]
            median_income = incomes.median()
            largest_income = incomes.max()
            print(f"Median: ${median_income:,.0f}, Max: ${largest_income:,.0f}")
            """,
            """
            # count values in one column and preview a subset
            outcome_counts = applications["repaid"].value_counts()
            print(outcome_counts)

            preview_cols = ["age", "yearly_income", "repaid"]
            subset = applications[preview_cols].copy()
            subset["monthly_income"] = subset["yearly_income"] / 12
            subset.head(3)
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `df["col"]` / `df[cols]` | Select one column / multiple columns |
        | `.value_counts()` / `.sort_values()` | Count each category / sort ascending |
        | `df["new"] = ...` | Add or overwrite a column |
        """,
        question=answer(
            """
            - Count rows for each `loan_purpose`.
            - Sort counts from lowest to highest.
            """,
            """
            purpose_counts = applications["loan_purpose"].value_counts()
            sorted_counts = purpose_counts.sort_values()
            print(sorted_counts)
            """,
            "- Output: `home_improvement` lowest (`3,605`), `education` highest (`6,453`).",
        ),
        tryit=TryIt(
            solution="""
            purpose_counts = applications["loan_purpose"].value_counts()
            sorted_counts = purpose_counts.sort_values()
            print(sorted_counts)
            """,
            stub="""
            # TODO: replace "repaid" with "loan_purpose"
            purpose_counts = applications["repaid"].value_counts()
            sorted_counts = purpose_counts.sort_values()
            print(sorted_counts)
            """,
        ),
    )

    # 4. Filtering and boolean logic
    cells += section(
        "Filtering and boolean logic",
        "Filter rows with comparisons and combine conditions using `&` and `~`.",
        [
            """
            # create True/False masks
            is_big_loan = applications["loan_amount"] > 20_000
            has_default = applications["past_default"] == "Y"
            """,
            """
            # combine conditions with & (AND) and count True rows with .sum()
            big_loans = applications[is_big_loan]
            big_and_default = is_big_loan & has_default
            print(f"Loans above $20,000: {len(big_loans):,}")
            print(f"Big loans with past default: {big_and_default.sum():,}")
            """,
        ],
        fundamentals="""
        | Operator | Meaning |
        | :--- | :--- |
        | `>`, `==` | Compare each row to a value |
        | `&` | Both conditions are `True` (AND) |
        | `~` | Flip `True` and `False` (NOT) |
        | `.sum()` | Count how many rows are `True` |
        """,
        question=answer(
            "- Count loans above $20,000 without `past_default`.",
            """
            big_and_clean = is_big_loan & ~has_default
            print(f"Big loans without past default: {big_and_clean.sum():,}")
            """,
            "- Output: `Big loans without past default: 1,643`.",
        ),
        tryit=TryIt(
            solution="""
            big_and_clean = is_big_loan & ~has_default
            print(f"Big loans without past default: {big_and_clean.sum():,}")
            """,
            stub="""
            # TODO: negate has_default using ~
            big_and_clean = is_big_loan & has_default
            print(f"Big loans without past default: {big_and_clean.sum():,}")
            """,
        ),
    )

    # 5. Cleaning basics
    cells += section(
        "Cleaning basics",
        "Check missing values and duplicates, drop columns, and cap extreme numbers.",
        [
            """
            # count missing values and exact duplicates
            is_missing = applications.isna()
            missing_counts = is_missing.sum()
            only_missing = missing_counts[missing_counts > 0]
            is_duplicate = applications.duplicated()
            duplicate_count = is_duplicate.sum()
            print(only_missing)
            print(f"Exact duplicates: {duplicate_count}")
            """,
            """
            # drop duplicates and remove two columns on a copy
            deduped = applications.drop_duplicates()
            trimmed = deduped.drop(columns=["loan_grade", "interest_rate"])
            print(f"After drop_duplicates: {len(deduped):,} rows")
            print(f"Remaining columns: {len(trimmed.columns)}")
            """,
        ],
        fundamentals="""
        | Method | What it does |
        | :--- | :--- |
        | `.isna().sum()` | Count missing values per column |
        | `.duplicated()` / `.drop_duplicates()` | Flag / remove identical rows |
        | `.clip(upper=cap)` | Cap values above `cap` |
        | `.drop(columns=cols)` / `.copy()` | Remove columns / make safe copy |
        """,
        question=answer(
            """
            - Cap `yearly_income` at `500_000` on copy.
            - Print the new maximum income.
            """,
            """
            capped_df = applications.copy()
            capped_df["yearly_income"] = capped_df["yearly_income"].clip(upper=500_000)
            new_max = capped_df["yearly_income"].max()
            print(f"New max income: ${new_max:,}")
            """,
            "- Output: `New max income: $500,000`.",
        ),
        tryit=TryIt(
            solution="""
            capped_df = applications.copy()
            capped_df["yearly_income"] = capped_df["yearly_income"].clip(upper=500_000)
            new_max = capped_df["yearly_income"].max()
            print(f"New max income: ${new_max:,}")
            """,
            stub="""
            capped_df = applications.copy()
            # TODO: replace 10_000_000 with 500_000
            capped_df["yearly_income"] = capped_df["yearly_income"].clip(upper=10_000_000)
            new_max = capped_df["yearly_income"].max()
            print(f"New max income: ${new_max:,}")
            """,
        ),
    )

    # 6. Binning with pd.cut
    cells += section(
        "Binning with pd.cut",
        "Group a numeric column into ordered bands using `pd.cut`.",
        [
            """
            # place loan_amount into 3 ordered bands
            loan_bins = [0, 5_000, 15_000, 35_000]
            loan_labels = ["<=5k", "5k-15k", "15k+"]
            loan_bands = pd.cut(applications["loan_amount"], loan_bins, labels=loan_labels)
            band_counts = loan_bands.value_counts()
            sorted_counts = band_counts.sort_index()
            print(sorted_counts)
            """,
        ],
        fundamentals="""
        | Argument | Purpose |
        | :--- | :--- |
        | `bins` | Ordered cutoff edges (`N + 1` numbers) |
        | `labels` | Names for the `N` bands |
        """,
        question=answer(
            """
            - Bin `age` into four age bands.
            - Count applicants in each age band.
            """,
            """
            age_bins = [0, 25, 35, 50, 150]
            age_labels = ["<=25", "26-35", "36-50", "51+"]
            age_bands = pd.cut(applications["age"], age_bins, labels=age_labels)
            age_counts = age_bands.value_counts()
            print(age_counts.sort_index())
            """,
            "- Output: `<=25: 15,354`, `26-35: 13,763`, `36-50: 3,181`, `51+: 283`.",
        ),
        tryit=TryIt(
            solution="""
            age_bins = [0, 25, 35, 50, 150]
            age_labels = ["<=25", "26-35", "36-50", "51+"]
            age_bands = pd.cut(applications["age"], age_bins, labels=age_labels)
            age_counts = age_bands.value_counts()
            print(age_counts.sort_index())
            """,
            stub="""
            # TODO: bin applications["age"] using [0, 25, 35, 50, 150]
            age_bins = [0, 30, 150]
            age_labels = ["<=30", "31+"]
            age_bands = pd.cut(applications["age"], age_bins, labels=age_labels)
            age_counts = age_bands.value_counts()
            print(age_counts.sort_index())
            """,
        ),
    )

    # 7. groupby and mean
    cells += section(
        "groupby and mean",
        "Compute the repayment rate for each group in a column.",
        [
            """
            # group by past_default and compute repaid share
            by_default = applications.groupby("past_default", observed=True)
            repaid_by_default = by_default["repaid"].mean()
            rounded_rates = repaid_by_default.round(3)
            print(rounded_rates)
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `.groupby(col, observed=True)` | Split rows by each category or band |
        | `["repaid"].mean()` | Share of `1`s in a `0/1` column |
        """,
        question=answer(
            """
            - Compute repayment rate by `home_ownership`.
            - Sort rates from lowest to highest.
            """,
            """
            by_home = applications.groupby("home_ownership", observed=True)
            raw_rates = by_home["repaid"].mean()
            rounded_home = raw_rates.round(3)
            home_rates = rounded_home.sort_values()
            print(home_rates)
            """,
            "- Output: `rent 0.684`, `other 0.692`, `mortgage 0.874`, `own 0.925`.",
        ),
        tryit=TryIt(
            solution="""
            by_home = applications.groupby("home_ownership", observed=True)
            raw_rates = by_home["repaid"].mean()
            rounded_home = raw_rates.round(3)
            home_rates = rounded_home.sort_values()
            print(home_rates)
            """,
            stub="""
            # TODO: replace "past_default" with "home_ownership"
            by_home = applications.groupby("past_default", observed=True)
            raw_rates = by_home["repaid"].mean()
            rounded_home = raw_rates.round(3)
            home_rates = rounded_home.sort_values()
            print(home_rates)
            """,
        ),
    )

    # 8. Lists
    cells += section(
        "Lists",
        "Store feature names in a list, slice items, append, and join into text.",
        [
            """
            # store column names in a list
            FEATURES = ["yearly_income", "loan_amount", "loan_pct_income", "past_default"]
            print(f"Count: {len(FEATURES)}")
            print(f"First two: {FEATURES[:2]}")
            """,
            """
            # append to a copy and join into one string
            items = list(FEATURES)
            items.append("age")
            summary_text = ", ".join(items)
            print(summary_text)
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `a + b` / `.append(x)` | Combine lists / add one item |
        | `items[:n]` | First `n` items (slice) |
        | `", ".join(items)` | Join strings into one text |
        """,
        question=answer(
            """
            - Add `"age"` to `FEATURES` as `bigger_features`.
            - Join `bigger_features` with `", "`.
            """,
            """
            bigger_features = FEATURES + ["age"]
            print(", ".join(bigger_features))
            """,
            "- Output: `yearly_income, loan_amount, loan_pct_income, past_default, age`.",
        ),
        tryit=TryIt(
            solution="""
            bigger_features = FEATURES + ["age"]
            print(", ".join(bigger_features))
            """,
            stub="""
            # TODO: add ["age"] to FEATURES
            bigger_features = FEATURES
            print(", ".join(bigger_features))
            """,
        ),
    )

    # 9. Dictionaries
    cells += section(
        "Dictionaries",
        "Store one applicant and a nested table of applicants in dictionaries.",
        [
            """
            # one applicant as key-value pairs
            applicant = {
                "yearly_income": 55_000,
                "loan_amount": 10_000,
                "past_default": "N",
            }
            print(f"Loan amount: ${applicant['loan_amount']:,}")
            """,
            """
            # nested dictionary and list of dicts -> DataFrame table
            sample_applicants = {
                "Asha": {"yearly_income": 60_000, "loan_amount": 8_000},
                "Ben": {"yearly_income": 25_000, "loan_amount": 15_000},
            }
            print(f"Asha loan: ${sample_applicants['Asha']['loan_amount']:,}")

            rows = [
                {"name": "Asha", "loan_amount": 8_000},
                {"name": "Ben", "loan_amount": 15_000},
            ]
            pd.DataFrame(rows)
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `{key: value}` | Map named keys to values |
        | `d[key]` / `d[key] = val` | Read or set one entry |
        | `d[outer][inner]` | Look up a nested value |
        """,
        question=answer(
            """
            - Add `"age": 30` to `applicant`.
            - Print the updated dictionary.
            """,
            """
            applicant["age"] = 30
            print(applicant)
            """,
            "- Output: dictionary with 4 keys including `'age': 30`.",
        ),
        tryit=TryIt(
            solution="""
            applicant["age"] = 30
            print(applicant)
            """,
            stub="""
            # TODO: change 0 to 30
            applicant["age"] = 0
            print(applicant)
            """,
        ),
    )

    # 10. for loops and .items()
    cells += section(
        "for loops and .items()",
        "Loop over a list and over key-value pairs in a dictionary.",
        [
            """
            # loop over a list
            for col in FEATURES:
                print(col)
            """,
            """
            # loop over dictionary key-value pairs with .items()
            for key, value in applicant.items():
                print(f"{key}: {value}")
            """,
        ],
        fundamentals="""
        | Code | What it loops through |
        | :--- | :--- |
        | `for x in items:` | Each item in a list or array |
        | `for k, v in d.items():` | Each `(key, value)` pair in a dict |
        """,
        question=answer(
            """
            - Loop over `sample_applicants` using `.items()`.
            - Print each name and `loan_amount`.
            """,
            """
            for name, profile in sample_applicants.items():
                loan = profile["loan_amount"]
                print(f"{name}: ${loan:,}")
            """,
            "- Output: `Asha: $8,000` and `Ben: $15,000`.",
        ),
        tryit=TryIt(
            solution="""
            for name, profile in sample_applicants.items():
                loan = profile["loan_amount"]
                print(f"{name}: ${loan:,}")
            """,
            stub="""
            # TODO: read profile["loan_amount"] inside the loop
            for name, profile in sample_applicants.items():
                loan = 0
                print(f"{name}: ${loan:,}")
            """,
        ),
    )

    # 11. Functions
    cells += section(
        "Functions",
        "Write a function with a keyword argument that returns two unpacked values.",
        [
            '''
            def loan_summary(
                loan_amount: float,
                yearly_income: float,
                digits: int = 2,
            ) -> tuple[float, bool]:
                """Return loan burden share and whether it exceeds 50% of income."""
                share = round(loan_amount / yearly_income, digits)
                above_limit = share > 0.50
                return share, above_limit
            ''',
            """
            # unpack two return values and pass a keyword argument
            burden, is_over_limit = loan_summary(10_000, 55_000, digits=3)
            print(f"Burden: {burden:.1%}, over 50% limit: {is_over_limit}")
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `def f(x, opt=val):` | Define function with optional keyword default |
        | `return a, b` | Send two values back |
        | `x, y = f(...)` | Unpack two returned values |
        """,
        question=answer(
            """
            - Call `loan_summary` on `applicant` dict.
            - Print both returned values.
            """,
            """
            share, over_limit = loan_summary(
                applicant["loan_amount"],
                applicant["yearly_income"],
            )
            print(f"Applicant burden: {share:.0%}, over 50% limit: {over_limit}")
            """,
            "- Output: `Applicant burden: 18%, over 50% limit: False`.",
        ),
        tryit=TryIt(
            solution="""
            share, over_limit = loan_summary(
                applicant["loan_amount"],
                applicant["yearly_income"],
            )
            print(f"Applicant burden: {share:.0%}, over 50% limit: {over_limit}")
            """,
            stub="""
            # TODO: replace 0 and 1 with values from applicant
            share, over_limit = loan_summary(0, 1)
            print(f"Applicant burden: {share:.0%}, over 50% limit: {over_limit}")
            """,
        ),
    )

    # 12. NumPy basics
    cells += section(
        "NumPy basics",
        "Build a cutoff grid with `np.arange`, convert a column with `.to_numpy()`, and find the best index with `.idxmax()`.",
        [
            """
            # create evenly spaced cutoffs and slice the first 5
            cutoffs = np.round(np.arange(0.10, 0.91, 0.10), 2)
            print("First 5 cutoffs:", cutoffs[:5])
            """,
            """
            # convert Series to NumPy array and inspect scores with .iloc and .idxmax()
            repaid_arr = applications["repaid"].to_numpy()
            print("First 5 values:", repaid_arr[:5])

            scores = pd.Series({0.50: 1.8, 0.75: 2.67, 0.85: 2.1})
            first_score = scores.iloc[0]
            best_cutoff = float(scores.idxmax())
            print(f"First score: {first_score}, best cutoff: {best_cutoff}")
            """,
        ],
        fundamentals="""
        | Code | What it does |
        | :--- | :--- |
        | `np.arange(start, stop, step)` | Evenly spaced array of numbers |
        | `np.round(arr, n)` | Round every element to `n` decimals |
        | `.to_numpy()` | Convert pandas Series to NumPy array |
        | `.idxmax()` | Return the label of the largest value |
        """,
        question=answer(
            """
            - Build cutoffs from `0.20` to `0.80`.
            - Step by `0.20` and print them.
            """,
            """
            grid = np.round(np.arange(0.20, 0.81, 0.20), 2)
            print(grid)
            """,
            "- Output: `[0.2 0.4 0.6 0.8]`.",
        ),
        tryit=TryIt(
            solution="""
            grid = np.round(np.arange(0.20, 0.81, 0.20), 2)
            print(grid)
            """,
            stub="""
            # TODO: set start=0.20, stop=0.81, step=0.20
            grid = np.round(np.arange(0.10, 0.51, 0.10), 2)
            print(grid)
            """,
        ),
    )

    # 13. Basic charts with matplotlib
    cells += section(
        "Basic charts with matplotlib",
        "Draw a bar chart for categories and a line chart for an ordered trend.",
        [
            """
            # bar chart for unordered categories
            plt.figure(figsize=(5, 3))
            plt.bar(rounded_rates.index, rounded_rates.values, color="#a51c30")
            plt.ylim(0, 1)
            plt.ylabel("Repayment rate")
            plt.title("Repayment rate by past default")
            plt.show()
            """,
            """
            # line chart for an ordered grid
            plt.figure(figsize=(5, 3))
            plt.plot(scores.index, scores.values, color="#a51c30", marker="o")
            plt.axvline(best_cutoff, color="black", linestyle="--")
            plt.xlabel("Cutoff")
            plt.ylabel("Profit ($m)")
            plt.title("Sample profit curve")
            plt.grid(True, alpha=0.3)
            plt.show()
            """,
        ],
        fundamentals="""
        | Function | When to use |
        | :--- | :--- |
        | `plt.bar` / `plt.barh` | Compare unordered categories |
        | `plt.plot` | Show trend across ordered numbers or bands |
        | `plt.title`, `plt.ylabel`, `plt.show` | Label and display the chart |
        """,
        question=answer(
            """
            - Plot `home_rates` using `plt.barh`.
            - Add a title and call `plt.show()`.
            """,
            """
            plt.figure(figsize=(5, 3))
            plt.barh(home_rates.index, home_rates.values, color="#a51c30")
            plt.xlim(0, 1)
            plt.xlabel("Repayment rate")
            plt.title("Repayment rate by home ownership")
            plt.show()
            """,
            "- Output: horizontal bar chart from `rent` (0.684) to `own` (0.925).",
        ),
        tryit=TryIt(
            solution="""
            plt.figure(figsize=(5, 3))
            plt.barh(home_rates.index, home_rates.values, color="#a51c30")
            plt.xlim(0, 1)
            plt.xlabel("Repayment rate")
            plt.title("Repayment rate by home ownership")
            plt.show()
            """,
            stub="""
            # TODO: replace rounded_rates with home_rates and bar with barh
            plt.figure(figsize=(5, 3))
            plt.bar(rounded_rates.index, rounded_rates.values, color="#a51c30")
            plt.title("Repayment rate")
            plt.show()
            """,
        ),
    )

    cells += [
        md("## Next"),
        md("- Return to `04_credit.ipynb` and start **Part 1**."),
    ]
    return cells


# ---------------------------------------------------------------------------
# 04 Credit-risk project
# ---------------------------------------------------------------------------

def credit_cells() -> list:
    """All cells of the credit-risk project notebook."""
    cells = [
        code(SETUP_CODE + '\nprint("Environment ready!")'),
        md(
            """
            ### 4. Bank Loan Approval (Credit Risk)

            | Item | Details |
            | :--- | :--- |
            | **Problem** | Predict loan repayment. Should the bank approve the loan? |
            | **Dataset** | `data/credit_applications.csv`. 32,581 US loan records |
            | **Target** | `repaid` <br> `1` = Loan Repaid, `0` = Loan Defaulted |
            """
        ),
        md("## Preview: credit-approval system"),
        md("### Reference data"),
        md(
            """
            | Column | Meaning | Known when applying? | Asha | Ben | Chris |
            | :--- | :--- | :--- | :--- | :--- | :--- |
            | `age` | Age in years | Yes | 34 | 23 | 26 |
            | `yearly_income` | Yearly income (USD) | Yes | 60,000 | 25,000 | 30,000 |
            | `home_ownership` | `rent`, `mortgage`, `own`, `other` | Yes | `mortgage` | `rent` | `rent` |
            | `employment_years` | Years in current job | Yes | 8 | 1 | 1 |
            | `loan_purpose` | Reason for the loan | Yes | `home_improvement` | `personal` | `debt_consolidation` |
            | `loan_amount` | Loan requested (USD) | Yes | 8,000 | 15,000 | 10,000 |
            | `loan_pct_income` | Loan divided by yearly income | Yes | 0.13 | 0.60 | 0.33 |
            | `past_default` | Missed a past loan (`Y` or `N`) | Yes | `N` | `N` | `Y` |
            | `loan_grade` | Bank risk grade (`A`–`G`) | ? | — | — | — |
            | `interest_rate` | Interest rate offered (`%`) | ? | — | — | — |
            | `repaid` | Paid back (`1` yes, `0` no) | Only later | ? | ? | ? |
            """
        ),
        md("### Code"),
        code(
            """
            from credit_helpers import launch_demo

            launch_demo()
            """
        ),
        md("## Setup: libraries and settings"),
        md("### Code"),
        code(
            """
            import warnings

            import numpy as np
            import pandas as pd

            from credit_helpers import SAMPLE_APPLICANTS
            from credit_helpers import add_to_leaderboard
            from credit_helpers import best_cutoff_from
            from credit_helpers import build_model
            from credit_helpers import business_confusion
            from credit_helpers import count_outcomes
            from credit_helpers import default_rate_by
            from credit_helpers import get_model_parameters
            from credit_helpers import launch_demo
            from credit_helpers import plot_chart
            from credit_helpers import predict_repayment_probs
            from credit_helpers import profit_curve
            from credit_helpers import repayment_rate_by
            from credit_helpers import score_applicants
            from credit_helpers import split_data

            warnings.filterwarnings("ignore")
            pd.set_option("display.max_colwidth", None)
            print("Libraries loaded!")
            """
        ),
        code(
            """
            DATA_PATH = "data/credit_applications.csv"
            LEAKAGE_COLUMNS = ["loan_grade", "interest_rate"]
            MIN_WORKING_START_AGE = 14
            INCOME_CAP = 500_000
            print("Settings ready!")
            """
        ),
    ]

    # Part 1 -----------------------------------------------------------------
    cells += [md("# Part 1: Business problem and data")]
    cells += section(
        "Load the applications",
        "Load the CSV file, check its size, and preview the first 10 rows.",
        [
            """
            applications = pd.read_csv(DATA_PATH)
            applications.shape
            """,
            """
            applications.head(10)
            """,
        ],
    )
    cells += section(
        "Target balance",
        "Count repaid vs unpaid loans and draw a pie chart.",
        [
            """
            outcome_df = count_outcomes(applications)
            outcome_df
            """,
            """
            plot_chart(outcome_df, x="outcome", y="count", chart_type="pie", title="Past loan outcomes")
            """,
        ],
        question=answer(
            """
            - Approving everyone is 78.2% accurate.
            - Why is that bad for a bank?
            """,
            "",
            """
            - The other 21.8% are unpaid loans.
            - Each unpaid loan loses most of the money lent.
            - The bank must spot risky loans and set a smart approval cutoff.
            """,
        ),
    )
    cells += [
        md("## Leakage: columns known only after bank review"),
        TryIt(
            solution="""
            default_rate_by(applications, "loan_grade")
            """,
            stub="""
            # TODO: replace "past_default" with "loan_grade"
            default_rate_by(applications, "past_default")
            """,
        ),
    ]

    # Part 2 -----------------------------------------------------------------
    cells += [md("# Part 2: Cleaning")]
    cells += section(
        "Find the problems",
        "Find missing values, duplicate rows, impossible job years, and very high incomes.",
        [
            """
            applications.isna().sum()
            """,
            """
            applications[applications["employment_years"].isna()]
            """,
            """
            applications.duplicated().sum()
            """,
            """
            applications[applications.duplicated()]
            """,
            """
            (applications["employment_years"] > applications["age"] - MIN_WORKING_START_AGE).sum()
            """,
            """
            applications[applications["employment_years"] > applications["age"] - MIN_WORKING_START_AGE]
            """,
            """
            (applications["yearly_income"] > INCOME_CAP).sum()
            """,
            """
            applications[applications["yearly_income"] > INCOME_CAP].head()
            """,
            """
            applications["yearly_income"].max()
            """,
        ],
        fundamentals="""
        | Check | Rule / method |
        | :--- | :--- |
        | Missing values | `.isna().sum()` |
        | Duplicates | `.duplicated().sum()` |
        | Impossible job years | `employment_years > age - 14` |
        | Very high income | `yearly_income > 500_000` |
        """,
    )
    cells += section(
        "Decide: drop or cap",
        "Drop invalid rows, cap very high incomes, and check the counts at each step.",
        [
            """
            deduped = applications.drop_duplicates()
            len(deduped)
            """,
            """
            valid_employment = (
                deduped["employment_years"].isna()
                | (deduped["employment_years"] <= deduped["age"] - MIN_WORKING_START_AGE)
            )

            # Keep valid records
            clean_df = deduped[valid_employment].copy()

            # Count remaining records
            len(clean_df)
            """,
            """
            clean_df["yearly_income"] = clean_df["yearly_income"].clip(upper=INCOME_CAP)
            clean_df["yearly_income"].max()
            """,
        ],
        fundamentals="""
        | Issue | Action | Why |
        | :--- | :--- | :--- |
        | Duplicate or impossible rows | Drop | Not real data |
        | Very high incomes (`>$500k`) | Cap | Real customers, keeps numbers balanced |
        | Missing `employment_years` | Keep | Model fills with the middle value |
        """,
        question=answer(
            """
            - Suppose we drop incomes above `INCOME_CAP`.
            - How many rows would that remove?
            """,
            """
            (deduped["yearly_income"] > INCOME_CAP).sum()
            """,
            """
            - Output: `50`.
            - Capping keeps those 50 real customers.
            """,
        ),
        tryit=TryIt(
            solution="""
            (deduped["yearly_income"] > INCOME_CAP).sum()
            """,
            stub="""
            # TODO: replace 0 with INCOME_CAP
            (deduped["yearly_income"] > 0).sum()
            """,
        ),
    )
    cells += section(
        "Drop the leakage columns",
        "Remove `loan_grade` and `interest_rate` before training the model.",
        [
            """
            model_df = clean_df.drop(columns=LEAKAGE_COLUMNS)
            list(model_df.columns)
            """,
        ],
        fundamentals="""
        | Table | Columns kept |
        | :--- | :--- |
        | `model_df` | Application columns + `repaid` |
        | `clean_df` | Keeps all columns for a later check |
        """,
    )

    # Part 3 -----------------------------------------------------------------
    cells += [md("# Part 3: EDA")]
    cells += section(
        "Repayment rate by past default",
        "Compare repayment rates for customers with and without a past default.",
        [
            """
            past_default_rates = repayment_rate_by(model_df, "past_default")
            past_default_rates
            """,
            """
            plot_chart(past_default_rates, x="past_default", y="repayment_rate", chart_type="bar", title="Repayment rate by past default")
            """,
        ],
        fundamentals="""
        | Chart Type | When to Use | Example |
        | :--- | :--- | :--- |
        | `pie` | Show each group's share of the total. | Loan share by employment type |
        | `bar` | Compare values across groups. | Loan count by employment type |
        | `line` | Show trends or changes over time. | Loan defaults by year |

        **Function:** `plot_chart(df, x, y, chart_type="bar")`
        """,
    )
    cells += section(
        "Repayment rate by loan burden",
        "Group `loan_pct_income` into brackets and plot the trend.",
        [
            """
            model_df["burden_band"] = pd.cut(model_df["loan_pct_income"], [0, 0.10, 0.20, 0.30, 1.0], labels=["0-10%", "10-20%", "20-30%", "30%+"])
            model_df["burden_band"].value_counts()
            """,
            """
            burden_rates = repayment_rate_by(model_df, "burden_band")
            burden_rates
            """,
            """
            plot_chart(burden_rates, x="burden_band", y="repayment_rate", chart_type="line", title="Repayment rate by loan burden")
            """,
        ],
        question=answer(
            """
            - Change brackets to 15%, 30%, 50%+.
            - What happens above 50% of income?
            """,
            """
            model_df["new_burden"] = pd.cut(model_df["loan_pct_income"], [0, 0.15, 0.30, 0.50, 1.0], labels=["0-15%", "15-30%", "30-50%", "50%+"])
            repayment_rate_by(model_df, "new_burden")
            """,
            """
            - Output: `0.878`, `0.798`, `0.302`, `0.216`.
            - Above 50% of income, only about 1 in 5 loans is repaid.
            - That explains the bank's 50% hard limit.
            """,
        ),
        tryit=TryIt(
            solution="""
            model_df["new_burden"] = pd.cut(model_df["loan_pct_income"], [0, 0.15, 0.30, 0.50, 1.0], labels=["0-15%", "15-30%", "30-50%", "50%+"])
            repayment_rate_by(model_df, "new_burden")
            """,
            stub="""
            # TODO: update bins to [0, 0.15, 0.30, 0.50, 1.0] and labels to ["0-15%", "15-30%", "30-50%", "50%+"]
            model_df["new_burden"] = pd.cut(model_df["loan_pct_income"], [0, 0.10, 0.20, 0.30, 1.0], labels=["0-10%", "10-20%", "20-30%", "30%+"])
            repayment_rate_by(model_df, "new_burden")
            """,
        ),
    )
    cells += section(
        "Repayment rate by income",
        "Group `yearly_income` into brackets and plot the trend.",
        [
            """
            model_df["income_band"] = pd.cut(model_df["yearly_income"], [0, 35_000, 55_000, 80_000, INCOME_CAP], labels=["<=35k", "35k-55k", "55k-80k", "80k+"])
            model_df["income_band"].value_counts()
            """,
            """
            income_rates = repayment_rate_by(model_df, "income_band")
            income_rates
            """,
            """
            plot_chart(income_rates, x="income_band", y="repayment_rate", chart_type="line", title="Repayment rate by yearly income")
            """,
        ],
        question=answer(
            """
            - Check `loan_purpose` or `home_ownership` repayment rates.
            - Which group repays the least?
            """,
            """
            group_rates = repayment_rate_by(model_df, "loan_purpose", sort=True)
            print(group_rates)
            plot_chart(group_rates, x="loan_purpose", y="repayment_rate", chart_type="bar", title="Repayment rate by loan purpose")
            """,
            """
            - `loan_purpose`: `debt_consolidation` is lowest (about 71%), `venture` is highest (about 85%).
            - `home_ownership`: `rent` is lowest (about 68%), `own` is highest (about 93%).
            """,
        ),
        tryit=TryIt(
            solution="""
            group_rates = repayment_rate_by(model_df, "loan_purpose", sort=True)
            print(group_rates)
            plot_chart(group_rates, x="loan_purpose", y="repayment_rate", chart_type="bar", title="Repayment rate by loan purpose")
            """,
            stub="""
            # TODO: replace "past_default" with "loan_purpose" or "home_ownership"
            group_rates = repayment_rate_by(model_df, "past_default", sort=True)
            print(group_rates)
            plot_chart(group_rates, x="past_default", y="repayment_rate", chart_type="bar")
            """,
        ),
    )

    # Part 4 -----------------------------------------------------------------
    cells += [
        md("# Part 4: Concepts and model development"),
        md("## Concept: logistic regression"),
        md("### Fundamentals"),
        md(
            """
            | Concept | Meaning |
            | :--- | :--- |
            | **80 / 20 split** | Train on 80%, test honestly on 20% unseen data |
            | **Weight (parameter)** | One learned number per input column |
            | **Sign (`+` / `-`)** | `+` raises repayment chance, `-` lowers it |
            | **Output** | Repayment chance from `0%` to `100%` |
            """
        ),
        md("## Concept: cutoff and confusion matrix"),
        md("### Cutoff trade-off"),
        md(
            """
            | Rule / Change | Effect |
            | :--- | :--- |
            | `prob >= cutoff` | Approve; otherwise decline. |
            | Raise cutoff | Fewer defaults, more rejected good customers. |
            | Lower cutoff | More approvals, more defaults. |
            """
        ),
        md("### Confusion matrix"),
        md(
            """
            | Decision | Repaid (`1`) | Defaulted (`0`) |
            | :--- | :--- | :--- |
            | **Approve** | Good loan | Loss |
            | **Decline** | Lost customer | Loss avoided |
            """
        ),
        md("### Model metric"),
        md(
            """
            | Metric | Meaning |
            | :--- | :--- |
            | **ROC-AUC** | Measures how well the model separates<br>good borrowers from bad borrowers. |
            | **Example** | `0.80` means good borrowers rank higher<br>than bad borrowers 80% of the time. |
            | **Scale** | `0.50` = Random, `1.00` = Perfect. |
            """
        ),
    ]
    cells += section(
        "Split into training and test sets",
        "Split `model_df` into 80% `train_df` and 20% `test_df`.",
        [
            """
            train_df, test_df = split_data(model_df, test_size=0.2)
            print(f"Training rows: {len(train_df):,} | Test rows: {len(test_df):,}")
            """,
        ],
    )
    cells += section(
        "Baseline logistic regression",
        "Train a 4-column model and record its test score.",
        [
            """
            FEATURES = ["yearly_income", "loan_amount", "loan_pct_income", "past_default"]
            FEATURES
            """,
            """
            my_model, my_accuracy = build_model(train_df, test_df, FEATURES)
            my_accuracy
            """,
            """
            leaderboard = []
            add_to_leaderboard(leaderboard, "logistic", FEATURES, my_accuracy)
            """,
        ],
        fundamentals="""
        | Helper | What it does |
        | :--- | :--- |
        | `build_model(train, test, features)` | Fills missing values, trains the model, and returns `(model, score)` |
        """,
    )
    cells += section(
        "Inspect the model parameters",
        "Show and plot the learned weights of `my_model`.",
        [
            """
            params_4 = get_model_parameters(my_model)
            params_4
            """,
            """
            plot_chart(params_4, x="feature", y="weight", chart_type="bar", title="Baseline model weights")
            """,
        ],
        fundamentals="""
        | Weight sign | Direction |
        | :--- | :--- |
        | Positive (`+`) | Pushes prediction toward **repaid** |
        | Negative (`-`) | Pushes prediction toward **default** |
        """,
        question=answer(
            """
            - Which column lowers repayment chance most?
            - Does that match your EDA?
            """,
            "",
            """
            - `loan_pct_income` (`-1.077`) lowers repayment chance most, matching our EDA drop.
            - `past_default = N` (`+0.948`) strongly raises repayment chance.
            """,
        ),
    )
    cells += [
        md("## Add more features"),
        md("### Task"),
        md("Add the other 4 application columns and retrain `my_model`."),
        md("### Question"),
        md(
            answer(
                """
                - Add the 4 remaining application columns.
                - Retrain `my_model` and update leaderboard.
                """,
                """
                FEATURES = ["yearly_income", "loan_amount", "loan_pct_income", "past_default", "age", "employment_years", "home_ownership", "loan_purpose"]
                my_model, my_accuracy = build_model(train_df, test_df, FEATURES)
                add_to_leaderboard(leaderboard, "logistic", FEATURES, my_accuracy)
                """,
                """
                - Test score rises from `0.779` to `0.811` with 8 columns.
                - `home_ownership` and `loan_purpose` drive most of the gain.
                """,
            )
        ),
        TryIt(
            solution="""
            FEATURES = ["yearly_income", "loan_amount", "loan_pct_income", "past_default", "age", "employment_years", "home_ownership", "loan_purpose"]
            my_model, my_accuracy = build_model(train_df, test_df, FEATURES)
            add_to_leaderboard(leaderboard, "logistic", FEATURES, my_accuracy)
            """,
            stub="""
            # TODO: add "age", "employment_years", "home_ownership", "loan_purpose"
            FEATURES = ["yearly_income", "loan_amount", "loan_pct_income", "past_default"]
            my_model, my_accuracy = build_model(train_df, test_df, FEATURES)
            add_to_leaderboard(leaderboard, "logistic", FEATURES, my_accuracy)
            """,
        ),
        md("## Inspect updated model parameters"),
        md("### Code"),
        code(
            """
            params_full = get_model_parameters(my_model)
            params_full
            """
        ),
        code(
            """
            plot_chart(params_full, x="feature", y="weight", chart_type="bar", title="Full model weights")
            """
        ),
    ]
    cells += [
        md("## Try a decision tree"),
        md("### Question"),
        md(
            answer(
                """
                - Train a tree with `model_type="tree"`.
                - Save it in `tree_model`.
                """,
                """
                tree_model, tree_accuracy = build_model(train_df, test_df, FEATURES, model_type="tree")
                add_to_leaderboard(leaderboard, "tree", FEATURES, tree_accuracy)
                """,
                """
                - Depth-5 tree scores `0.825` vs `0.811` for logistic regression.
                - Banks often keep logistic regression because it is easy to explain.
                """,
            )
        ),
        TryIt(
            solution="""
            tree_model, tree_accuracy = build_model(train_df, test_df, FEATURES, model_type="tree")
            add_to_leaderboard(leaderboard, "tree", FEATURES, tree_accuracy)
            """,
            stub="""
            # TODO: change model_type from "logistic" to "tree"
            tree_model, tree_accuracy = build_model(train_df, test_df, FEATURES, model_type="logistic")
            add_to_leaderboard(leaderboard, "tree", FEATURES, tree_accuracy)
            """,
        ),
        md("## Optional: test data leakage"),
        md("### Question"),
        md(
            answer(
                """
                - Train on `clean_df` with leakage columns.
                - Why is the score jump suspicious?
                """,
                """
                leaky_train, leaky_test = split_data(clean_df)
                leaky_model, leaky_accuracy = build_model(leaky_train, leaky_test, FEATURES + LEAKAGE_COLUMNS)
                add_to_leaderboard(leaderboard, "logistic + leakage", FEATURES + LEAKAGE_COLUMNS, leaky_accuracy)
                """,
                """
                - Score jumps to `0.870` by reading the bank's own risk grade.
                - Those columns do not exist when a customer applies.
                """,
            )
        ),
        TryIt(
            solution="""
            leaky_train, leaky_test = split_data(clean_df)
            leaky_model, leaky_accuracy = build_model(leaky_train, leaky_test, FEATURES + LEAKAGE_COLUMNS)
            add_to_leaderboard(leaderboard, "logistic + leakage", FEATURES + LEAKAGE_COLUMNS, leaky_accuracy)
            """,
            stub="""
            leaky_train, leaky_test = split_data(clean_df)
            # TODO: add LEAKAGE_COLUMNS to FEATURES
            leaky_model, leaky_accuracy = build_model(leaky_train, leaky_test, FEATURES)
            add_to_leaderboard(leaderboard, "logistic + leakage", FEATURES, leaky_accuracy)
            """,
        ),
    ]

    # Part 5 -----------------------------------------------------------------
    cells += [md("# Part 5: Evaluation and the business cutoff")]
    cells += section(
        "Confusion matrix on the test set",
        "Predict test repayment chances and count the four bank outcomes at cutoff `0.50`.",
        [
            """
            test_probs = predict_repayment_probs(my_model, test_df)
            np.round(test_probs[:5], 3)
            """,
            """
            business_confusion(test_df["repaid"], test_probs, cutoff=0.50)
            """,
        ],
    )
    cells += section(
        "Expected profit across cutoffs",
        "Turn decisions into dollars and pick the cutoff that earns the most profit.",
        [
            """
            profits_df = profit_curve(test_df["repaid"], test_probs, test_df["loan_amount"], profit_on_good=0.15, loss_on_default=0.60)
            profits_df.head()
            """,
            """
            my_cutoff = best_cutoff_from(profits_df)
            """,
            """
            plot_chart(profits_df, x="cutoff", y="profit_m", chart_type="line", title="Expected bank profit by cutoff")
            """,
        ],
        fundamentals="""
        | Loan outcome | Bank cash flow |
        | :--- | :--- |
        | Repaid loan | `+15%` of loan amount |
        | Unpaid loan | `-60%` of loan amount |
        | Declined loan | `$0` |
        """,
        question=answer(
            """
            - Recession: unpaid loans now lose 80%.
            - Does best cutoff rise or fall?
            """,
            """
            recession_profits = profit_curve(test_df["repaid"], test_probs, test_df["loan_amount"], profit_on_good=0.15, loss_on_default=0.80)
            my_cutoff = best_cutoff_from(recession_profits)
            business_confusion(test_df["repaid"], test_probs, cutoff=my_cutoff)
            """,
            """
            - Output: `Best cutoff: 0.85 | Expected bank profit: $1.96m`.
            - Cutoff moves **up** from `0.75` to `0.85` because unpaid loans cost more.
            """,
        ),
        tryit=TryIt(
            solution="""
            recession_profits = profit_curve(test_df["repaid"], test_probs, test_df["loan_amount"], profit_on_good=0.15, loss_on_default=0.80)
            my_cutoff = best_cutoff_from(recession_profits)
            business_confusion(test_df["repaid"], test_probs, cutoff=my_cutoff)
            """,
            stub="""
            # TODO: change loss_on_default from 0.60 to 0.80
            recession_profits = profit_curve(test_df["repaid"], test_probs, test_df["loan_amount"], profit_on_good=0.15, loss_on_default=0.60)
            my_cutoff = best_cutoff_from(recession_profits)
            business_confusion(test_df["repaid"], test_probs, cutoff=my_cutoff)
            """,
        ),
    )

    # Part 6 -----------------------------------------------------------------
    cells += [md("# Part 6: Your credit-approval system")]
    cells += section(
        "Score the three applicants",
        "Score Asha, Ben, and Chris with `my_model` and `my_cutoff`.",
        [
            """
            score_applicants(my_model, SAMPLE_APPLICANTS, my_cutoff)
            """,
        ],
        fundamentals="""
        | Component | Behavior |
        | :--- | :--- |
        | `score_applicants` | Shows repayment chance, decision, and top 3 reasons |
        | Bank rule | Automatically declines loans above `50%` of yearly income |
        """,
        question=answer(
            "- Do the model reasons match EDA?",
            "",
            """
            - Yes: high loan burden, renting, and past default pull scores down.
            - Asha is approved, Chris is declined by model, Ben is declined by the 50% bank rule.
            """,
        ),
    )
    cells += section(
        "Launch your credit-approval system",
        "Launch the live credit-approval app using `my_model` and `my_cutoff`.",
        [
            """
            launch_demo(model=my_model, cutoff=my_cutoff)
            """,
        ],
    )
    cells += [
        md("## Takeaway"),
        md(
            """
            | Part | Outcome |
            | :--- | :--- |
            | **1–2. Data & Cleaning** | Removed leakage, dropped invalid rows, capped very high incomes |
            | **3. EDA** | Confirmed risk drivers: past default, loan burden, income |
            | **4. Modelling** | Built an easy-to-explain logistic regression (`0.811` score) |
            | **5. Cutoff** | Picked the highest-profit cutoff (`0.75` normal, `0.85` recession) |
            | **6. System** | Combined model, cutoff, and 50% bank rule into a live app |
            """
        ),
    ]
    return cells


def write_pair(cells: list, stem: str) -> None:
    """Write the student and solutions notebooks for one cell list."""
    student = render(cells, solutions=False)
    solutions = render(cells, solutions=True)
    nbformat.write(student, REPO_DIR / f"{stem}.ipynb")
    nbformat.write(solutions, REPO_DIR / f"{stem}_solutions.ipynb")
    print(f"Wrote {stem}.ipynb and {stem}_solutions.ipynb")


def main() -> None:
    """Generate all four notebooks."""
    write_pair(refresher_cells(), "00_python_refresher")
    write_pair(credit_cells(), "04_credit")


if __name__ == "__main__":
    main()
