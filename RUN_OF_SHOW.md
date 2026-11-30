# Run of show — Python for Finance

One self-contained GitHub repository (`himanshujhamb222/python-for-finance`) holds the hands-on notebooks (`01`–`03` + `_solutions`), the credit risk demo notebook (`04_credit.ipynb`), the AI Finance Workflows Streamlit dashboard (`dashboard/app.py`), `data/`, and `slides/`.

| Minutes | Module & Delivery Mode |
| --- | --- |
| 0–62 | [01_python_basics.ipynb](01_python_basics.ipynb) *(Hands-on Colab)* |
| 62–97 | [02_ratios.ipynb](02_ratios.ipynb) *(Hands-on Colab)* |
| 97–140 | [03_dcf.ipynb](03_dcf.ipynb) *(Hands-on Colab)* |
| 140–165 | **Live Demo:** Loan Approval slides + [04_credit.ipynb](04_credit.ipynb) on streamlined `data/loan_approval.csv` (32,581 rows) |
| 165–180 | **Live Demo:** AI Finance Workflows Streamlit Dashboard (`streamlit run dashboard/app.py`) |

Data: [data/tcs_annual.csv](data/tcs_annual.csv), [data/loan_approval.csv](data/loan_approval.csv), [data/sample_bank_statement.csv](data/sample_bank_statement.csv), and `dashboard/data/sample_receipts/*.png`.

## Before they arrive

1. Share the GitHub repository link (`https://github.com/himanshujhamb222/python-for-finance`).
2. Start the AI-only Streamlit dashboard in a background terminal so switching gears for Module 05 takes one click:
   ```bash
   cp .env.example .env  # paste your GEMINI_API_KEY (or use Offline Sample Mode)
   streamlit run dashboard/app.py
   ```
3. Keep `01_python_basics_solutions.ipynb` through `03_dcf_solutions.ipynb` open for Hours 1–2, plus `04_credit.ipynb` for the Credit Risk demo.

Tell the room: click **Open in Colab** on Notebook 01, **File → Save a copy in Drive** if you want to keep your copy, then `Shift+Enter` from the very first cell.

## Hour 1 (Notebook 01 — Python Basics & Step-by-Step Pandas)

After showing the `Five years of TCS` slide, switch to `01_python_basics_solutions.ipynb`. For each topic, read the **Task** first, walk through **Fundamentals**, pause on the **Question** (if present), then run the code cell.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Five years of TCS | Review table (includes Profit margin). | | Rs 2,55,324 / `0.191` on screen |
| Data types | Store `revenue`, `fy2025_profit_margin`, `year`. | Try-it: FY2024 revenue + YoY rupee increase | `FY2025 255324 0.191` (try-it: `14431`) |
| Functions | `profit_margin(48_797, 2_55_324)`. | Try-it: `expense_ratio(net_profit, revenue)` | `0.191` (try-it: `0.809`) |
| Lists | `[0]`, `[-1]`, `[-3:]`. | Try-it: 5-year rupee gain from `revenues` | `164177`, `255324`, `[225458, 240893, 255324]` (try-it: `91147`) |
| Dictionaries | `row["revenue"]`. | Try-it: add `"profit_margin"` key to `row` | `255324` (try-it: updated `row` dict) |
| Conditions | `screen_profit_margin(fy2025_margin)`. | Try-it: `strict_screen` adding `"Weak"` `< 10%` | `Healthy` (try-it: `Weak Watch`) |
| Loops | Ask YoY revenue growth formula, then run loop from FY2022. | | `FY2022 0.168` / `FY2023 0.176` / `FY2024 0.068` / `FY2025 0.06` |
| Pandas Step 1–3 | Read CSV (`statements`), access columns and FY2021/FY2025 rows. | Try-it: last 2 rows via `iloc[-2:]` | DataFrame, column Series, FY2021 & FY2025 rows |
| Pandas Step 4 | Extract FY2025 `revenue` and `net_profit`, compute profit margin. | | `255324 48797 0.191` |
| Exercise 1–3 | `profit_margin_percent`, `years_above`, `format_margin_summary`. | Exercise cells | `19.8`, `19.1`, `FY2022`/`FY2023`, `TCS FY2025 profit margin is 19.1%` |

## Notebook 02 (Financial Ratios)

Show the `TCS statements file` slide, then switch to `02_ratios_solutions.ipynb`.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load CSV | The load cell. | | Five-row TCS statements table |
| Selecting & filtering | `select_columns`, `from_year(statements, "FY2023")`. | Try-it: `revenue > 2_00_000` | `['FY2023', 'FY2024', 'FY2025']` |
| Ratio columns | `add_ratios`. | | FY2025 row `0.060 0.191 2.321` |
| Exercise 1 & 2 | `fy_numbers(ratios, "FY2025")`, `high_growth(ratios, 0.10)`. | Exercise cells | `0.06`, `0.191`, `2.32` / `['FY2022', 'FY2023']` |
| Charts | `plot_profit_margin(ratios)`. | | Line from `0.198` to `0.191` |

## Notebook 03 (DCF Valuation Engine)

Show the `Progress` and `TCS cash flow inputs` slides, then switch to `03_dcf_solutions.ipynb`.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load & FCF | `add_free_cash_flow`. | | FY2025 FCF `44826.0` |
| Exercise 1: PV | `present_value(100, 0.10, 1)`. | Exercise 1 cell | `Rs 90.91` |
| Forecast & EV | `forecast_cash`, `enterprise_value`, `value_company`. | Exercise 2 cell | Base EV `Rs 748901.9 cr` |
| Exercise 3: Scenarios | `case_two()` + `plot_scenarios`. | Exercise 3 cell | Conservative EV `Rs 537772.6 cr` |

## Module 04 (Credit Risk Modelling — Slides + `04_credit.ipynb` Demo)

Walk through Section 3 in `slides/python_for_finance.pdf` (~10 min), then walk through [04_credit.ipynb](04_credit.ipynb) (~15 min). The dataset (`data/loan_approval.csv`) is pre-cleaned to 5 plain-English columns (`yearly_income`, `loan_amount`, `loan_pct_income`, `past_default`, `approved`) so students focus purely on credit risk modelling with zero column-renaming boilerplate.

| Section in `04_credit.ipynb` | Key output / checkpoint |
| --- | --- |
| Setup: Load & preview | `Total rows: 32,581` and `df.head(15)` with default row numbers |
| 1. Target distribution | `Approval rate: 78.2%` (`25,473` approved vs `7,108` rejected) + pie chart |
| 2. Borrower distributions | Histograms for `yearly_income` (`<= 225k`) and `loan_amount` |
| 3. Approval by `past_default` | `N: 0.816` vs `Y: 0.622` bar chart |
| 4. Approval by `loan_pct_income` | Drops from `0.883` (`0-10%`) to `0.297` (`30%+`) |
| 5. Approval by `yearly_income` | Rises from `0.567` (`<=35k`) to `0.906` (`80k+`) |
| 6. Logistic regression | `Test ROC-AUC: 0.771` · `TN: 544`, `FP: 1,233`, `FN: 232`, `TP: 6,137` |
| 7. Feature coefficients | `loan_pct_income (-1.084)` & `past_default (-0.419)` negative; `yearly_income (+0.226)` positive |

## Module 05 (AI Finance Workflows — Streamlit Dashboard)

Run `streamlit run dashboard/app.py`. Every UI line stays <= 7 words for clean classroom projection, and every workflow clearly separates **LLM semantic/vision intelligence** from **exact Python + Pandas math**.

| Tab | Time | Production Pattern | LLM Intelligence vs Python Math |
| --- | --- | --- | --- |
| **1. Five-Line AI Call** | 2 min | Universal `OpenAI` SDK -> Gemini | Change only `base_url` and `api_key`. |
| **2. Bank Statement Categorizer** | 5 min | Perfios / Plaid Enrich / Finbox | Python parses exact rows -> **LLM classifies cryptic narrations into categories, merchants & risk flags** -> Pandas computes exact FOIR & spend chart. |
| **3. Receipt Photo Auditor** | 4 min | Ramp / Brex / Happay | Upload real bill photos/screenshots -> **Gemini Vision reads images & flags alcohol/no-GSTIN violations** -> Pandas checks tax math & blocks duplicates. |
| **4. Earnings Signal Extractor** | 4 min | AlphaSense / Hebbia / Bloomberg AI | Upload quarterly PDF/screenshot -> **LLM scores tone, guidance cut & hidden risks with quotes** -> Python verifies verbatim citations against source. |

## If you are behind

In Notebook 01 keep `profit_margin`, Pandas Steps 1–4, and Exercise 1. In Notebook 03 keep `case_two`. In Module 04 run `04_credit.ipynb` top-to-bottom focusing on Target, `past_default`/`loan_pct_income` EDA, ROC-AUC, and Feature Weights. In Module 05 run Tabs 1, 2, and 3 (or pick Tab 2 + Tab 4 based on audience interest).
