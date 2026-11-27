# Run of show — Python for Finance

One self-contained GitHub repository (`himanshujhamb222/python-for-finance`) holds the five student notebooks, the five solution notebooks, `data/`, and `slides/`. Projector files end in `_solutions`. Students open any notebook via the **Open in Colab** badge in `README.md`, run the top setup cell, and *(optionally)* choose **File → Save a copy in Drive**.

The slide deck ([slides/python_for_finance.pdf](slides/python_for_finance.pdf)) covers opening context, the Kaggle survey, module progress checkpoints, dataset tables, key charts, and closing. From **Five years of TCS** onward, all concept explanations (**Task → Fundamentals → Recall Question → Code**) and exercises live directly inside the Jupyter notebooks.

| Minutes | Notebook |
| --- | --- |
| 0–62 | [01_python_basics.ipynb](01_python_basics.ipynb) |
| 62–97 | [02_ratios.ipynb](02_ratios.ipynb) |
| 97–140 | [03_dcf.ipynb](03_dcf.ipynb) |
| 140–165 | [04_credit.ipynb](04_credit.ipynb) |
| 165–180 | [05_ai_reporting.ipynb](05_ai_reporting.ipynb) |

Data: [data/tcs_annual.csv](data/tcs_annual.csv) and [data/credit_default.csv](data/credit_default.csv). Every notebook starts with a Colab setup cell that clones the repository so `pd.read_csv("data/...")` works identically in Colab and locally.

## Before they arrive

Share the GitHub repository link (`https://github.com/himanshujhamb222/python-for-finance`).

Projector files are `01_python_basics_solutions.ipynb` through `05_ai_reporting_solutions.ipynb`. Students click the **Open in Colab** badges for `01_python_basics.ipynb` through `05_ai_reporting.ipynb`.

Tell the room: click **Open in Colab** on Notebook 01, **File → Save a copy in Drive** if you want to keep your copy, then `Shift+Enter` from the very first cell. No manual install or file upload needed.

## Hour 1 (Notebook 01 — Python Basics & Step-by-Step Pandas)

After showing the `Five years of TCS` slide (with Revenue, Net profit, and Profit margin), switch to `01_python_basics_solutions.ipynb`. For each topic, read the **Task** first, walk through **Fundamentals** from top to bottom, pause on the **Question** (if present), then run the code cell.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Five years of TCS | Review table (includes Profit margin). | | Rs 2,55,324 / `0.191` on screen |
| Data types | Store `revenue`, `fy2025_profit_margin`, `year`. | Try-it: FY2024 revenue + YoY rupee increase | `FY2025 255324 0.191` (try-it: `14431`) |
| Functions | `profit_margin(48_797, 2_55_324)`. | Try-it: `expense_ratio(net_profit, revenue)` | `0.191` (try-it: `0.809`) |
| Lists | `[0]`, `[-1]`, `[-3:]`. | Try-it: 5-year rupee gain from `revenues` | `164177`, `255324`, `[225458, 240893, 255324]` (try-it: `91147`) |
| Dictionaries | `row["revenue"]`. | Try-it: add `"profit_margin"` key to `row` | `255324` (try-it: updated `row` dict) |
| Conditions | `screen_profit_margin(fy2025_margin)` (Strong >= 20%, Healthy >= 15%, Watch < 15%). | Try-it: `strict_screen` adding `"Weak"` `< 10%` | `Healthy` (try-it: `Weak Watch`) |
| Loops | Ask YoY revenue growth formula, then run the loop from FY2022. | | `FY2022 0.168` / `FY2023 0.176` / `FY2024 0.068` / `FY2025 0.06` |
| Pandas Step 1–3 | Review reference table, read CSV (`statements`), access columns, access FY2021 (`iloc[0]`) and FY2025 (`iloc[-1]`) rows. | Try-it: last 2 rows via `iloc[-2:]` | DataFrame, column Series, FY2021 & FY2025 rows |
| Pandas Step 4 | Extract FY2025 `revenue` and `net_profit`, compute profit margin. | | `255324 48797 0.191` |
| Exercise 1: Profit margin | FY2021 profit margin, then `profit_margin_percent` for FY2021 and FY2025. | Replace `return 0` | `0.198`, then `19.8` and `19.1` |
| Exercise 2: Loops — High-growth years | `years_above(years, revenues)`. | Replace `growth = 0` | `FY2022` / `FY2023` |
| Exercise 3: Formatted profit margin summary | `format_margin_summary(year, net_profit, revenue)`. | Replace `percent = 0` | `TCS FY2025 profit margin is 19.1%` |

If the hour is short, keep `profit_margin`, Pandas Steps 1–4, and Exercise 1. Drop Exercise 2 (`years_above`).

## Notebook 02 (Financial Ratios)

Show the `TCS statements file` slide, then switch to `02_ratios_solutions.ipynb`. Students complete Exercise 1 (`fy_numbers`) and Exercise 2 (`high_growth`), then show the `TCS profit margin` chart slide as recap.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load CSV | The load cell. | | Five-row TCS statements table |
| Selecting columns | `select_columns` with year, revenue, net_profit. | | Three columns, five rows |
| Filtering rows | `from_year(statements, "FY2023")`. | Try-it: filter `revenue > 2_00_000` | `['FY2023', 'FY2024', 'FY2025']` |
| Ratio columns | Ask current ratio formula, then `add_ratios`. | | FY2025 row `0.060 0.191 2.321` |
| Exercise 1: Filtering to a single fiscal year | `fy_numbers(ratios, "FY2025")`. | Exercise 1 cell | `0.06` / `0.191` / `2.32` |
| Exercise 2: High-growth years | `high_growth(ratios, 0.10)`. | Exercise 2 cell | `['FY2022', 'FY2023']` |
| Charts: Plotting TCS profit margin | `plot_profit_margin(ratios)`. | | Line from `0.198` to `0.191` |

## Notebook 03 (DCF Valuation Engine)

Show the `Progress` and `TCS cash flow inputs` slides, then switch to `03_dcf_solutions.ipynb`. Students complete Exercises 1–3 (`present_value`, `enterprise_value`, `case_two`), then recap with the `TCS DCF scenarios` slide.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load CSV | The load cell. | | Five-row cash flow inputs table |
| Free cash flow | Ask FCF formula, then `add_free_cash_flow`. | | FY2025 FCF `44826.0` |
| Exercise 1: Present value | Ask PV formula, then `present_value(100, 0.10, 1)`. | Exercise 1 cell | `90.91` |
| Forecasting cash flows | `forecast_cash` with base `assumptions`. | | `47515.6 59987.3` |
| Exercise 2: Enterprise value | Ask why WACC > g, then `enterprise_value(forecast, assumptions)`. | Exercise 2 cell | `748901.9` |
| Reusable DCF model | `value_company(latest_fcf, assumptions)`. | | `748901.9` |
| Exercise 3: Comparing valuation scenarios | `case_two()`, then print both values. | Exercise 3 cell | `748901.9` / `537772.6` |
| Charts: TCS DCF scenarios | `plot_scenarios(base_value, alt_value)`. | | Base vs Conservative bar chart |

## Notebook 04 (Credit Risk Modelling)

Show the `Progress` and `Credit default dataset` slides, then switch to `04_credit_solutions.ipynb`. Students complete Exercises 1–2 (`plot_rates` and dropping `repayment_status`), then recap with the two credit chart slides.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load CSV | The load cell. | | `accounts 30000` and first 5 rows |
| Baseline default rate | `default_rate(credit)`. | Try-it: non-default percentage (`77.9%`) | `0.221` |
| Default patterns by group | `rate_by_status(credit)`. Pause on status 0 vs 2. | | `0.128` (status 0) and `0.691` (status 2) |
| Exercise 1: Visualizing default rates | `plot_rates(rates)`. | Exercise 1 cell | Bar chart of default rate by status |
| Preparing data for modelling | `prepare_data(frame, features)`. | | Helper defined (75/25 stratified split + scaling) |
| Logistic regression and ROC-AUC | `score_model(credit, features)`. | | `0.705` |
| Confusion matrix | Unpack `matrix.ravel()`. | | `5665`, `176`, `1237`, `422` |
| Exercise 2: Feature impact | `score_model` without `repayment_status`, then `plot_roc_comparison(credit)`. | Exercise 2 cell | `0.705` / `0.606` and ROC curves |

## Notebook 05 (LLM-Generated Financial Summaries)

Show the `Progress` and `Model outputs summary` slides, then switch to `05_ai_reporting_solutions.ipynb` (zero API key — copy-paste the printed prompt into ChatGPT or Gemini on screen). Students complete Exercises 1–3 (`check_numbers`, `flag_unverified_numbers`, and `review`), then close with `End-to-end decision engine`, `What you built today`, and `Thank You`.

| Notebook section | You run | They change | Prints |
| --- | --- | --- | --- |
| Load & recompute | Load + recompute cells. | | Base EV `748901.9`, Alt EV `537772.6`, default `0.221`, AUC `0.705` / `0.606`, `TN 5665 FP 176 FN 1237 TP 422` |
| Packaging model outputs | `build_report_data(...)`. | | `748901.9 0.705` |
| Grounded prompt design | `build_prompt(report_data)`. Copy-paste printed prompt into ChatGPT or Gemini. | | Grounded prompt block with exact figures and guardrails |
| Reviewing an LLM-generated financial summary | Sample `ai_summary` and `.split(". ")`. | | `sentences 4` |
| Exercise 1: Checking expected numbers | `check_numbers(ai_summary, report_data)`. | Exercise 1 cell | `alt_ev False` / `fn False` |
| Exercise 2: Flagging unverified numbers | `flag_unverified_numbers(ai_summary, report_data)`. | Exercise 2 cell | `['510000']` |
| Exercise 3: Live demo audit | `review(matches, does_not)` on live LLM output. | Exercise 3 cell | One verified sentence and one unsupported/inaccurate sentence |

## Clock

| Minutes | You are on | Done when |
| --- | --- | --- |
| 0–8 | Slides: title, timeline, agenda, Kaggle survey (`What data teams use`), `Five years of TCS`. They open notebook 01. | `FY2025 255324 0.191` is on screen |
| 8–40 | Notebook 01: Data types through Loops (Task → Fundamentals → Question → Code). | Loop prints FY2022–FY2025 YoY growth |
| 40–62 | Notebook 01: Step-by-step Pandas (Steps 1–4), then Exercises 1–3. | `TCS FY2025 profit margin is 19.1%` |
| 62–92 | Notebook 02: Ratios from the csv. | Three FY2025 numbers written down |
| 92–97 | Questions. Show Progress + Cash flow inputs slides, open notebook 03. | |
| 97–135 | Notebook 03: They write `present_value` and `enterprise_value`. | Base value `748901.9` |
| 135–140 | Stretch, then `case_two` and DCF scenarios chart. | Both values on screen |
| 140–165 | Notebook 04: Groupby, bar chart, `score_model`, feature impact, ROC comparison. | AUC `0.705` / `0.606` and the four confusion-matrix counts |
| 165–180 | Notebook 05: Package `report_data`, paste `prompt` into ChatGPT/Gemini, run `check_numbers` and `flag_unverified_numbers`, audit one live sentence, closing slides. | `alt_ev False`, `fn False`, `['510000']`, and two audited sentences |

## What you say

- Open: "Work in your copy. `Shift+Enter` from the top. For every topic, we start with the financial task, cover the fundamentals from top to bottom, then run the code."
- Loops: "We never repeat the same growth formula across five separate lines of code. A `for` loop runs one formula across every year in sequence."
- DCF: "`present_value` is `profit_margin` again: pass numbers in, get one number back. Rs 100 in one year at 10% is 90.91."
- Credit: "Status 0 defaults at 0.128. Status 2 defaults at 0.691. ROC-AUC ranks accounts; it does not choose the decision cutoff. 1,237 false negatives against 422 true positives is the strict 0.5 cutoff."
- AI: "Fluent text is not verified finance. First verify every computed number is present (`check_numbers`), then flag any fabricated number (`flag_unverified_numbers`), then audit the conclusion against the confusion matrix."

## Checkpoints

TCS figures are Rs crore. Credit amounts are New Taiwan dollars. Every laptop should match.

| After | Prints |
| --- | --- |
| Data types | `FY2025 255324 0.191` |
| `profit_margin(48_797, 2_55_324)` | `0.191` |
| First, last, last three | `164177`, `255324`, `[225458, 240893, 255324]` |
| Dictionary key | `255324` |
| `screen_profit_margin(0.191)` | `Healthy` |
| Growth loop | `FY2022 0.168 / FY2023 0.176 / FY2024 0.068 / FY2025 0.06` |
| Pandas Step 4 | `255324 48797 0.191` |
| Exercise 1 (FY2021 margin & percents) | `0.198`, then `19.8` and `19.1` |
| Exercise 2 (growth above 10%) | `FY2022` then `FY2023` |
| Exercise 3 (formatted summary) | `TCS FY2025 profit margin is 19.1%` |
| Notebook 02, FY2025 growth, profit margin, current ratio | `0.06`, `0.191`, `2.32` |
| Notebook 02, growth above 10% | `['FY2022', 'FY2023']` |
| Free cash flow, FY2022 to FY2025 | `FY2022 36502.0 / FY2023 41370.0 / FY2024 46028.0 / FY2025 44826.0` |
| `present_value(100, 0.10, 1)` | `90.91` |
| Enterprise value, WACC 10%, g 3% | `748901.9` |
| WACC 12%, g 2% | `537772.6` |
| Default rate | `0.221` |
| Status 0 vs status 2 | `0.128` vs `0.691` |
| AUC with repayment status | `0.705` |
| AUC without it | `0.606` |
| Confusion matrix | true negatives 5665, false positives 176, false negatives 1237, true positives 422 |
| `build_report_data` | `748901.9 0.705` |
| Sample LLM draft sentences | `sentences 4` |
| `check_numbers(ai_summary, report_data)` | `alt_ev False` / `fn False` |
| `flag_unverified_numbers(ai_summary, report_data)` | `['510000']` |

## If you are behind

In notebook 01 keep `profit_margin`, Pandas Steps 1–4, and Exercise 1. Drop Exercise 2 (`years_above`). Then drop the profit-margin chart in notebook 02.

At minute 135, notebook 01 stays as it happened. In notebook 03 keep `case_two`. In notebook 04 run `score_model`, read AUC `0.705` / `0.606` and the four counts (do not rebuild the model on the projector). In notebook 05 run the projector solution cells through `flag_unverified_numbers` as a live demo, then paste `prompt` into ChatGPT/Gemini together with the room.
