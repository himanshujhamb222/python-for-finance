# Run of Show — Python for Finance (Credit-Risk Project at a Lender)

180 minutes, no formal break. One self-contained GitHub repository (`himanshujhamb222/python-for-finance`) holds the Saturday notebooks (`04_credit.ipynb`, `00_python_refresher.ipynb`, plus `_solutions`), the helper module (`credit_helpers.py`), the AI Finance Workflows Streamlit dashboard (`dashboard/app.py`), `data/`, and `slides/`. Notebooks `01`–`03` remain untouched as optional refreshers and take-home practice.

## Schedule (180 minutes)

| Minutes | Block & Delivery Mode |
| --- | --- |
| 0–5 | Open [04_credit.ipynb](04_credit.ipynb) in Google Colab and run the setup cell |
| 5–15 | **Finished-system preview** (`launch_demo()`) + **The business problem** & **Typical Loan Application Data** slides |
| 15–30 | **Python refresher:** [00_python_refresher.ipynb](00_python_refresher.ipynb) (its own setup cell) |
| 30–40 | **Part 1:** Business problem, data & leakage ([04_credit.ipynb](04_credit.ipynb)) |
| 40–55 | **Part 2:** Cleaning (missing values, duplicates, impossible employment, income cap) |
| 55–78 | **Part 3:** EDA (repayment rates by past default, loan burden, income, purpose/home) |
| 78–88 | **Slides:** Logistic-regression intuition (`From Rules to ML`, decision boundary, sigmoid, `How the model learns`, `Model development`) |
| 88–110 | **Part 4:** Concepts (cutoff, confusion matrix), logistic regression & model parameters, 8 features, tree, optional leakage |
| 110–128 | **Part 5:** Evaluation & business cutoff (confusion matrix in business terms, expected profit curve) |
| 128–150 | **Part 6:** Score Asha, Ben, and Chris + launch their own credit-approval system (`launch_demo(model=my_model, cutoff=my_cutoff)`) |
| 150–172 | **From model to application** slide + Streamlit dashboard (`streamlit run dashboard/app.py`, Tabs 1–3; Tab 4 if time allows) |
| 172–180 | Wrap-up (`End-to-end decision engine`, `What you built today`), feedback QR, Q&A |

Primary data: [data/credit_applications.csv](data/credit_applications.csv) (32,581 rows, 11 columns, US consumer loans in `$`). Dashboard data: [data/sample_bank_statement.csv](data/sample_bank_statement.csv) and `dashboard/data/sample_receipts/*.png`.

## Before They Arrive

1. Confirm all changes are committed and pushed to `https://github.com/himanshujhamb222/python-for-finance` (Colab clones from GitHub).
2. Share the repository link with the room.
3. Start the Streamlit dashboard in a background terminal so switching at minute 150 takes one click:
   ```bash
   cp .env.example .env  # paste your GEMINI_API_KEY (or use Offline Sample Mode)
   streamlit run dashboard/app.py
   ```
4. Keep `00_python_refresher_solutions.ipynb` and `04_credit_solutions.ipynb` open on your machine alongside `slides/python_for_finance.pdf`.

Tell the room at minute 0: click **Open in Colab** on `04_credit.ipynb`, optionally choose **File → Save a copy in Drive**, and press `Shift + Enter` on Cell 0 (setup) and the preview cell.

---

## Minutes 5–15: Preview & Business Problem

1. Students run `from credit_helpers import launch_demo; launch_demo()` in `04_credit.ipynb` and score the three applicants (Asha, Ben, Chris):
   - **Asha** (`$60,000` income, `$8,000` loan, mortgage, no past default): `89.3%` → **Approve**
   - **Ben** (`$25,000` income, `$15,000` loan = 60% of income): `4.9%` → **Decline (policy: loan above 50% of income)**
   - **Chris** (`$30,000` income, `$10,000` loan, rent, past default `Y`): `12.3%` → **Decline**
2. Walk through slides: `Today: a credit-risk project at a lender`, `The business problem`, and `Typical Loan Application Data`.

---

## Minutes 15–30: Python Refresher (`00_python_refresher.ipynb`)

Students click **Open in Colab** on `00_python_refresher.ipynb` and run its setup cell first.

| Section | You run | They try | Checkpoint printout |
| --- | --- | --- | --- |
| Reading a CSV | `pd.read_csv`, `.shape`, `len()`, `list(df.columns)`, `.head()` | `applications.tail(3)` | `(32581, 11)`, `32581`, 11 cols · Try-it: last 3 rows |
| f-strings & numbers | `500_000`, `:,`, `:.1%`, `:.2f` | `repaid` share as 1-decimal `%` | `Applications: 32,581 rows, 11 columns` · Try-it: `Repaid: 78.2%` |
| Selecting, counting & adding columns | `.median()`, `.max()`, `.value_counts()`, `df["new"] = ...` | `loan_purpose` counts sorted ascending | `Median: $55,000, Max: $6,000,000` · Try-it: `home_improvement 3,605` to `education 6,453` |
| Filtering & boolean logic | `>`, `==`, `&`, `.sum()` | `is_big_loan & ~has_default` | `Loans above $20,000: 2,140`, `Big + default: 497` · Try-it: `1,643` |
| Cleaning basics | `.isna().sum()`, `.duplicated()`, `.drop_duplicates()`, `.drop(columns=...)` | `.clip(upper=500_000)` on `.copy()` | `Exact duplicates: 588`, `31,993` rows, `9` cols · Try-it: `New max income: $500,000` |
| Binning with `pd.cut` | `loan_amount` into 3 bands | `age` into `<=25`, `26-35`, `36-50`, `51+` | `<=5k: 9,489`, `5k-15k: 18,163`, `15k+: 4,929` · Try-it: `15,354 / 13,763 / 3,181 / 283` |
| `groupby` & `mean` | Repayment rate by `past_default` | Repayment rate by `home_ownership` sorted | `N: 0.816`, `Y: 0.622` · Try-it: `rent 0.684` to `own 0.925` |
| Lists | `FEATURES`, `len()`, `[:2]`, `.append()`, `", ".join()` | `bigger_features = FEATURES + ["age"]` | `Count: 4`, `First two` · Try-it: 5-feature comma string |
| Dictionaries | `applicant` + nested `sample_applicants` | Add `"age": 30` to `applicant` | `Loan amount: $10,000`, `Asha loan: $8,000` · Try-it: 4-key dict |
| `for` loops & `.items()` | Loop list + `applicant.items()` | Loop `sample_applicants.items()` | Prints keys/values · Try-it: `Asha: $8,000`, `Ben: $15,000` |
| Functions | `loan_summary(..., digits=3)` returning 2 values | Call `loan_summary` on `applicant` | `Burden: 18.2%, over 50% limit: False` · Try-it: `18%, False` |
| NumPy basics | `np.arange`, `np.round`, `.to_numpy()`, `.idxmax()` | `np.arange(0.20, 0.81, 0.20)` | `First 5 cutoffs`, `Best cutoff: 0.75` · Try-it: `[0.2 0.4 0.6 0.8]` |
| Basic charts (`matplotlib`) | `plt.bar` + `plt.plot` + `plt.axvline` | Plot `home_rates` with `plt.barh` | Bar chart + sample profit curve · Try-it: horizontal home-ownership chart |

Return to `04_credit.ipynb` and run the **Setup: libraries and constants** cell.

---

## Minutes 30–150: Credit-Risk Project (`04_credit.ipynb`)

| Minutes | Part & Section | Checkpoint printout / output |
| --- | --- | --- |
| 30–40 | **Part 1 — Load & Target** | `Applications: 32,581 rows, 11 columns` · `Repaid: 78.2%, defaulted: 21.8%` (`25,473` repaid vs `7,108` defaulted) |
| 30–40 | **Part 1 — Leakage question** | Default rate by `loan_grade`: `A 0.10`, `B 0.16`, `C 0.21`, `D 0.59`, `E 0.64`, `F 0.71`, `G 0.98` → drop `loan_grade` and `interest_rate` |
| 40–55 | **Part 2 — Find problems** | Missing: `employment_years 895`, `interest_rate 3,116` · `Exact duplicate rows: 588` · `Employment longer than age minus 14: 2` · `Incomes above $500,000: 53` · `Largest income: $6,000,000` |
| 40–55 | **Part 2 — Drop or cap + leakage drop** | `Rows before: 32,581, after: 31,991` · `Rows dropped: 590, incomes capped: 50` · Try-it: `Rows removed by dropping high incomes: 50` · `model_df` has 9 columns (8 features + `repaid`) |
| 55–78 | **Part 3 — EDA: past default** | `N: 0.816`, `Y: 0.622` |
| 55–78 | **Part 3 — EDA: loan burden** | `0-10%: 0.882`, `10-20%: 0.848`, `20-30%: 0.779`, `30%+: 0.297` · Try-it (`0-15/15-30/30-50/50%+`): `0.878`, `0.798`, `0.302`, `0.216` |
| 55–78 | **Part 3 — EDA: income & purpose** | `<=35k: 0.566`, `35k-55k: 0.781`, `55k-80k: 0.836`, `80k+: 0.906` · Try-it (`loan_purpose`): `debt_consolidation 0.713` lowest, `venture 0.851` highest |
| 78–88 | **Slides — Logistic intuition** | `From Rules to ML` → `Visualizing Past Loan Outcomes` → `Decision Boundary` → `Sigmoid` → `How the model learns` → `Model development` (`0.779` → `0.811`) |
| 88–110 | **Part 4 — Concepts, model & parameters** | Baseline 4 features: `Test accuracy (ROC-AUC) with 4 features: 0.779` · Parameters: `loan_pct_income -1.077`, `past_default = N +0.948` · 8 features logistic: `0.811` · Try-it tree (depth 5): `0.825` · Optional leakage (10 features): `0.870` |
| 110–128 | **Part 5 — Confusion matrix (0.50)** | `good loans approved: 4,809`, `wrong approvals (defaults): 847`, `wrong rejections (good customers lost): 189`, `bad loans declined: 554` |
| 110–128 | **Part 5 — Profit curve** | `Cutoff 0.05 (approve almost everyone): $-2.22m` · `Best cutoff: 0.75, profit $2.67m on the test set` · Recession try-it (`0.15 / 0.80`): `My cutoff: 0.85, profit $1.96m` (`3,041` good approved, `271` defaults, `1,957` good lost, `1,130` bad declined) |
| 128–150 | **Part 6 — Score & Credit-Approval System** | With 8-feature model (`my_cutoff = 0.85` in solutions; `0.75` if try-it left blank): **Asha** `89.3% -> Approve`, **Ben** `4.9% -> Decline (policy: loan above 50% of income)`, **Chris** `12.3% -> Decline`. Launch `launch_demo(model=my_model, cutoff=my_cutoff)` and test a custom applicant. |

---

## Minutes 150–172: From Model to Application & AI Finance Dashboard

Show `From model to application`, `LLM Intelligence + Python Math`, and `Live Demo: AI Finance Workflows`, then switch to `streamlit run dashboard/app.py`. Point out that Tab 2 computes **FOIR** (EMI as % of monthly income), which connects directly to the debt-burden feature and 50% policy rule from the credit notebook.

| Tab | Target Time | Production Pattern | LLM Intelligence vs Python Math |
| --- | --- | --- | --- |
| **1. Five-Line AI Call** | 4 min | Universal `OpenAI` SDK → Gemini | Change only `base_url` and `api_key`. |
| **2. Bank Statement Categorizer** | 8 min | Perfios / Plaid Enrich / Finbox | LLM classifies cryptic narrations into categories, merchants & risk flags → Pandas computes exact **FOIR** & spend chart. |
| **3. Receipt Photo Auditor** | 6 min | Ramp / Brex / Happay | Gemini Vision reads bill photos/UPI screenshots & flags policy violations → Pandas checks GST math & blocks duplicates. |
| **4. Earnings Signal Extractor** *(if time allows)* | 4 min | AlphaSense / Hebbia / Bloomberg AI | LLM scores tone, guidance cut & hidden risks → Python verifies verbatim quotes against source. |

## Minutes 172–180: Wrap-Up

Show `End-to-end decision engine`, `What you built today`, and `Thank You` (feedback QR + Topmate QR) and take Q&A.

---

## If You Are Behind (Fallback Order)

Cut in this exact order to protect the profit cutoff and credit-approval system:

1. **Part 4:** Skip the decision-tree (`model_type="tree"`) and leakage-experiment try-its. Keep baseline (4 features) → model parameters → 8 features.
2. **Part 5:** Skip the recession try-it (`0.80` loss rate); keep the default profit curve (`0.75` cutoff).
3. **Dashboard (Minutes 150–172):** Cut to **Tab 2 (Bank Statement Categorizer / FOIR)** only, so the underwriting link lands cleanly before wrap-up.
