# Run of Show — Python for Finance (LBSIM)

180 minutes, no formal break. Repo: [`himanshujhamb222/python-for-finance`](https://github.com/himanshujhamb222/python-for-finance).

## Quick Colab Links

| Notebook | Starter | Solutions |
| :--- | :---: | :---: |
| **04 — Bank Loan Approval (Credit Risk)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit_solutions.ipynb) |
| **00 — Python Refresher** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher_solutions.ipynb) |

## Schedule (180 minutes)

| Minutes | Block |
| --- | --- |
| 0–5 | Open `04_credit.ipynb` in Google Colab and run Cell 0 (setup) |
| 5–15 | **Preview** (`launch_demo()`) + slides: *How we will work today*, *Case Study*, *Typical Loan Application Data* |
| 15–30 | **Python Refresher:** `00_python_refresher.ipynb` |
| 30–40 | **Part 1:** Business problem, target balance & leakage (`04_credit.ipynb`) |
| 40–55 | **Part 2:** Cleaning (missing values, duplicates, impossible employment, income cap, drop leakage) |
| 55–78 | **Part 3:** EDA (repayment rate by past default, loan burden, income, loan purpose) |
| 78–88 | **Slides:** *From Rules to Machine Learning*, *Visualizing Past Loan Outcomes*, *Decision Boundary*, *Predicting for a New Customer*, *How the model learns*, *Hands-On: Credit-Risk Project* |
| 88–110 | **Part 4:** Cutoff/confusion matrix concepts, 4-feature logistic regression & parameters, 8 features, tree, optional leakage |
| 110–128 | **Part 5:** Confusion matrix on test set & expected profit curve (`0.75` normal, `0.85` recession) |
| 128–150 | **Part 6:** Score Asha, Ben, and Chris + launch student app (`launch_demo(model=my_model, cutoff=my_cutoff)`) |
| 150–172 | **Slides & Dashboard:** *From Model to Application*, *Model Governance & Validation*, *AI Finance Workflows* (`streamlit run dashboard/app.py`, Tabs 1–3; Tab 4 if time allows) |
| 172–180 | **Wrap-Up:** *What you built today*, *Thank You* (feedback QR + Topmate QR), Q&A |

## Before They Arrive

1. Confirm all changes are pushed to `main` on `himanshujhamb222/python-for-finance` (Colab clones from GitHub).
2. Share the repo link with the room.
3. Launch the Streamlit dashboard in a background terminal:
   ```bash
   cp .env.example .env  # set GEMINI_API_KEY (or use Offline Sample Mode)
   streamlit run dashboard/app.py
   ```
4. Keep `00_python_refresher_solutions.ipynb`, `04_credit_solutions.ipynb`, and `slides/python_for_finance.pdf` open.

---

## Minutes 5–15: Preview & Business Problem

Run `from credit_helpers import launch_demo; launch_demo()` and test the 3 applicants:
- **Asha** (`$60,000` income, `$8,000` loan, mortgage, no default): `89.3%` → **Approve**
- **Ben** (`$25,000` income, `$15,000` loan = 60% income): `4.9%` → **Decline (policy: loan above 50% of income)**
- **Chris** (`$30,000` income, `$10,000` loan, rent, past default `Y`): `12.3%` → **Decline**

---

## Minutes 15–30: Python Refresher (`00_python_refresher.ipynb`)

| Section | Demo | Try-It | Checkpoint |
| --- | --- | --- | --- |
| Reading a CSV | `pd.read_csv`, `.shape`, `len()`, `.columns`, `.head()` | `applications.tail(3)` | `(32581, 11)` · last 3 rows |
| f-strings & numbers | `500_000`, `:,`, `:.1%`, `:.2f` | `repaid` share as 1-dec `%` | `Repaid: 78.2%` |
| Selecting & adding | `.median()`, `.max()`, `.value_counts()`, new col | `loan_purpose` ascending | Median `$55,000`, Max `$6,000,000` |
| Filtering | `>`, `==`, `&`, `.sum()` | `is_big_loan & ~has_default` | `2,140`, `497` · Try-it: `1,643` |
| Cleaning basics | `.isna().sum()`, `.duplicated()`, `.drop_duplicates()`, `.drop()` | `.clip(upper=500_000)` | `588` dups → `31,993` rows · Max `$500,000` |
| Binning (`pd.cut`) | `loan_amount` into 3 bands | `age` into 4 bands | `9,489 / 18,163 / 4,929` · `15,354 / 13,763 / 3,181 / 283` |
| `groupby` & `mean` | Repayment rate by `past_default` | By `home_ownership` sorted | `N: 0.816`, `Y: 0.622` · `rent 0.684` → `own 0.925` |
| Lists | `FEATURES`, `len()`, `[:2]`, `.append()`, `", ".join()` | `FEATURES + ["age"]` | 5-feature comma string |
| Dictionaries | `applicant` + `sample_applicants` | Add `"age": 30` | `Loan amount: $10,000`, `Asha: $8,000` |
| `for` loops | Loop list + `.items()` | Loop `sample_applicants.items()` | `Asha: $8,000`, `Ben: $15,000` |
| Functions | `loan_summary(..., digits=3)` | Call on `applicant` | `Burden: 18.2%, over 50% limit: False` |
| NumPy basics | `np.arange`, `np.round`, `.to_numpy()`, `.idxmax()` | `np.arange(0.20, 0.81, 0.20)` | `Best cutoff: 0.75` · `[0.2 0.4 0.6 0.8]` |
| Basic charts | `plt.bar`, `plt.plot`, `plt.axvline` | `home_rates` with `plt.barh` | Horizontal home-ownership chart |

---

## Minutes 30–150: Bank Loan Approval (`04_credit.ipynb`)

| Minutes | Part & Step | Checkpoint Output |
| --- | --- | --- |
| 30–40 | **Part 1 — Load & Target** | `(32581, 11)` · Repaid `25,473` (`78.2%`), Defaulted `7,108` (`21.8%`) |
| 30–40 | **Part 1 — Leakage** | Default rate by `loan_grade`: `A 0.10` → `G 0.98` (drop `loan_grade`, `interest_rate`) |
| 40–55 | **Part 2 — Find problems** | Missing: `employment_years 895`, `interest_rate 3,116` · Dups: `588` · Impossible emp: `2` · Income > `$500k`: `53` (max `$6,000,000`) |
| 40–55 | **Part 2 — Clean & drop leakage** | Deduped `31,993` → valid employment `31,991` · capped `50` incomes at `$500,000` · `model_df`: 9 cols (8 features + `repaid`) |
| 55–78 | **Part 3 — EDA** | `past_default`: `N 0.816`, `Y 0.622` · `burden`: `0-10% 0.882` → `30%+ 0.297` (`50%+ 0.216`) · `income`: `<=35k 0.566` → `80k+ 0.906` · `purpose`: `debt_consolidation 0.713` → `venture 0.851` |
| 78–88 | **Slides — ML intuition** | Rules → Scatter → Decision boundary → Sigmoid → Gradient descent → Hands-on |
| 88–110 | **Part 4 — Modelling** | Split `25,592` / `6,399` · 4-feat logistic: `0.779` (`loan_pct_income -1.077`, `past_default = N +0.948`) · 8-feat logistic: `0.811` · Tree: `0.825` · Leakage (10-feat): `0.870` |
| 110–128 | **Part 5 — Confusion matrix (0.50)** | `4,809` good approved, `847` defaults, `189` good lost, `554` bad declined |
| 110–128 | **Part 5 — Profit curve** | `0.05` → `$-2.22m` · Best `0.75` → `$2.67m` · Recession (`0.15 / 0.80`): `0.85` → `$1.96m` (`3,041` / `271` / `1,957` / `1,130`) |
| 128–150 | **Part 6 — Score & Live App** | Asha `89.3%` Approve · Ben `4.9%` Decline (50% policy) · Chris `12.3%` Decline · Launch `launch_demo(model=my_model, cutoff=my_cutoff)` |

---

## Minutes 150–172: AI Finance Dashboard (`dashboard/app.py`)

Connect Tab 2's **FOIR** (EMI as % of monthly income) directly back to `loan_pct_income` and the 50% bank policy rule.

| Tab | Target | Pattern | LLM vs Python |
| --- | :---: | --- | --- |
| **1. Five-Line AI Call** | 4 min | Universal `OpenAI` SDK → Gemini | Only `base_url` and `api_key` change. |
| **2. Bank Statement Categorizer** | 8 min | Perfios / Plaid Enrich | LLM labels narrations & risk flags → Pandas computes exact **FOIR** & spend. |
| **3. Receipt Photo Auditor** | 6 min | Ramp / Brex / Happay | Gemini Vision reads bills/UPI screenshots → Pandas checks GST math & duplicates. |
| **4. Earnings Signal Extractor** | 4 min | AlphaSense / Hebbia | LLM scores tone & guidance → Python verifies verbatim quotes *(if time allows)*. |

---

## Fallback Order (If Running Behind)

1. **Part 4:** Skip tree (`model_type="tree"`) and leakage try-its; keep 4-feature → parameters → 8-feature.
2. **Part 5:** Skip the recession try-it (`0.80` loss rate); keep the default `0.75` cutoff.
3. **Dashboard:** Show **Tab 2 (Bank Statement Categorizer / FOIR)** only so the underwriting connection lands cleanly.
