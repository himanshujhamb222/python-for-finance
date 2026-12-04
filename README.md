# Python for Finance — Credit-Risk Project at a Lender (LBSIM)

A 3-hour, hands-on **Python for Finance** workshop structured as an end-to-end credit-risk project at a consumer lender. Students preview the finished credit-approval system first, refresh only the Python they need, clean real loan data, uncover data leakage, learn the confusion matrix and cutoff trade-off, build and compare models, inspect logistic regression parameters, pick a business cutoff on expected profit, put their own model behind an interactive credit-approval system, and see how models move to production alongside LLM finance workflows.

- **Saturday Notebooks (`04` & `00`):** Run directly in **Google Colab** (zero installation or manual file uploads needed).
- **AI Finance Workflows Dashboard:** Interactive **Streamlit app** (`dashboard/app.py`) with both Live Gemini API mode and **Offline Sample Mode**.
- **Optional Refreshers (`01`–`03`):** Python basics, TCS financial ratios, and DCF valuation notebooks remain untouched for self-study and take-home practice.

---

## 1. Run the Saturday Notebooks in Google Colab (Recommended)

1. Click **Open in Colab** on **`04_credit.ipynb`** below and run Cell 0 (it clones this repository inside Colab so `data/` and `credit_helpers.py` load automatically).
2. *(Optional)* Go to **File → Save a copy in Drive** to keep your work.
3. Run the **Preview** cell to test the finished credit-approval system, then open **`00_python_refresher.ipynb`** for the 15-minute Python refresher before returning to Part 1 of `04_credit.ipynb`.

| # | Saturday Notebook | Time | Format | Starter Notebook | Solutions |
| :---: | :--- | :---: | :--- | :---: | :---: |
| **04** | **Credit-Risk Project at a Lender** *(Main Project)* | 0–15, 30–150 min | Hands-on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit_solutions.ipynb) |
| **00** | **Python Refresher for the Credit Project** | 15–30 min | Hands-on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher_solutions.ipynb) |

### Optional Refreshers & Take-Home *(Not Part of the Saturday Flow)*

| # | Optional Module | Topic | Starter Notebook | Solutions |
| :---: | :--- | :--- | :---: | :---: |
| 01 | **Python Basics & Step-by-Step Pandas** | Core Python & pandas on TCS figures | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics_solutions.ipynb) |
| 02 | **Financial Ratios (TCS Annual Statements)** | Selecting, filtering, ratios, charts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios_solutions.ipynb) |
| 03 | **DCF Valuation Engine** | FCF, discounting, scenarios | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf_solutions.ipynb) |

---

## 2. Set Up & Run the AI Finance Workflows Dashboard (Minutes 150–172)

The Streamlit app (`dashboard/app.py`) bridges **from model to application** with production AI finance workflows using the standard `openai` Python SDK pointed at Google Gemini, cleanly separating **LLM semantic/vision understanding** from **exact Python + Pandas math & auditing**.

### What's Inside the 4 Tabs

1. **Five-Line AI Call** — Universal `OpenAI(api_key=..., base_url=...)` pattern pointed at Gemini on Compound Interest & SIP.
2. **Bank Statement Categorizer** *(Perfios / Plaid Enrich / Finbox pattern)* — Upload a bank statement CSV (or pick a built-in sample); Gemini classifies cryptic narrations into categories, merchants, and risk flags, while Pandas computes exact **FOIR** and category spend totals for credit underwriting.
3. **Receipt Photo Auditor** *(Ramp / Brex / Happay pattern)* — Upload `.png`/`.jpg` bill photos or UPI screenshots (or run on the 4 bundled receipts); Gemini Vision extracts fields and flags policy violations (alcohol / missing GSTIN), while Pandas verifies GST math and blocks duplicate claims.
4. **Earnings Signal Extractor** *(AlphaSense / Hebbia / Bloomberg AI pattern)* — Upload a quarterly results `.pdf`/screenshot (or use built-in Indian corporate filings); Gemini scores management tone, guidance shifts, and hidden risks, while Python verifies every verbatim quote against the source text.

### Setup Instructions (Local)

**Step 1 — Clone the repository**

```bash
git clone https://github.com/himanshujhamb222/python-for-finance.git
cd python-for-finance
```

**Step 2 — Create and activate a Python virtual environment**

*macOS / Linux:*
```bash
python3 -m venv .venv
source .venv/bin/activate
```

*Windows (PowerShell):*
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Step 3 — Install dashboard dependencies**

```bash
pip install -r requirements-demo.txt
```

**Step 4 — Configure your Gemini API key *(optional)***

> **No API key?** You can skip this step! The dashboard automatically enables **Offline Sample Mode** in the sidebar so you can test all 4 tabs without an API key or internet connection.

To run **live Gemini API calls**:
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy the example env file and paste your key:
   ```bash
   cp .env.example .env      # On Windows: copy .env.example .env
   ```
   Then edit `.env` and set:
   ```env
   GEMINI_API_KEY=your-actual-gemini-api-key
   ```
   *(Alternatively, you can paste the key directly into the **Gemini API Key** input in the Streamlit sidebar.)*

**Step 5 — Launch the Streamlit app**

```bash
streamlit run dashboard/app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## 3. Slides, Datasets & Materials

- **Workshop Slides:** [`slides/python_for_finance.pdf`](slides/python_for_finance.pdf) (source: [`slides/python_for_finance.tex`](slides/python_for_finance.tex); TCS & DCF slides preserved in the appendix).
- **Credit Applications Dataset (Saturday Project):** [`data/credit_applications.csv`](data/credit_applications.csv) — 32,581 past US consumer loan applications in `$` (`age`, `yearly_income`, `home_ownership`, `employment_years`, `loan_purpose`, `loan_amount`, `loan_pct_income`, `past_default`, leakage columns `loan_grade` and `interest_rate`, target `repaid`).
- **Credit Helper Module:** [`credit_helpers.py`](credit_helpers.py) — `split_data`, `build_model`, `get_model_parameters`, `predict_repayment_probs`, parameter-based `reason_codes`, `score_applicant`, and the `launch_demo` interactive credit-approval system (with the 50% loan-to-income policy rule).
- **Sample Bank Statement (Dashboard Tab 2):** [`data/sample_bank_statement.csv`](data/sample_bank_statement.csv)
- **Sample Receipts (Dashboard Tab 3):** [`dashboard/data/sample_receipts/`](dashboard/data/sample_receipts/) — Bundled tax invoices and UPI payment screenshot for Gemini Vision auditing.
- **Optional Take-Home Datasets:** [`data/tcs_annual.csv`](data/tcs_annual.csv) (Modules 01–03) and [`data/loan_approval.csv`](data/loan_approval.csv) (archived in [`extras/04_credit_original.ipynb`](extras/04_credit_original.ipynb)).
- **Instructor Guide:** [`RUN_OF_SHOW.md`](RUN_OF_SHOW.md) — 180-minute timing, expected checkpoint outputs, and fallback order.
- **Workshop Feedback Form:** [Share your feedback (30 seconds)](https://forms.gle/rSf1Tu5fVYh3tTe5A)

---

## 4. Running Notebooks Locally *(Optional Fallback)*

If you prefer Jupyter locally instead of Google Colab:

```bash
git clone https://github.com/himanshujhamb222/python-for-finance.git
cd python-for-finance
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```
