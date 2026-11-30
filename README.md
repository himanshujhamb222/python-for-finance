# Python for Finance — Hands-On Workshop (LBSIM)

A 3-hour, hands-on **Python for Finance** workshop covering Python fundamentals, TCS financial ratios, DCF valuation, credit risk modelling, and an interactive **AI Finance Workflows** Streamlit dashboard.

- **Modules 01–04:** Run directly in **Google Colab** (zero installation or manual file uploads needed).
- **Module 05:** Interactive **Streamlit dashboard** (`dashboard/app.py`) with both Live Gemini API mode and **Offline Sample Mode**.

---

## 1. Run the Notebooks in Google Colab (Recommended)

1. Click any **Open in Colab** badge in the table below.
2. *(Optional)* Go to **File → Save a copy in Drive** to save your progress.
3. Run the **first cell** at the top of the notebook — it automatically clones this repository inside Colab so all `data/` files load right away.
4. Work through the cells top-to-bottom with `Shift + Enter`.

| # | Module | Duration | Format | Starter Notebook | Solutions |
| :---: | :--- | :---: | :--- | :---: | :---: |
| 01 | **Python Basics & Step-by-Step Pandas** | 0–62 min | Hands-on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics_solutions.ipynb) |
| 02 | **Financial Ratios (TCS Annual Statements)** | 62–97 min | Hands-on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios_solutions.ipynb) |
| 03 | **DCF Valuation Engine** | 97–140 min | Hands-on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf_solutions.ipynb) |
| 04 | **Credit Risk Modelling — Loan Approval** | 140–165 min | Live Demo Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit.ipynb) | *(Complete demo notebook)* |

---

## 2. Set Up & Run the AI Finance Workflows Dashboard (Module 05)

The Streamlit app (`dashboard/app.py`) showcases **production AI finance workflows** using the standard `openai` Python SDK pointed at Google Gemini (`gemini-3.5-flash-lite`), cleanly separating **LLM semantic/vision understanding** from **exact Python + Pandas math & auditing**.

### What's Inside the 4 Tabs

1. **Five-Line AI Call** — Universal `OpenAI(api_key=..., base_url=...)` pattern pointed at Gemini on Compound Interest & SIP.
2. **Bank Statement Categorizer** *(Perfios / Plaid Enrich / Finbox pattern)* — Upload a bank statement CSV (or pick a built-in sample); Gemini classifies cryptic narrations into categories, merchants, and risk flags, while Pandas computes exact FOIR and category spend totals.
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

- **Workshop Slides:** [`slides/python_for_finance.pdf`](slides/python_for_finance.pdf) (source: [`slides/python_for_finance.tex`](slides/python_for_finance.tex))
- **TCS Annual Statements (Modules 01–03):** [`data/tcs_annual.csv`](data/tcs_annual.csv) — Five-year TCS financial figures (FY2021–FY2025, in Rs crore).
- **Loan Approval Dataset (Module 04):** [`data/loan_approval.csv`](data/loan_approval.csv) — 32,581 pre-cleaned loan applications (`yearly_income`, `loan_amount`, `loan_pct_income`, `past_default`, `approved`).
- **Sample Bank Statement (Module 05):** [`data/sample_bank_statement.csv`](data/sample_bank_statement.csv)
- **Sample Receipts (Module 05):** [`dashboard/data/sample_receipts/`](dashboard/data/sample_receipts/) — Bundled tax invoices and UPI payment screenshot for Gemini Vision auditing.
- **Instructor Guide:** [`RUN_OF_SHOW.md`](RUN_OF_SHOW.md) — Session timing and expected checkpoint outputs.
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
