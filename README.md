# Python for Finance — Bank Loan Approval (LBSIM)

A 3-hour, hands-on **Python for Finance** workshop at LBSIM. Build an end-to-end credit-risk approval system in Google Colab, then explore production LLM + Python finance workflows in a Streamlit dashboard.

---

## 1. Workshop Notebooks (Google Colab)

1. Click **Open in Colab** on **`04_credit.ipynb`** and run **Cell 0** (auto-clones data and helpers — no installs or file uploads).
2. *(Optional)* Go to **File → Save a copy in Drive** to keep your work.
3. Run the **Preview** cell, jump to **`00_python_refresher.ipynb`** for the 15-minute refresher, then complete Parts 1–6 in **`04_credit.ipynb`**.

| # | Notebook | Focus | Starter | Solutions |
| :---: | :--- | :--- | :---: | :---: |
| **04** | **Bank Loan Approval (Credit Risk)** *(Main)* | Data, leakage, cleaning, EDA, logistic regression, profit cutoff, live app | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit_solutions.ipynb) |
| **00** | **Python Refresher** | Python, pandas, NumPy, and plotting used in `04_credit.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/00_python_refresher_solutions.ipynb) |

### Optional Self-Study Notebooks

| # | Notebook | Topic | Starter | Solutions |
| :---: | :--- | :--- | :---: | :---: |
| 01 | **Python Basics & Pandas** | Core Python & pandas on TCS figures | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics_solutions.ipynb) |
| 02 | **Financial Ratios (TCS)** | Selecting, filtering, ratios, charts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios_solutions.ipynb) |
| 03 | **DCF Valuation Engine** | FCF, discounting, sensitivity scenarios | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf_solutions.ipynb) |

---

## 2. AI Finance Workflows Dashboard (`dashboard/app.py`)

Streamlit app combining **Gemini (via the `openai` SDK)** for semantic/vision tasks with **Python & Pandas** for exact math and audit checks.

| Tab | Pattern | LLM vs Python |
| :--- | :--- | :--- |
| **1. Five-Line AI Call** | Universal `OpenAI` SDK → Gemini | Prompt Gemini in 5 lines by changing only `base_url` & `api_key`. |
| **2. Bank Statement Categorizer** | Perfios / Plaid Enrich | LLM labels cryptic narrations & risk flags → Pandas computes exact **FOIR** & spend. |
| **3. Receipt Photo Auditor** | Ramp / Brex / Happay | Gemini Vision reads bills/UPI screenshots → Pandas checks GST math & duplicates. |
| **4. Earnings Signal Extractor** | AlphaSense / Hebbia | LLM scores tone, guidance & risks → Python verifies verbatim quotes. |

### Run Locally

```bash
git clone https://github.com/himanshujhamb222/python-for-finance.git
cd python-for-finance
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-demo.txt
streamlit run dashboard/app.py
```

- **No API key?** Works out of the box in **Offline Sample Mode** (toggle in the sidebar).
- **Live Gemini mode:** Get a free key at [Google AI Studio](https://aistudio.google.com/apikey), run `cp .env.example .env`, and set `GEMINI_API_KEY=...` (or paste it in the sidebar).

---

## 3. Slides, Data & Materials

- **Slides:** [`slides/python_for_finance.pdf`](slides/python_for_finance.pdf) ([LaTeX source](slides/python_for_finance.tex))
- **Credit Dataset & Helpers:** [`data/credit_applications.csv`](data/credit_applications.csv) (32,581 loans) · [`credit_helpers.py`](credit_helpers.py)
- **Dashboard Samples:** [`data/sample_bank_statement.csv`](data/sample_bank_statement.csv) · [`dashboard/data/sample_receipts/`](dashboard/data/sample_receipts/)
- **Self-Study Data:** [`data/tcs_annual.csv`](data/tcs_annual.csv) · Archived notebook: [`extras/04_credit_original.ipynb`](extras/04_credit_original.ipynb)
- **Instructor Guide:** [`RUN_OF_SHOW.md`](RUN_OF_SHOW.md)
- **Feedback (30 sec):** [Submit workshop feedback](https://forms.gle/rSf1Tu5fVYh3tTe5A)

---

## 4. Run Notebooks Locally *(Optional)*

Inside the cloned repo and activated virtual environment:

```bash
pip install -r requirements.txt
jupyter notebook
```
