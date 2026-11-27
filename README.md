# Python for Finance — Hands-On Workshop (LBSIM)

A 3-hour, hands-on **Python for Finance** workshop taking you from Python fundamentals through TCS financial ratio analysis, DCF valuation, credit risk modelling, and grounded AI-assisted financial reporting.

All notebooks are designed to run out-of-the-box in **Google Colab** with zero manual data uploads and zero API keys required.

## Quick Start (Google Colab — Recommended)

1. Click any **Open in Colab** badge in the table below.
2. *(Optional)* Select **File → Save a copy in Drive** to keep your work.
3. Run the **first cell** at the top of the notebook — it automatically clones this repository into Colab so all `data/` paths work immediately.
4. Work through the notebook top-to-bottom with `Shift+Enter`.

## Workshop Notebooks

| # | Module | Duration | Student Notebook | Solution Notebook |
| :---: | :--- | :---: | :---: | :---: |
| 01 | **Python Basics & Step-by-Step Pandas** | 0–62 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/01_python_basics_solutions.ipynb) |
| 02 | **Financial Ratios (TCS Annual Statements)** | 62–97 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/02_ratios_solutions.ipynb) |
| 03 | **DCF Valuation Engine** | 97–140 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/03_dcf_solutions.ipynb) |
| 04 | **Credit Risk Modelling (Logistic Regression & ROC-AUC)** | 140–165 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/04_credit_solutions.ipynb) |
| 05 | **AI-Powered Financial Reporting & Audit** | 165–180 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/05_ai_reporting.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himanshujhamb222/python-for-finance/blob/main/05_ai_reporting_solutions.ipynb) |

## Prerequisites

- **Google Colab:** Just a Google account and a modern browser. Every required Python library (`pandas`, `matplotlib`, `scikit-learn`) comes pre-installed in Colab.
- **No prior Python experience required:** Module 01 introduces variables, functions, lists, dictionaries, conditions, loops, and Pandas from scratch using real TCS financials.
- **No LLM API key required:** Module 05 prints a grounded prompt that you copy-paste into ChatGPT or Gemini, then audits the response in Python.

## Datasets & Materials

- [`data/tcs_annual.csv`](data/tcs_annual.csv) — Five-year TCS annual financial figures (FY2021–FY2025, in Rs crore).
- [`data/credit_default.csv`](data/credit_default.csv) — 30,000 credit-card accounts (UCI Credit Card Default dataset, amounts in NT$).
- [`slides/python_for_finance.pdf`](slides/python_for_finance.pdf) — Workshop slide deck.
- [`Python_For_Finance_LBSIM_Dec_5th_2026.pdf`](Python_For_Finance_LBSIM_Dec_5th_2026.pdf) — Session brochure / outline.
- [`RUN_OF_SHOW.md`](RUN_OF_SHOW.md) — Instructor run-of-show, timing, and expected checkpoint outputs.
- **Workshop Feedback Form:** [Share your feedback (30 seconds)](https://forms.gle/rSf1Tu5fVYh3tTe5A)

## Running Locally (Optional Fallback)

If you prefer running the notebooks on your laptop instead of Google Colab:

```bash
git clone https://github.com/himanshujhamb222/python-for-finance.git
cd python-for-finance
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Open any notebook (`01_python_basics.ipynb` through `05_ai_reporting.ipynb`) from the repository root — the Colab setup cell detects that you are running locally and skips cloning automatically.
