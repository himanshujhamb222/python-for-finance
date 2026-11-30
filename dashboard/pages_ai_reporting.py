"""AI Finance Workflows — Production LLM + Python Demo (OpenAI Client -> Gemini).

Four live classroom tabs with concise projector copy (<= 7 words per line):
  1. Five-Line AI Call
  2. Bank Statement Categorizer (Plaid Enrich / Perfios pattern)
  3. Receipt Photo Auditor (Ramp / Brex Vision pattern)
  4. Earnings Signal Extractor (AlphaSense / Hebbia pattern)
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from llm_demo_helpers import (
    DEFAULT_MODEL,
    GEMINI_MODELS,
    GEMINI_OPENAI_BASE_URL,
    INTRO_TOPIC_SUGGESTIONS,
    SAMPLE_BANK_CSV_DATASETS,
    SAMPLE_BANK_STATEMENT_CSV,
    SAMPLE_EARNINGS_FILINGS,
    SAMPLE_EARNINGS_SOURCES,
    analyze_categorized_transactions,
    audit_receipt_records,
    build_earnings_signal_prompt,
    build_intro_prompt,
    build_receipt_vision_prompt,
    build_tx_categorization_prompt,
    call_llm,
    call_llm_vision,
    extract_text_from_pdf_or_txt,
    load_sample_bank_df,
    load_sample_receipts,
    offline_earnings_extraction,
    offline_intro_response,
    offline_receipt_vision_extraction,
    offline_tx_categorization,
    parse_bank_statement_file,
    resolve_api_key,
    verify_earnings_citations,
)
from st_compat import button, dataframe, image, plotly_chart


def _plot_category_spend(cat_df: pd.DataFrame) -> go.Figure:
    ordered = cat_df.sort_values("debit_inr", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["debit_inr"].tolist(),
            y=ordered["category"].tolist(),
            orientation="h",
            marker_color="#0f6e6a",
            text=[f"Rs {v:,.0f}" for v in ordered["debit_inr"]],
            textposition="outside",
            hovertemplate="%{y}: Rs %{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Spend by Category (Pandas)", font=dict(size=20)),
        xaxis_title="Debit (INR)",
        yaxis_title="Category",
        height=380,
        margin=dict(t=55, b=45, l=20, r=70),
        template="plotly_white",
        font=dict(size=15),
    )
    return fig


def render() -> None:
    st.title("AI Finance Workflows")
    # st.markdown(
    #     "- Standard `openai` client pointed at Gemini.\n"
    #     "- LLM handles semantic understanding and vision.\n"
    #     "- Python handles exact math and rules."
    # )

    # Sidebar API & Offline Controls
    # st.sidebar.markdown("---")
    # st.sidebar.header("API Controls")
    # st.sidebar.markdown(
    #     "- One SDK for Gemini or OpenAI.\n"
    #     "- Only `base_url` and `api_key` change."
    # )
    env_key = resolve_api_key()
    key_input = st.sidebar.text_input(
        "Gemini API Key (optional)",
        value="",
        type="password",
        placeholder="Loaded from .env" if env_key else "Paste GEMINI_API_KEY",
        key="gemini_key_override",
    )
    active_key = resolve_api_key(key_input)
    model = st.sidebar.selectbox(
        "Gemini Model",
        options=GEMINI_MODELS,
        index=0,
        key="gemini_model_choice",
    )
    offline_mode = st.sidebar.checkbox(
        "Offline sample mode",
        value=(active_key is None),
        help="Replay sample outputs without Wi-Fi.",
        key="gemini_offline_mode",
    )
    if offline_mode:
        st.sidebar.info("Offline Sample Mode active.\nNo API calls sent.")
    elif active_key:
        st.sidebar.success(f"Live API ready.\nModel: `{model}`")
    else:
        st.sidebar.warning("No API key found.\nEnable Offline Mode.")

    tab_intro, tab_bank, tab_receipts, tab_earnings = st.tabs(
        [
            "1. Five-Line AI Call",
            "2. Bank Statement Categorizer",
            "3. Receipt Photo Auditor",
            "4. Earnings Signal Extractor",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1 — Five-Line AI Call
    # ------------------------------------------------------------------
    with tab_intro:
        # st.subheader("Call AI in Five Lines")
        # st.markdown(
        #     "- Use `from openai import OpenAI`.\n"
        #     "- Point `base_url` to Google Gemini.\n"
        #     "- Send a plain Python prompt string."
        # )

        col_pick, col_custom = st.columns([1, 1.3])
        with col_pick:
            preset_topic = st.selectbox(
                "Pick a finance topic",
                options=INTRO_TOPIC_SUGGESTIONS,
                index=0,
                key="intro_topic_preset",
            )
        with col_custom:
            topic = st.text_input(
                "Or type any topic",
                value=preset_topic,
                key=f"intro_topic_input_{preset_topic}",
            )

        prompt_intro = build_intro_prompt(topic)

        if button("Run", type="primary", key="run_intro"):
            try:
                if offline_mode:
                    text = offline_intro_response(topic)
                    usage = {"mode": "offline_sample"}
                else:
                    with st.spinner("Calling Gemini..."):
                        text, usage = call_llm(
                            prompt_intro,
                            model=model,
                            api_key=active_key,
                        )
                st.session_state.intro_out = (prompt_intro, text, usage)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Call failed:\n{exc}")

        intro_out = st.session_state.get("intro_out")

        st.markdown("### Step-by-Step Python Code")

        with st.expander("Step 1: Connect OpenAI client", expanded=True):
            st.code(
                f'''import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="{GEMINI_OPENAI_BASE_URL}",
)''',
                language="python",
            )

        with st.expander("Step 2: Build prompt string", expanded=True):
            st.code(
                f'''topic = {topic!r}
prompt = (
    f"Explain {{topic}} in 3 short bullet points.\\n"
    "Keep every line under 7 words.\\n"
    "Include one rupee example."
)''',
                language="python",
            )
        if intro_out is not None:
            sent_prompt, _, _ = intro_out
            st.markdown("**Step 2 Output (`prompt` string):**")
            st.code(sent_prompt, language="text")

        with st.expander("Step 3: Call model and read reply", expanded=True):
            st.code(
                f'''response = client.chat.completions.create(
    model="{model}",
    messages=[{{"role": "user", "content": prompt}}],
    temperature=0.1,
)

answer = response.choices[0].message.content
print(answer)''',
                language="python",
            )
        if intro_out is not None:
            _, text, usage = intro_out
            st.markdown("**Step 3 Output (`answer` string):**")
            st.info(text)
            if usage:
                st.caption(f"Usage metadata: `{usage}`")

        st.success(
            "Next tabs show real LLM intelligence.\n"
            "Classify text, read photos, extract risks."
        )

    # ------------------------------------------------------------------
    # Tab 2 — Use Case 1: Bank Statement Transaction Categorizer
    # ------------------------------------------------------------------
    with tab_bank:
        # st.subheader("Bank Statement Transaction Categorizer")
        # st.markdown(
        #     "- Production pattern: Perfios, Plaid Enrich, Finbox.\n"
        #     "- Python reads rows and exact numbers.\n"
        #     "- LLM classifies cryptic bank narrations.\n"
        #     "- Pandas computes exact FOIR and spend."
        # )

        src_col, dl_col = st.columns([2, 1])
        with src_col:
            input_source = st.radio(
                "Choose statement source",
                options=["Upload CSV, PDF, or TXT", "Use sample statement"],
                index=1,
                horizontal=True,
                key="bank_input_source",
            )
        with dl_col:
            st.download_button(
                label="Download sample CSV",
                data=SAMPLE_BANK_STATEMENT_CSV.encode("utf-8"),
                file_name="sample_bank_statement.csv",
                mime="text/csv",
                use_container_width=True,
            )

        tx_df: pd.DataFrame | None = None
        source_summary = ""

        if input_source.startswith("Upload"):
            uploaded = st.file_uploader(
                "Upload statement (CSV, PDF, TXT)",
                type=["csv", "pdf", "txt"],
                key="bank_file_uploader",
            )
            if uploaded is not None:
                try:
                    tx_df, source_summary = parse_bank_statement_file(
                        uploaded.name, uploaded.getvalue()
                    )
                    st.success(f"Loaded `{uploaded.name}`.\n{source_summary}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not parse file.\n{exc}")
            else:
                st.info("Upload a CSV or PDF above.\nOr download the sample CSV.")
        else:
            sample_names = list(SAMPLE_BANK_CSV_DATASETS.keys())
            chosen_sample = st.selectbox(
                "Select sample account",
                options=sample_names,
                index=1,
                key="bank_sample_choice",
            )
            tx_df = load_sample_bank_df(chosen_sample)
            source_summary = f"Sample loaded ({len(tx_df)} transactions)"

        if tx_df is not None:
            st.markdown("**Step 1 Preview: Parsed Transactions (Python)**")
            dataframe(tx_df, width="stretch", hide_index=True)

        if button(
            "Categorize Transactions with AI",
            type="primary",
            key="run_bank_cat",
            disabled=(tx_df is None),
        ):
            assert tx_df is not None
            try:
                if offline_mode:
                    llm_payload = offline_tx_categorization(tx_df)
                    raw_json = json.dumps(llm_payload, indent=2)
                    usage = {"mode": "offline_sample"}
                else:
                    prompt = build_tx_categorization_prompt(tx_df)
                    with st.spinner("Classifying bank narrations..."):
                        raw_json, usage = call_llm(
                            prompt,
                            model=model,
                            json_mode=True,
                            api_key=active_key,
                        )
                    llm_payload = json.loads(raw_json)

                result = analyze_categorized_transactions(tx_df, llm_payload)
                st.session_state.bank_cat_out = {
                    "source_summary": source_summary,
                    "raw_json": raw_json,
                    "result": result,
                    "usage": usage,
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"Categorization failed:\n{exc}")

        bank_out = st.session_state.get("bank_cat_out")

        st.markdown("---")
        st.markdown("### Step-by-Step Python Code")

        with st.expander("Step 1: Parse rows with Python", expanded=True):
            st.code(
                '''import pandas as pd

# Python reads exact rupee amounts first
tx_df = pd.read_csv("sample_bank_statement.csv")
tx_df.insert(0, "row_id", range(1, len(tx_df) + 1))''',
                language="python",
            )

        with st.expander("Step 2: Classify narrations with Gemini", expanded=True):
            st.code(
                f'''# Send only narrations (zero LLM math)
prompt = build_tx_categorization_prompt(tx_df)
response = client.chat.completions.create(
    model="{model}",
    messages=[{{"role": "user", "content": prompt}}],
    response_format={{"type": "json_object"}},
    temperature=0.1,
)
labels = json.loads(response.choices[0].message.content)["transactions"]''',
                language="python",
            )
        with st.expander("Prompt Used: Transaction Categorization", expanded=False):
            if tx_df is not None:
                st.code(build_tx_categorization_prompt(tx_df), language="text")
            else:
                st.info("Upload or select a statement above to inspect the full prompt.")
        if bank_out is not None:
            with st.expander("Step 2 Output: Raw JSON labels", expanded=False):
                st.code(bank_out["raw_json"], language="json")

        with st.expander("Step 3: Merge labels and run Pandas", expanded=True):
            st.code(
                '''# Merge AI labels onto exact rupee rows
enriched = tx_df.merge(pd.DataFrame(labels), on="row_id")

# Exact deterministic math in Pandas
income    = enriched[enriched["category"] == "Salary / Income"]["credit_inr"].sum()
total_emi = enriched[enriched["category"] == "Loan EMI"]["debit_inr"].sum()
foir_pct  = round((total_emi / income) * 100, 1)
bounces   = (enriched["risk_flag"] == "EMI_BOUNCE").sum()
cat_spend = enriched.groupby("category")["debit_inr"].sum()''',
                language="python",
            )

        if bank_out is not None:
            res = bank_out["result"]
            st.markdown("### Step 3 Output: Enriched Table & Math")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Monthly Income", f"Rs {res['monthly_income']:,.0f}")
            k2.metric("Loan EMIs", f"Rs {res['total_emi']:,.0f}")
            k3.metric("FOIR (EMI %)", f"{res['foir_pct']:.1f}%")
            k4.metric("Risk Flags", f"{res['risk_count']}")

            level = res["status_level"]
            banner = f"**{level}**  \n{res['verdict']}"
            if level == "HEALTHY":
                st.success(banner)
            elif level == "MEDIUM RISK":
                st.warning(banner)
            else:
                st.error(banner)

            st.markdown("**Transactions with AI Labels:**")
            show_cols = [
                "date",
                "description",
                "merchant",
                "category",
                "risk_flag",
                "credit_inr",
                "debit_inr",
            ]
            dataframe(res["enriched_df"][show_cols], width="stretch", hide_index=True)

            if not res["category_spend"].empty:
                plotly_chart(_plot_category_spend(res["category_spend"]))

            if not res["risk_rows"].empty:
                st.markdown("**Flagged Risk Transactions:**")
                dataframe(
                    res["risk_rows"][["date", "merchant", "category", "risk_flag", "debit_inr"]],
                    width="stretch",
                    hide_index=True,
                )

    # ------------------------------------------------------------------
    # Tab 3 — Use Case 2: Receipt Photo & Screenshot Policy Auditor
    # ------------------------------------------------------------------
    with tab_receipts:
        # st.subheader("Receipt Photo & Screenshot Auditor")
        # st.markdown(
        #     "- Production pattern: Ramp, Brex, Happay.\n"
        #     "- Upload real bill photos or screenshots.\n"
        #     "- Gemini Vision reads bills and flags policy.\n"
        #     "- Python checks math, GSTIN, and duplicates."
        # )

        c_lim, c_up = st.columns([1.0, 1.4])
        with c_lim:
            budget_limit = st.slider(
                "Single-bill limit (INR)",
                min_value=5_000,
                max_value=50_000,
                value=15_000,
                step=2_500,
                key="receipt_budget_limit",
            )
        with c_up:
            uploaded_imgs = st.file_uploader(
                "Upload receipt photos (PNG, JPG)",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key="receipt_photo_uploader",
            )

        receipts = load_sample_receipts()
        if uploaded_imgs:
            for f in uploaded_imgs:
                mime = "image/png" if f.name.lower().endswith(".png") else "image/jpeg"
                receipts.append(
                    {
                        "file_name": f.name,
                        "label": f.name[:22],
                        "mime_type": mime,
                        "image_bytes": f.getvalue(),
                    }
                )

        st.markdown(f"**Step 1 Preview: {len(receipts)} Receipt Photos**")
        cols = st.columns(min(4, max(1, len(receipts))))
        for idx, item in enumerate(receipts):
            with cols[idx % len(cols)]:
                image(item["image_bytes"], caption=item["label"])

        if button(
            f"Audit {len(receipts)} Photos with Vision AI",
            type="primary",
            key="run_receipt_audit",
        ):
            extracted_rows: list[dict] = []
            progress = st.progress(0.0)
            prompt_vision = build_receipt_vision_prompt()
            try:
                for i, item in enumerate(receipts, start=1):
                    if offline_mode:
                        rec = offline_receipt_vision_extraction(item["file_name"])
                    else:
                        raw_json, _ = call_llm_vision(
                            prompt_vision,
                            item["image_bytes"],
                            mime_type=item["mime_type"],
                            model=model,
                            json_mode=True,
                            api_key=active_key,
                        )
                        rec = json.loads(raw_json)
                    rec["file_name"] = item["file_name"]
                    extracted_rows.append(rec)
                    progress.progress(i / len(receipts))
                st.session_state.receipt_out = extracted_rows
            except Exception as exc:  # noqa: BLE001
                st.error(f"Vision audit failed:\n{exc}")
            finally:
                progress.empty()

        receipt_rows = st.session_state.get("receipt_out")
        raw_df = audit_df = cat_df = None
        if receipt_rows is not None:
            raw_df, audit_df, cat_df = audit_receipt_records(
                receipt_rows, budget_limit=float(budget_limit)
            )

        st.markdown("---")
        st.markdown("### Step-by-Step Python Code")

        with st.expander("Step 1: Send photo to Gemini Vision", expanded=True):
            st.code(
                f'''import base64, json

# Base64-encode any phone photo or screenshot
b64 = base64.b64encode(open(photo_path, "rb").read()).decode()
data_url = f"data:image/png;base64,{{b64}}"

response = client.chat.completions.create(
    model="{model}",
    messages=[{{
        "role": "user",
        "content": [
            {{"type": "text", "text": prompt}},
            {{"type": "image_url", "image_url": {{"url": data_url}}}},
        ],
    }}],
    response_format={{"type": "json_object"}},
)
record = json.loads(response.choices[0].message.content)''',
                language="python",
            )

        with st.expander("Prompt Used: Receipt Photo Auditor", expanded=False):
            st.code(build_receipt_vision_prompt(), language="text")

        with st.expander("Step 2: Audit rules in Pandas", expanded=True):
            st.code(
                f'''df = pd.DataFrame(rows)

# Deterministic Python audit checks
df["math_ok"]      = (df["subtotal_inr"] + df["tax_inr"] - df["total_inr"]).abs() <= 2
df["is_duplicate"] = df.duplicated(subset=["merchant", "bill_id"], keep="first")
df["over_budget"]  = df["total_inr"] > {budget_limit}
df["missing_gst"]  = ~df["has_gstin"]''',
                language="python",
            )

        if audit_df is not None and cat_df is not None:
            st.markdown("### Step 2 Output: Expense Audit Table")

            n_total = len(audit_df)
            n_flags = int((audit_df["audit_status"] != "APPROVED").sum())
            n_dups = int(audit_df["audit_status"].str.contains("DUPLICATE").sum())
            net_spend = float(cat_df["unique_spend_inr"].sum()) if not cat_df.empty else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Photos Audited", f"{n_total}")
            m2.metric("Policy Flags", f"{n_flags}")
            m3.metric("Duplicates Blocked", f"{n_dups}")
            m4.metric("Unique Spend", f"Rs {net_spend:,.0f}")

            display_audit = audit_df.copy()
            display_audit["total_inr"] = display_audit["total_inr"].map(lambda v: f"Rs {v:,.0f}")
            display_audit["has_gstin"] = display_audit["has_gstin"].map(lambda v: "Yes" if v else "NO")
            display_audit["math_ok"] = display_audit["math_ok"].map(lambda v: "OK" if v else "MISMATCH")
            dataframe(display_audit, width="stretch", hide_index=True)

            c_cat, c_dl = st.columns([2, 1])
            with c_cat:
                st.markdown("**Unique Spend by Category (`groupby`)**")
                disp_cat = cat_df.copy()
                disp_cat["unique_spend_inr"] = disp_cat["unique_spend_inr"].map(
                    lambda v: f"Rs {v:,.0f}"
                )
                dataframe(disp_cat, width="stretch", hide_index=True)
            with c_dl:
                st.markdown("**Export CSV Report**")
                st.download_button(
                    label="Download Audit CSV",
                    data=audit_df.to_csv(index=False).encode("utf-8"),
                    file_name="receipt_policy_audit.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ------------------------------------------------------------------
    # Tab 4 — Use Case 3: Earnings & Filing Signal Extractor
    # ------------------------------------------------------------------
    with tab_earnings:
        # st.subheader("Earnings & Filing Signal Extractor")
        # st.markdown(
        #     "- Production pattern: AlphaSense, Hebbia, Bloomberg AI.\n"
        #     "- PDF readers cannot judge management tone.\n"
        #     "- LLM extracts guidance shifts and hidden risks.\n"
        #     "- Python verifies every quote against source."
        # )

        earn_src = st.radio(
            "Choose filing source",
            options=["Use sample earnings filing", "Upload PDF, TXT, or screenshot"],
            index=0,
            horizontal=True,
            key="earnings_input_source",
        )

        filing_text: str | None = None
        filing_img_bytes: bytes | None = None
        filing_img_mime = "image/png"
        chosen_filing_name: str | None = None

        if earn_src.startswith("Use"):
            chosen_filing_name = st.selectbox(
                "Pick sample corporate filing",
                options=list(SAMPLE_EARNINGS_FILINGS.keys()),
                index=1,
                key="earnings_sample_choice",
            )
            st.caption(f"**Excerpt source:** {SAMPLE_EARNINGS_SOURCES[chosen_filing_name]}")
            filing_text = st.text_area(
                "Earnings excerpt (editable)",
                value=SAMPLE_EARNINGS_FILINGS[chosen_filing_name],
                height=210,
                key=f"earnings_text_{chosen_filing_name}",
            )
        else:
            up_filing = st.file_uploader(
                "Upload filing (PDF, TXT, PNG, JPG)",
                type=["pdf", "txt", "png", "jpg", "jpeg"],
                key="earnings_file_uploader",
            )
            if up_filing is not None:
                st.caption(f"**Excerpt source:** Uploaded file `{up_filing.name}`")
                lname = up_filing.name.lower()
                if lname.endswith((".png", ".jpg", ".jpeg")):
                    filing_img_bytes = up_filing.getvalue()
                    filing_img_mime = "image/png" if lname.endswith(".png") else "image/jpeg"
                    image(filing_img_bytes, caption=up_filing.name)
                else:
                    try:
                        filing_text = extract_text_from_pdf_or_txt(
                            up_filing.name, up_filing.getvalue()
                        )
                        st.text_area(
                            "Extracted filing text",
                            value=filing_text,
                            height=200,
                            key=f"earnings_up_txt_{up_filing.name}",
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not read file.\n{exc}")
            else:
                st.info("Upload a filing PDF or screenshot.")

        ready_earn = bool((filing_text and filing_text.strip()) or filing_img_bytes)

        if button(
            "Extract Signals & Verify Quotes",
            type="primary",
            key="run_earnings",
            disabled=not ready_earn,
        ):
            try:
                if offline_mode:
                    extracted = offline_earnings_extraction(chosen_filing_name, filing_text or "")
                    raw_json = json.dumps(extracted, indent=2)
                elif filing_img_bytes is not None:
                    prompt = build_earnings_signal_prompt(None)
                    with st.spinner("Reading filing screenshot..."):
                        raw_json, _ = call_llm_vision(
                            prompt,
                            filing_img_bytes,
                            mime_type=filing_img_mime,
                            model=model,
                            json_mode=True,
                            api_key=active_key,
                        )
                    extracted = json.loads(raw_json)
                else:
                    prompt = build_earnings_signal_prompt(filing_text)
                    with st.spinner("Extracting management signals..."):
                        raw_json, _ = call_llm(
                            prompt,
                            model=model,
                            json_mode=True,
                            api_key=active_key,
                        )
                    extracted = json.loads(raw_json)

                drivers_df, risks_df, stats = verify_earnings_citations(extracted, filing_text)
                st.session_state.earnings_out = {
                    "extracted": extracted,
                    "raw_json": raw_json,
                    "drivers_df": drivers_df,
                    "risks_df": risks_df,
                    "stats": stats,
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"Extraction failed:\n{exc}")

        earn_out = st.session_state.get("earnings_out")

        st.markdown("---")
        st.markdown("### Step-by-Step Python Code")

        with st.expander("Step 1: Extract structured signals", expanded=True):
            st.code(
                f'''# Ask Gemini for tone, guidance, risks, quotes
prompt = build_earnings_signal_prompt(filing_text)
response = client.chat.completions.create(
    model="{model}",
    messages=[{{"role": "user", "content": prompt}}],
    response_format={{"type": "json_object"}},
    temperature=0.1,
)
signals = json.loads(response.choices[0].message.content)''',
                language="python",
            )

        with st.expander("Prompt Used: Earnings Signal Extraction", expanded=False):
            preview_prompt = build_earnings_signal_prompt(
                filing_text if (filing_img_bytes is None and filing_text and filing_text.strip()) else None
            )
            st.code(preview_prompt, language="text")

        with st.expander("Step 2: Ground quotes in Python", expanded=True):
            st.code(
                '''# Verify every LLM quote against source text
for item in signals["hidden_risks"]:
    verified = item["quote"].lower() in filing_text.lower()
    print(item["severity"], "| Verified:", verified)''',
                language="python",
            )

        if earn_out is not None:
            ext = earn_out["extracted"]
            stats = earn_out["stats"]

            st.markdown("### Step 2 Output: Investment Signal Card")

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Management Tone", str(ext.get("management_tone", "N/A")))
            e2.metric("Tone Score", f"{float(ext.get('tone_score', 0.0)):+.2f}")
            e3.metric("Guidance Shift", str(ext.get("guidance_direction", "N/A")))
            e4.metric(
                "Quotes Verified",
                f"{stats['verified_quotes']} / {stats['total_quotes']}",
            )

            headline = ext.get("headline_take", "")
            tone = str(ext.get("management_tone", "")).lower()
            banner = f"**{ext.get('company', '')} ({ext.get('quarter', '')})**  \n{headline}"
            if tone == "bullish":
                st.success(banner)
            elif tone == "defensive":
                st.error(banner)
            else:
                st.warning(banner)

            st.markdown("**Key Drivers (with Source Quotes):**")
            dataframe(earn_out["drivers_df"], width="stretch", hide_index=True)

            st.markdown("**Hidden Risks (with Severity & Quotes):**")
            dataframe(earn_out["risks_df"], width="stretch", hide_index=True)

            with st.expander("Inspect Raw Signal JSON", expanded=False):
                st.code(earn_out["raw_json"], language="json")
