import io
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pipeline import enrich_course_row, get_groq_client

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(
    page_title="EdTech Catalog Enrichment Workflow",
    page_icon="📚",
    layout="wide",
)

st.title("📚 EdTech Catalog Enrichment Workflow")
st.caption("Groq-powered attribute extraction, grounded summaries, Urdu localization & syllabus/quiz conflict flagging.")

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Loaded from .env / Streamlit Secrets by default.",
    )
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input

    confidence_cutoff = st.slider("Auto-Approve Confidence Threshold", 0.50, 0.99, 0.85, 0.01)
    st.divider()
    st.markdown("**Model:** `openai/gpt-oss-20b` (strict JSON)")
    st.markdown("**Engine:** `pandas` + `pyarrow`")

# Upload or use sample data
uploaded_file = st.file_uploader("Upload raw course catalog CSV", type=["csv"])

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, dtype_backend="pyarrow")
elif os.path.exists("sample_courses.csv"):
    st.info("No file uploaded — previewing `sample_courses.csv`. Upload your own CSV anytime.")
    df_raw = pd.read_csv("sample_courses.csv", dtype_backend="pyarrow")
else:
    df_raw = pd.DataFrame()

tab_ingest, tab_review, tab_export = st.tabs(["1. Ingest & Run", "2. Human Review Queue", "3. Export Clean Catalog"])

with tab_ingest:
    st.subheader("Raw Course Records")
    if not df_raw.empty:
        st.dataframe(df_raw, use_container_width=True, hide_index=True)

        if st.button("🚀 Run Enrichment Pipeline", type="primary"):
            try:
                client = get_groq_client()
            except ValueError as e:
                st.error(str(e))
                st.stop()

            results = []
            progress = st.progress(0, text="Enriching courses with Groq...")
            records = df_raw.fillna("").to_dict(orient="records")

            for i, row in enumerate(records):
                try:
                    enriched = enrich_course_row(client, row)
                    # Apply UI threshold override dynamically
                    if enriched["confidence_score"] < confidence_cutoff and enriched["status"] == "Auto-Approved":
                        enriched["status"] = "Needs Review"
                        enriched["flags"] = f"Below UI threshold ({confidence_cutoff:.2f})"
                    results.append(enriched)
                except Exception as exc:
                    results.append({
                        "course_id": row.get("course_id", ""),
                        "raw_title": row.get("raw_title", ""),
                        "status": "Error",
                        "flags": str(exc),
                    })
                progress.progress((i + 1) / len(records), text=f"Processed {i + 1}/{len(records)} courses")

            st.session_state["enriched_df"] = pd.DataFrame(results)
            st.success("Enrichment complete! Open the **2. Human Review Queue** tab to inspect and approve.")
    else:
        st.warning("Upload a CSV file or add `sample_courses.csv` to get started.")

with tab_review:
    st.subheader("Side-by-Side Review & Edit Queue")
    if "enriched_df" not in st.session_state:
        st.info("Run the enrichment pipeline in Tab 1 first.")
    else:
        df_res = st.session_state["enriched_df"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Courses", len(df_res))
        c2.metric("Auto-Approved", int((df_res["status"] == "Auto-Approved").sum()))
        c3.metric("Needs Review / Flagged", int((df_res["status"] == "Needs Review").sum()))

        edited_df = st.data_editor(
            df_res,
            use_container_width=True,
            hide_index=True,
            column_config={
                "status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Auto-Approved", "Needs Review", "Approved by Reviewer", "Rejected"],
                    required=True,
                ),
                "confidence_score": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
            key="review_editor",
        )
        st.session_state["approved_df"] = edited_df

with tab_export:
    st.subheader("Export Enriched Catalog")
    final_df = st.session_state.get("approved_df", st.session_state.get("enriched_df"))
    if final_df is None:
        st.info("Nothing to export yet. Run the pipeline in Tab 1.")
    else:
        csv_bytes = final_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Clean CSV",
            data=csv_bytes,
            file_name="enriched_edtech_catalog.csv",
            mime="text/csv",
        )

        parquet_buf = io.BytesIO()
        final_df.to_parquet(parquet_buf, engine="pyarrow", index=False)
        st.download_button(
            label="⬇️ Download Parquet (PyArrow)",
            data=parquet_buf.getvalue(),
            file_name="enriched_edtech_catalog.parquet",
            mime="application/octet-stream",
        )
