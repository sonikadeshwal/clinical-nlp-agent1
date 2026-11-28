import io
import os

import pandas as pd
import streamlit as st

import pipeline

st.set_page_config(page_title="Clinical NLP Agent", page_icon="🩺", layout="wide")

MTSAMPLES_PATH = os.path.join("data", "mtsamples.csv")

# Streamlit Cloud exposes top-level secrets as environment variables already.
# Fallback: read st.secrets only if a secrets file exists (avoids a red error box locally).
if not os.getenv("GROQ_API_KEY"):
    for _p in (os.path.expanduser("~/.streamlit/secrets.toml"), os.path.join(".streamlit", "secrets.toml")):
        if os.path.exists(_p):
            try:
                if "GROQ_API_KEY" in st.secrets:
                    os.environ["GROQ_API_KEY"] = str(st.secrets["GROQ_API_KEY"])
            except Exception:
                pass
            break


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_mtsamples():
    if not os.path.exists(MTSAMPLES_PATH):
        return None
    df = pd.read_csv(MTSAMPLES_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    if "transcription" not in df.columns:
        return None
    df = df.dropna(subset=["transcription"]).reset_index(drop=True)
    if "medical_specialty" not in df.columns:
        df["medical_specialty"] = "Unknown"
    if "sample_name" not in df.columns:
        df["sample_name"] = "Sample"
    df["medical_specialty"] = df["medical_specialty"].astype(str).str.strip()
    return df


def read_upload(file):
    name = file.name.lower()
    data = file.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return data.decode("utf-8", errors="ignore")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write(
        "Reads a clinical note and produces a chronological summary, a timeline, "
        "and suggested ICD-10-CM codes."
    )
    st.warning(
        "Decision-support demo only. Not for real billing or patient care. "
        "Use only de-identified or sample notes."
    )
    if os.getenv("LLM_BACKEND", "groq").lower() != "ollama" and not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Groq API key", type="password", help="Free key from console.groq.com")
        if key:
            os.environ["GROQ_API_KEY"] = key.strip()
    st.caption(f"Model: {pipeline.GROQ_MODEL}")
    st.caption("Codes are retrieved from the ICD-10-CM list first, so the model cannot invent codes.")

st.title("🩺 Clinical NLP Agent")
st.caption("Physician notes → chronological summary → ICD-10-CM codes, with human review")

# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
mode = st.radio("Note source", ["Paste text", "Upload file (txt / pdf)", "MTSamples example"], horizontal=True)
note_text = ""

if mode == "Paste text":
    note_text = st.text_area("Clinical note", height=300, key="paste_note")

elif mode == "Upload file (txt / pdf)":
    up = st.file_uploader("Upload a note", type=["txt", "pdf"])
    if up is not None:
        content = read_upload(up)
        note_text = st.text_area("Extracted text (you can edit)", value=content, height=300,
                                 key=f"upload_{up.name}_{up.size}")

else:
    df = load_mtsamples()
    if df is None:
        st.info("Put the MTSamples CSV at data/mtsamples.csv to use this option.")
    else:
        specs = sorted(df["medical_specialty"].unique())
        spec = st.selectbox("Specialty", specs)
        sub = df[df["medical_specialty"] == spec].head(300)
        idx = st.selectbox(
            "Sample",
            sub.index.tolist(),
            format_func=lambda i: f"{df.loc[i, 'sample_name']} (#{i})",
        )
        note_text = st.text_area("Note", value=df.loc[idx, "transcription"], height=300, key=f"sample_{idx}")

run = st.button("Analyze note", type="primary", disabled=not note_text.strip())

if run:
    try:
        with st.spinner("Reading the note, building the timeline and finding codes..."):
            st.session_state["result"] = pipeline.analyze_note(note_text)
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"Something went wrong: {e}")

# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
res = st.session_state.get("result")
if res:
    for w in res["warnings"]:
        st.warning(w)

    tab_sum, tab_time, tab_dx, tab_lab, tab_sec = st.tabs(
        ["Summary", "Timeline", "Diagnoses & ICD-10 (review)", "Labs", "Sections"]
    )

    with tab_sum:
        st.subheader("Chronological summary")
        st.write(res["summary"])

    with tab_time:
        st.subheader("Timeline")
        if res["events"]:
            tl = pd.DataFrame(res["events"]).rename(columns={"date": "Date", "event": "Event", "type": "Type"})
            tl.insert(0, "#", range(1, len(tl) + 1))
            st.dataframe(tl, use_container_width=True, hide_index=True)
        else:
            st.info("No events found.")

    with tab_dx:
        st.subheader("Diagnoses and suggested codes")
        st.caption("Human review: edit a code if it is wrong, tick Approve for the ones you accept, then download.")
        if res["diagnoses"]:
            rows = []
            for d in res["diagnoses"]:
                rows.append({
                    "Approve": False,
                    "Diagnosis": d["text"],
                    "Status": d["status"],
                    "ICD-10": d["code"],
                    "Code description": d["code_description"],
                    "Match score": d["score"],
                    "Reason": d["reason"],
                    "Evidence": d["evidence"],
                })
            edited = st.data_editor(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
                disabled=["Diagnosis", "Status", "Code description", "Match score", "Reason", "Evidence"],
                column_config={"Approve": st.column_config.CheckboxColumn("Approve")},
                key="dx_editor",
            )
            approved = edited[(edited["Approve"]) & (edited["ICD-10"].astype(str).str.strip() != "")]
            st.write(f"Approved codes: **{len(approved)}**")
            st.download_button(
                "Download approved codes (CSV)",
                data=approved.drop(columns=["Approve"]).to_csv(index=False).encode("utf-8"),
                file_name="approved_icd10_codes.csv",
                mime="text/csv",
                disabled=approved.empty,
            )
        else:
            st.info("No diagnoses found.")

    with tab_lab:
        st.subheader("Lab values")
        if res["labs"]:
            st.dataframe(pd.DataFrame(res["labs"]), use_container_width=True, hide_index=True)
        else:
            st.info("No lab values found.")

    with tab_sec:
        st.subheader("Detected sections")
        for head, body in res["sections"]:
            with st.expander(head):
                st.write(body)
