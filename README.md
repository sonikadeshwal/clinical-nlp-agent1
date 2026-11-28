# 🩺 Clinical NLP Agent

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://clinical-nlp-agent1-bmt32kzsvbixjugh49z8lk.streamlit.app/)

**Live demo:** https://clinical-nlp-agent1-bmt32kzsvbixjugh49z8lk.streamlit.app/

An AI agent that reads unstructured clinical notes (physician notes, discharge summaries, lab reports) and produces:

1. a **chronological medical summary**
2. an **event timeline**
3. suggested **ICD-10-CM diagnosis codes**, with a **human review** step before anything is approved

> **Decision-support demo only. Not for real billing or patient care.** Use only public, de-identified sample notes.

*(If the demo is asleep, click the wake-up button. Free apps sleep after inactivity.)*

## How it works

```
Note -> clean + split into sections -> LLM extracts events, diagnoses, labs
     -> timeline sorted by date -> chronological summary
     -> each confirmed diagnosis: search ICD-10-CM list (top 10) -> LLM picks one
     -> human review (edit / approve) -> download CSV
```

1. **Ingest**: cleans the text, splits it into sections (history, assessment, plan, etc.) and finds dates.
2. **Extract** (Groq, `gpt-oss-120b` with automatic fallback to other models): events, diagnoses marked as confirmed / suspected / history / ruled out, and lab values.
3. **Timeline**: events are sorted by date when every event has a readable date, otherwise the order written in the note is kept.
4. **Summary**: written only from the extracted facts.
5. **Coding with retrieval**: each confirmed diagnosis is searched in the official ICD-10-CM list (TF-IDF) and the top 10 candidate codes are retrieved. The LLM can only choose from those 10. Any code outside the list is rejected, so codes cannot be made up.
6. **Human review**: the user can edit codes, tick Approve and download the approved codes as CSV.

Suspected and ruled-out conditions are shown but not coded.

## Tech stack (all free)
Python, Streamlit, Groq API, scikit-learn (TF-IDF), pandas, pypdf

## Project structure
```
app.py             Streamlit app
pipeline.py        all the logic (extraction, timeline, summary, coding)
evaluate.py        precision / recall / F1 for codes, ROUGE-L for summaries
requirements.txt
data/
  icd10cm_codes_2026.txt   official CMS ICD-10-CM code list
  mtsamples.csv            sample notes (Kaggle: Medical Transcriptions)
```

## Run locally
```bash
pip install -r requirements.txt

# Windows CMD:    set GROQ_API_KEY=your_key
# Mac / Linux:    export GROQ_API_KEY=your_key
streamlit run app.py
```
Get a free Groq key at https://console.groq.com

## Deploy on Streamlit Community Cloud (free)
1. Push this repo to GitHub (keep the two files inside `data/`).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, select this repo, branch `main`, main file `app.py`.
3. **Advanced settings -> Secrets**: `GROQ_API_KEY = "your_key"`
4. Deploy.

## Evaluation
```bash
pip install rouge-score
python evaluate.py my_eval.csv --limit 50
```
CSV columns: `note`, `gold_codes` (separated by `;`), optional `reference_summary`.
Reports exact-code and 3-character-category precision, recall and F1, plus ROUGE-L for summaries.

## Data and ethics
- The deployed app uses **MTSamples** only (public sample transcriptions).
- Real patient datasets such as MIMIC must never be sent to an external API or placed in a public app. Evaluate them locally with Ollama:
  `LLM_BACKEND=ollama OLLAMA_MODEL=llama3.1:8b python evaluate.py my_eval.csv`
- The ICD-10-CM list comes from CMS.gov.

## Limitations
- Free-tier rate limits on the Groq API.
- Notes longer than 9,000 characters are truncated (the app shows a warning).
- Code search is keyword based (TF-IDF), so unusual wording can miss the right code.
- LLM extraction can miss or misread details, which is why human review is required.
- Not validated for clinical or billing use.

## Author
**Sonika Deshwal**, B.Tech CSE (AI & ML), Lovely Professional University
GitHub: [sonikadeshwal](https://github.com/sonikadeshwal) · Portfolio: [sonikadeshwal.netlify.app](https://sonikadeshwal.netlify.app)
