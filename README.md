# Clinical NLP Agent

Reads physician notes, discharge summaries and lab reports, then produces:
1. a chronological medical summary
2. an event timeline
3. suggested ICD-10-CM billing codes, with a human review step

**Decision-support demo only. Not for real billing or patient care.**

## How it works
1. **Ingest**: clean the text, split into sections, find dates
2. **Extract** (Groq, Llama 3.3 70B): events, diagnoses (confirmed / suspected / history / ruled out), labs
3. **Timeline**: events sorted by date (only when every event has a readable date)
4. **Summary** (Groq): chronological summary written only from the extracted facts
5. **Coding (retrieval + LLM)**: each confirmed diagnosis is searched in the official ICD-10-CM list (TF-IDF) and the top 10 candidate codes are retrieved. The LLM may only choose from those 10, any code outside the list is rejected, so codes cannot be invented.
6. **Review**: the user edits / approves codes and downloads a CSV

## Files
```
app.py            Streamlit app
pipeline.py       all the logic
evaluate.py       precision / recall / F1 for codes, ROUGE for summaries
requirements.txt
data/
  icd10cm_codes_2026.txt   official CMS ICD-10-CM code list (the "codes" file, not "addenda")
  mtsamples.csv            sample notes from Kaggle (Medical Transcriptions)
```

## Run locally
```bash
pip install -r requirements.txt
# Windows CMD:  set GROQ_API_KEY=your_key      Mac/Linux: export GROQ_API_KEY=your_key
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a public GitHub repo (including the two files in `data/`).
2. share.streamlit.io -> sign in with GitHub -> **Create app** -> pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings -> Secrets**, paste: `GROQ_API_KEY = "your_key"`
4. Deploy.

## Evaluate
```bash
pip install rouge-score
python evaluate.py my_eval.csv --limit 50
```

## Data and ethics
- The deployed app uses MTSamples only (public, de-identified sample transcriptions).
- MIMIC data must never be sent to an external API or put in a public app. Evaluate on MIMIC locally with Ollama:
  `LLM_BACKEND=ollama OLLAMA_MODEL=llama3.1:8b python evaluate.py my_eval.csv`
- Limitations: free Groq rate limits, notes over 9000 characters are truncated, TF-IDF search is keyword based, and LLM extraction can miss things, so human review is required.
