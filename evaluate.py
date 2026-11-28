"""
Evaluate the agent against gold ICD-10 codes (and optionally reference summaries).

Input CSV columns:
    note              the clinical note text
    gold_codes        ICD-10 codes separated by ; or , (dots optional)
    reference_summary (optional) a human-written summary for ROUGE

Usage:
    python evaluate.py my_eval.csv --limit 50 --sleep 5  (pip install rouge-score first)

For MIMIC data run LOCALLY with Ollama so no patient text leaves your laptop:
    LLM_BACKEND=ollama OLLAMA_MODEL=llama3.1:8b python evaluate.py my_eval.csv
Only keep ICD-10 gold codes (MIMIC also has ICD-9, filter icd_version == 10).
"""
import argparse
import re
import time

import pandas as pd

import pipeline


def norm(code):
    return re.sub(r"[^A-Z0-9]", "", str(code).upper())


def to_set(s):
    if pd.isna(s):
        return set()
    return {norm(c) for c in re.split(r"[;,|\s]+", str(s)) if norm(c)}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between notes (Groq rate limit)")
    ap.add_argument("--out", default="eval_results.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    tot = {"full": [0, 0, 0], "cat": [0, 0, 0]}  # tp, fp, fn
    rouge_scores, rows = [], []
    scorer = None
    if "reference_summary" in df.columns:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    for i, row in df.iterrows():
        try:
            res = pipeline.analyze_note(str(row["note"]))
        except Exception as e:
            print(f"[{i}] failed: {e}")
            continue
        pred = {norm(d["code"]) for d in res["diagnoses"] if d["code"]}
        gold = to_set(row["gold_codes"])
        for key, (p_set, g_set) in {
            "full": (pred, gold),
            "cat": ({c[:3] for c in pred}, {c[:3] for c in gold}),
        }.items():
            tot[key][0] += len(p_set & g_set)
            tot[key][1] += len(p_set - g_set)
            tot[key][2] += len(g_set - p_set)
        r_l = None
        if scorer is not None and isinstance(row.get("reference_summary"), str):
            r_l = scorer.score(row["reference_summary"], res["summary"])["rougeL"].fmeasure
            rouge_scores.append(r_l)
        rows.append({"row": i, "pred": ";".join(sorted(pred)), "gold": ";".join(sorted(gold)), "rougeL": r_l})
        print(f"[{i}] pred={sorted(pred)} gold={sorted(gold)}")
        time.sleep(args.sleep)

    print("\n=== RESULTS ===")
    for key, name in (("full", "Exact code"), ("cat", "3-character category")):
        p, r, f = prf(*tot[key])
        print(f"{name}: precision={p} recall={r} F1={f}")
    if rouge_scores:
        print(f"ROUGE-L (summary): {sum(rouge_scores) / len(rouge_scores):.3f}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved per-note results to {args.out}")


if __name__ == "__main__":
    main()
