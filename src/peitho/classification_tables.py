"""
Per-class recall and confusion matrices for the article's appendix.

Reads the stage 1 prediction files of the three conditions (zero-shot, CoT
and Peitho) on SemEval-2017 Task 4A and TASS 2019 PE, and writes, for each
dataset and condition, the per-class recall and the row-normalized confusion
matrix (rows: gold label, columns: predicted label). Every condition is
scored with the same code, so the numbers are comparable.

A prediction that cannot be parsed or is not one of the dataset labels is
"invalid". By default invalid predictions are excluded, as in the stage 1
metrics of the article (Peitho: 63 in SemEval-2017, 2 in TASS 2019 PE); with
``--invalid error`` they are kept and counted as errors in a separate column.

Usage:
    python classification_tables.py --predictions <folder> --out <folder> [--invalid exclude|error]

The predictions folder must contain:
    semeval2017_{zeroshot,cot,peitho}_predictions.json
    tass2019pe_{zeroshot,cot,peitho}_predictions.json
"""

import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path

DATASETS = {
    "semeval2017": ["positive", "negative", "neutral"],
    "tass2019pe": ["P", "N", "NEU", "NONE"],
}
CONDITIONS = ["zeroshot", "cot", "peitho"]


def predicted_label(record: dict) -> str:
    """Return the predicted label stored in the 'convergence' field."""
    conv = record.get("convergence", "")
    if isinstance(conv, str):
        try:
            conv = ast.literal_eval(conv)
        except (ValueError, SyntaxError):
            try:
                conv = json.loads(conv)
            except ValueError:
                return ""
    if isinstance(conv, dict):
        return str(conv.get("sentiment_label", "")).strip()
    return ""


def score(records: list[dict], labels: list[str], invalid: str = "exclude") -> dict:
    pairs, n_invalid = [], 0
    for r in records:
        gold = str(r["gold_label"]).strip()
        pred = predicted_label(r)
        if pred not in labels:
            n_invalid += 1
            if invalid == "exclude":
                continue
            pred = "invalid"
        pairs.append((gold, pred))
    counts = Counter(pairs)
    gold_n = Counter(g for g, _ in pairs)
    recall = {g: counts[(g, g)] / gold_n[g] if gold_n[g] else float("nan") for g in labels}
    cols = labels + (["invalid"] if invalid == "error" else [])
    matrix = {g: {p: counts[(g, p)] for p in cols} for g in labels}
    emitted = Counter(p for _, p in pairs)
    return {"n": len(pairs), "n_invalid": n_invalid, "gold_n": dict(gold_n), "recall": recall,
            "matrix": matrix, "emitted": dict(emitted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--invalid", choices=["exclude", "error"], default="exclude")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recall_rows, matrix_rows = [], []
    for dataset, labels in DATASETS.items():
        for cond in CONDITIONS:
            path = args.predictions / f"{dataset}_{cond}_predictions.json"
            with open(path, encoding="utf-8") as f:
                res = score(json.load(f), labels, args.invalid)
            print(f"\n{dataset} / {cond}: n = {res['n']} (invalid: {res['n_invalid']}, "
                  f"{args.invalid}d), emitted = {res['emitted']}")
            for g in labels:
                n_g = res["gold_n"].get(g, 0)
                recall_rows.append({"dataset": dataset, "condition": cond, "class": g,
                                    "gold_n": n_g, "recall": res["recall"][g],
                                    "times_emitted": res["emitted"].get(g, 0)})
                row = res["matrix"][g]
                normalized = {p: (v / n_g if n_g else float("nan")) for p, v in row.items()}
                matrix_rows.append({"dataset": dataset, "condition": cond, "gold": g,
                                    "gold_n": n_g, **{f"n_{p}": v for p, v in row.items()},
                                    **{f"prop_{p}": v for p, v in normalized.items()}})
                print(f"  {g:<9} n={n_g:<5} recall={res['recall'][g]:.3f}  "
                      + "  ".join(f"{p}:{normalized[p]:.3f}" for p in row))

    for name, rows in [("per_class_recall.csv", recall_rows), ("confusion_matrices.csv", matrix_rows)]:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(args.out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"\nSaved per_class_recall.csv and confusion_matrices.csv to {args.out}")


if __name__ == "__main__":
    main()
