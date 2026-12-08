"""
PEITHO — Ablation Benchmarks
============================
Evaluates and compares the baseline techniques (zero_shot, cot) of one dataset,
using the dataset's official metrics. For each technique it writes a summary,
one file per error pattern with the model's responses, and all correct cases;
with two or more techniques it also writes comparison.md.

Select the dataset with DATASET below:
  semeval2017  SemEval-2017 Task 4A (positive / negative / neutral)
               AvgRec, Macro-F1, F1^PN, Accuracy, Micro-F1
  semeval2018  SemEval-2018 Task 3A (irony / not_irony)
               F1(irony) (official), Macro-F1, Accuracy, Micro-F1

Input files (results/classification/raw/):
  - ablation_zero_shot_<dataset>.json  (technique: "zero_shot")
  - ablation_cot_<dataset>.json        (technique: "cot")

The full-pipeline file is looked for next to this script, not in raw/, so the
published comparison.md compares the two baselines only.

Usage (from src/):
    # Auto-detect the ablation files of DATASET:
    python -m peitho.res_ablation

    # Give the files explicitly:
    python -m peitho.res_ablation \\
        ablation_zero_shot_semeval2017.json \\
        ablation_cot_semeval2017.json \\
        [results_full.json] \\
        [--output diagnostics_ablation_semeval2017]
"""

import json
import sys
import os
import glob
import argparse
from collections import Counter

from peitho.paths import RAW_DIR, classification_path

# ============================================================
# CONFIG
# ============================================================

DATASET = "semeval2017"   # "semeval2017" | "semeval2018"

# Metric columns, in order: (name, key, official).
# Keys are the ones returned by compute_metrics().
DATASET_CONFIG = {
    "semeval2017": {
        "task": "SemEval-2017 Task 4A",
        "labels": ["positive", "negative", "neutral"],
        "polar_labels": ["positive", "negative"],   # for F1^PN
        "metrics": [
            ("AvgRec", "avg_rec", False),
            ("Macro-F1", "macro_f1", False),
            ("F1^PN", "f1_pn", False),
            ("Accuracy", "accuracy", False),
            ("Micro-F1", "micro_f1", False),
        ],
        "official_note": None,
    },
    "semeval2018": {
        "task": "SemEval-2018 Task 3A",
        "labels": ["irony", "not_irony"],
        "positive_class": "irony",                  # for F1(irony)
        "metrics": [
            ("F1(irony)", "f1_positive", True),
            ("Macro-F1", "macro_f1", False),
            ("Accuracy", "accuracy", False),
            ("Micro-F1", "micro_f1", False),
        ],
        "official_note": "> **F1(irony)** is the official metric for SemEval-2018 Task 3A leaderboard ranking.",
    },
}

CFG = DATASET_CONFIG[DATASET]
LABELS = CFG["labels"]
LABEL_MAP = {label: label.title() for label in LABELS}   # display names (confusion matrix, comparison)

TECHNIQUE_DISPLAY = {
    "zero_shot": "Zero-Shot",
    "cot": "Chain-of-Thought (CoT)",
    "full": "Full Pipeline (4 SECs)",
}


def metric_header(name: str, official: bool) -> str:
    return f"{name} *(official)*" if official else name


# ============================================================
# HELPERS — EXTRACTION
# ============================================================

def extract_pred(item: dict) -> str | None:
    """Prediction from convergence.sentiment_label."""
    conv = item.get("convergence")
    if not conv or "sentiment_label" not in conv:
        return None
    return conv["sentiment_label"].lower().strip()


def extract_gold(item: dict) -> str | None:
    """Gold label, if it is one of the dataset's labels."""
    gold = item.get("gold_label", "").lower().strip()
    return gold if gold in LABELS else None


def detect_technique(item: dict) -> str:
    """Technique of an item: zero_shot, cot or full."""
    technique = item.get("technique", "")
    if technique in ("zero_shot", "cot"):
        return technique
    if "relevance" in item:
        return "full"
    return "unknown"


# ============================================================
# HELPERS — METRICS
# ============================================================

def compute_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Per-class stats and aggregate metrics.

    Args:
        pairs: list of (gold_label, pred_label)

    Returns:
        dict with stats, avg_rec, macro_f1, accuracy, micro_f1 and, depending
        on the dataset, f1_pn or f1_positive.
    """
    stats = {}
    for cls in LABELS:
        tp = sum(1 for g, p in pairs if g == cls and p == cls)
        fp = sum(1 for g, p in pairs if g != cls and p == cls)
        fn = sum(1 for g, p in pairs if g == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        stats[cls] = {
            "precision":  prec,
            "recall":     rec,
            "f1":         f1,
            "tp":         tp,
            "fp":         fp,
            "fn":         fn,
            "gold_count": sum(1 for g, _ in pairs if g == cls),
            "pred_count": sum(1 for _, p in pairs if p == cls),
        }

    m = {"stats": stats}
    m["avg_rec"]  = sum(stats[c]["recall"] for c in LABELS) / len(LABELS)
    m["macro_f1"] = sum(stats[c]["f1"] for c in LABELS) / len(LABELS)
    if "polar_labels" in CFG:
        polar = CFG["polar_labels"]
        m["f1_pn"] = sum(stats[c]["f1"] for c in polar) / len(polar)
    if "positive_class" in CFG:
        m["f1_positive"] = stats[CFG["positive_class"]]["f1"]
    m["accuracy"] = sum(1 for g, p in pairs if g == p) / len(pairs) if pairs else 0.0

    total_tp = sum(stats[c]["tp"] for c in LABELS)
    total_fp = sum(stats[c]["fp"] for c in LABELS)
    total_fn = sum(stats[c]["fn"] for c in LABELS)
    micro_p  = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r  = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    m["micro_f1"] = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    return m


# ============================================================
# HELPERS — LOADING
# ============================================================

def load_and_classify(path: str) -> tuple[list[dict], int]:
    """Load an ablation (or full-pipeline) JSON.

    Returns:
        (evaluated_items, skipped_count)
        Each evaluated item gets: _gold, _pred, _correct, _technique
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    evaluated, skipped = [], 0
    for item in data:
        gold = extract_gold(item)
        pred = extract_pred(item)
        if not gold or not pred or pred not in LABELS:
            skipped += 1
            continue
        item["_gold"]      = gold
        item["_pred"]      = pred
        item["_correct"]   = gold == pred
        item["_technique"] = detect_technique(item)
        evaluated.append(item)

    return evaluated, skipped


# ============================================================
# HELPERS — TRACE FORMAT
# ============================================================

def format_trace(item: dict) -> str:
    """Reasoning trace of one item."""
    lines = []
    lines.append("### Tweet")
    lines.append("```")
    lines.append(item.get("comment", "[no text]"))
    lines.append("```")
    lines.append("")

    gold      = item.get("_gold") or extract_gold(item) or "?"
    pred      = item.get("_pred") or extract_pred(item) or "?"
    technique = item.get("_technique", item.get("technique", "?"))

    lines.append(f"**Gold:** {gold}  ")
    lines.append(f"**Predicted:** {pred}  ")
    lines.append(f"**Technique:** {TECHNIQUE_DISPLAY.get(technique, technique)}  ")
    lines.append(f"**Elapsed:** {item.get('elapsed_seconds', '?')}s  ")
    lines.append("")

    if technique == "zero_shot":
        lines.append("#### RAW RESPONSE (Zero-Shot)")
        lines.append("")
        lines.append((item.get("raw_response") or "[no response]").strip())
        lines.append("")

    elif technique == "cot":
        lines.append("#### CHAIN-OF-THOUGHT REASONING")
        lines.append("")
        lines.append((item.get("raw_response") or "[no response]").strip())
        lines.append("")

    elif technique == "full":
        for sec_key, sec_label in [
            ("relevance",   "SEC 1 — RELEVANCE"),
            ("implication", "SEC 2 — IMPLICATION"),
            ("coping",      "SEC 3 — COPING"),
            ("normative",   "SEC 4 — NORMATIVE"),
        ]:
            lines.append(f"#### {sec_label}")
            lines.append("")
            lines.append((item.get(sec_key) or "[no output]").strip())
            lines.append("")

    lines.append("#### CONVERGENCE")
    lines.append("")
    conv = item.get("convergence")
    if conv:
        lines.append(f"**Label:** {conv.get('sentiment_label', '?')}")
        lines.append("")
        lines.append(conv.get("reasoning", "[no reasoning]").strip())
    else:
        lines.append("[no convergence output]")
    lines.append("")

    return "\n".join(lines)


# ============================================================
# HELPERS — MARKDOWN
# ============================================================

def write_metrics_table(lines: list[str], m: dict) -> None:
    lines += ["| Metric | Value |", "|--------|-------|"]
    for name, key, official in CFG["metrics"]:
        if official:
            lines.append(f"| **{name}** *(official)* | **{m[key]:.4f}** |")
        else:
            lines.append(f"| {name} | {m[key]:.4f} |")
    lines.append("")


def write_per_class_table(lines: list[str], stats: dict) -> None:
    lines += [
        "| Class | Precision | Recall | F1 | Gold | Pred |",
        "|-------|-----------|--------|----|------|------|",
    ]
    for cls in LABELS:
        s = stats[cls]
        lines.append(
            f"| {cls} | {s['precision']:.4f} | {s['recall']:.4f} | "
            f"{s['f1']:.4f} | {s['gold_count']} | {s['pred_count']} |"
        )
    lines.append("")


def write_confusion_matrix(lines: list[str], pairs: list[tuple]) -> None:
    header = "| Gold \\ Pred | " + " | ".join(LABEL_MAP[l] for l in LABELS) + " |"
    sep    = "|------------|" + "|".join("-------:" for _ in LABELS) + "|"
    lines += [header, sep]
    confusion = Counter(pairs)
    for g in LABELS:
        row = [str(confusion.get((g, p), 0)) for p in LABELS]
        lines.append(f"| {g} | {' | '.join(row)} |")
    lines.append("")


def key_to_filename(key: str) -> str:
    return key.replace(">", "_to_")


# ============================================================
# HELPERS — FILE DETECTION
# ============================================================

def find_ablation_files() -> list[str]:
    """Look for the dataset's ablation files in results/classification/raw/."""
    patterns = [f"ablation_*_{DATASET}.json", f"ablation_{DATASET}*.json"]
    script_dir = str(RAW_DIR)
    candidates = []
    for pattern in patterns:
        candidates.extend(glob.glob(os.path.join(script_dir, pattern)))

    if not candidates:
        for pattern in patterns:
            candidates.extend(glob.glob(pattern))

    return sorted(set(candidates))


def find_full_pipeline_file() -> str | None:
    """Look for the full-pipeline file next to this script (see module docstring)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    files = glob.glob(os.path.join(script_dir, f"results_{DATASET}*.json"))
    if files:
        return sorted(files)[-1]
    return None


# ============================================================
# REPORT PER TECHNIQUE
# ============================================================

def generate_report(
    evaluated: list[dict],
    skipped: int,
    technique: str,
    source_file: str,
    output_dir: str,
) -> dict:
    """Write summary.md, the error files and correct_all.md for one technique.

    Returns:
        dict with the metrics (for the comparison)
    """
    tech_label = TECHNIQUE_DISPLAY.get(technique, technique)
    tech_dir   = os.path.join(output_dir, technique)
    os.makedirs(tech_dir, exist_ok=True)

    pairs = [(it["_gold"], it["_pred"]) for it in evaluated]
    m = compute_metrics(pairs)

    error_groups   = {}
    correct_groups = {}
    for item in evaluated:
        if item["_correct"]:
            correct_groups.setdefault(item["_gold"], []).append(item)
        else:
            key = f"{item['_gold']}>{item['_pred']}"
            error_groups.setdefault(key, []).append(item)

    total_errors  = sum(len(v) for v in error_groups.values())
    total_correct = sum(len(v) for v in correct_groups.values())
    total_elapsed = sum(it.get("elapsed_seconds", 0) for it in evaluated)
    n             = len(evaluated)

    # ── summary.md ──────────────────────────────────────────
    lines = [
        f"# PEITHO — Ablation Benchmarks ({tech_label})",
        "",
        f"**Source file:** `{os.path.basename(source_file)}`  ",
        f"**Technique:** {tech_label}  ",
        f"**Dataset:** {CFG['task']}  ",
        f"**Classes:** {', '.join(LABELS)}  ",
        f"**Total evaluated:** {n} (skipped: {skipped})  ",
        f"**Correct:** {total_correct}  ",
        f"**Errors:** {total_errors}  ",
        "",
        "## Metrics",
        "",
    ]
    if CFG["official_note"]:
        lines += [CFG["official_note"], ""]
    write_metrics_table(lines, m)

    lines += ["## Per-Class Metrics", ""]
    write_per_class_table(lines, m["stats"])

    lines += ["## Confusion Matrix", ""]
    write_confusion_matrix(lines, pairs)

    lines += [
        "## Error Distribution",
        "",
        "| Pattern | Count | % of Total Errors | File |",
        "|---------|-------|------------------:|------|",
    ]
    for key in sorted(error_groups, key=lambda k: -len(error_groups[k])):
        n_err = len(error_groups[key])
        fname = f"errors_{key_to_filename(key)}.md"
        pct   = n_err / total_errors * 100 if total_errors else 0
        lines.append(f"| {key} | {n_err} | {pct:.1f}% | `{fname}` |")
    lines.append("")

    # Resource usage (time only; the baselines do not record tokens)
    if n > 0 and total_elapsed > 0:
        lines += [
            "## Resource Usage",
            "",
            "| Metric | Total | Avg per Tweet |",
            "|--------|------:|--------------:|",
            f"| Time (seconds) | {total_elapsed:,.1f} | {total_elapsed/n:.2f} |",
            "",
        ]

    with open(os.path.join(tech_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ── Error files ─────────────────────────────────────────
    for key, items in error_groups.items():
        fname = f"errors_{key_to_filename(key)}.md"
        g_label, p_label = key.split(">")
        err_lines = [
            f"# Errors: {key}",
            "",
            f"**Total:** {len(items)} errors  ",
            f"**Pattern:** Gold={g_label}, Predicted={p_label}  ",
            "",
            "---",
            "",
        ]
        for idx, item in enumerate(items, 1):
            err_lines += [
                f"## Error {idx}/{len(items)} — ID: {item.get('index', '?')}",
                "",
                format_trace(item),
                "---",
                "",
            ]
        with open(os.path.join(tech_dir, fname), "w", encoding="utf-8") as f:
            f.write("\n".join(err_lines))

    # ── correct_all.md ──────────────────────────────────────
    corr_lines = [
        "# Correct Classifications — All Cases",
        "",
        "---",
        "",
    ]
    for cls in LABELS:
        items = correct_groups.get(cls, [])
        corr_lines += [f"## Class: {cls} ({len(items)} correct)", ""]
        for idx, item in enumerate(items, 1):
            corr_lines += [
                f"### Correct {idx} — ID: {item.get('index', '?')}",
                "",
                format_trace(item),
                "---",
                "",
            ]
    with open(os.path.join(tech_dir, "correct_all.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(corr_lines))

    print(f"\n  [{tech_label}] -> {tech_dir}/")
    print(f"    summary.md")
    for key in sorted(error_groups, key=lambda k: -len(error_groups[k])):
        fname = f"errors_{key_to_filename(key)}.md"
        print(f"    {fname} ({len(error_groups[key])} errors)")
    print(f"    correct_all.md ({total_correct} correct)")

    return {"technique": technique, "label": tech_label, "metrics": m, "n": n}


# ============================================================
# COMPARISON REPORT
# ============================================================

def generate_comparison(reports: list[dict], output_dir: str) -> None:
    """Write comparison.md with all evaluated techniques."""
    if len(reports) < 2:
        return

    metrics = CFG["metrics"]
    lines = [f"# PEITHO — Ablation Comparison ({CFG['task']})", ""]
    if CFG["official_note"]:
        lines += [CFG["official_note"], ""]
    lines += [
        "## Main Metrics",
        "",
        "| Technique | N | " + " | ".join(metric_header(nm, off) for nm, _, off in metrics) + " |",
        "|-----------|---|" + "|".join("-" * (len(metric_header(nm, off)) + 2) for nm, _, off in metrics) + "|",
    ]
    for r in reports:
        m = r["metrics"]
        values = " | ".join(f"{m[key]:.4f}" for _, key, _ in metrics)
        lines.append(f"| {r['label']} | {r['n']} | {values} |")
    lines.append("")

    lines += ["## Best Technique per Metric", ""]
    for name, key, official in metrics:
        best = max(reports, key=lambda r: r["metrics"][key])
        lines.append(f"- **{metric_header(name, official)}**: {best['label']} ({best['metrics'][key]:.4f})")
    lines.append("")

    lines += ["## Per-Class Metrics (by Technique)", ""]
    for cls in LABELS:
        lines += [
            f"### {LABEL_MAP[cls]}",
            "",
            "| Technique | Precision | Recall | F1 | Gold | Pred |",
            "|-----------|-----------|--------|----|------|------|",
        ]
        for r in reports:
            s = r["metrics"]["stats"][cls]
            lines.append(
                f"| {r['label']} | {s['precision']:.4f} | {s['recall']:.4f} "
                f"| {s['f1']:.4f} | {s['gold_count']} | {s['pred_count']} |"
            )
        lines.append("")

    out_path = os.path.join(output_dir, "comparison.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Comparison -> {out_path}")


# ============================================================
# MAIN
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"PEITHO — Ablation Benchmarks ({CFG['task']})"
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Ablation JSON files (auto-detected in results/classification/raw/ if omitted)",
    )
    parser.add_argument(
        "--output", "-o",
        default=classification_path(f"diagnostics_ablation_{DATASET}"),
        help=f"Output folder (default: results/classification/diagnostics_ablation_{DATASET})",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.files:
        input_files = args.files
    else:
        input_files = find_ablation_files()
        full_file = find_full_pipeline_file()
        if full_file and full_file not in input_files:
            input_files.append(full_file)

    if not input_files:
        print("ERROR: no ablation files found.")
        print("  Usage: python -m peitho.res_ablation <file1.json> [file2.json] ...")
        sys.exit(1)

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    print(f"Dataset: {DATASET}")
    print(f"Output: {os.path.abspath(output_dir)}/")
    print(f"Files to evaluate: {len(input_files)}")
    for f in input_files:
        print(f"  - {os.path.basename(f)}")

    all_reports = []

    for path in input_files:
        if not os.path.exists(path):
            print(f"\nWARNING: file not found: {path} — skipping.")
            continue

        print(f"\nLoading: {os.path.basename(path)}")
        evaluated, skipped = load_and_classify(path)

        if not evaluated:
            print(f"  WARNING: no evaluable items in {path}")
            continue

        # Technique of the file (taken from its first item)
        technique = evaluated[0].get("_technique", "unknown")
        print(f"  Technique detected: {TECHNIQUE_DISPLAY.get(technique, technique)}")
        print(f"  Evaluated: {len(evaluated)} | Skipped: {skipped}")

        report = generate_report(
            evaluated=evaluated,
            skipped=skipped,
            technique=technique,
            source_file=path,
            output_dir=output_dir,
        )
        all_reports.append(report)

    if len(all_reports) >= 2:
        generate_comparison(all_reports, output_dir)

    # Final summary in the console (every metric except Micro-F1)
    shown = [(name, key) for name, key, _ in CFG["metrics"] if key != "micro_f1"]
    print("\n" + "=" * 60)
    print(f"FINAL SUMMARY — {CFG['task']}")
    print("=" * 60)
    print(f"{'Technique':<30}" + "".join(f" {name:>10}" for name, _ in shown))
    print("-" * 60)
    for r in all_reports:
        m = r["metrics"]
        print(f"{r['label']:<30}" + "".join(f" {m[key]:>10.4f}" for _, key in shown))
    print("=" * 60)
    print(f"\nDiagnostics saved in: {os.path.abspath(output_dir)}/")


if __name__ == "__main__":
    main()
