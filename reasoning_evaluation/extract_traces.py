"""
Extract the reasoning traces of the selected comments from the full
classification outputs (stage 1) so they can be summarized (stage 4).

Source:

    peitho : Peitho predictions. Keeps the four SEC traces and the
             convergence reasoning of each selected comment.

The set of comments is read from ``selected_comments.csv``. The script stops
if a selected comment is missing from the predictions, or if the gold or
predicted label in the predictions disagrees with the selection file.

Usage (from reasoning_evaluation/, with the Zenodo files in data/zenodo/):
    python extract_traces.py peitho \
        --predictions data/zenodo/tass2019pe_peitho_predictions.json \
        --out data/generated/peitho_traces_40.json

Add ``--check <existing_file>`` to compare the output, comment by comment,
with a previously generated file.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

SECS = ["relevance", "implication", "coping", "normative"]
DEFAULT_SELECTION = Path(__file__).with_name("selected_comments.csv")


def load_selection(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["index"] = int(row["index"])
    return rows


def peitho_record(src: dict) -> dict:
    return {
        "index": src["index"],
        "tweet_id": src["tweet_id"],
        "comment": src["comment"],
        "gold_label": src["gold_label"],
        "predicted_label": src["convergence"]["sentiment_label"],
        "traces": {sec: src[sec] for sec in SECS},
        "convergence_reasoning": src["convergence"]["reasoning"],
    }


def predicted_label(source: str, src: dict) -> str:
    return src["convergence"]["sentiment_label"]


def check_source(source: str, predictions: list[dict]) -> None:
    """Stop with a clear message if the file does not match the chosen condition."""
    if not predictions:
        sys.exit("The predictions file is empty.")
    first = predictions[0]
    has_secs = all(sec in first for sec in SECS)
    if source == "peitho" and not has_secs:
        sys.exit("The predictions file does not look like Peitho output (missing SEC "
                 f"fields {', '.join(SECS)}).")


def extract(source: str, predictions: list[dict], selection: list[dict]) -> list[dict]:
    check_source(source, predictions)
    by_index = {int(r["index"]): r for r in predictions}
    build = peitho_record
    out, errors = [], []
    for sel in selection:
        src = by_index.get(sel["index"])
        if src is None:
            errors.append(f"index {sel['index']}: not in predictions")
            continue
        if str(src["tweet_id"]) != sel["tweet_id"]:
            errors.append(f"index {sel['index']}: tweet_id differs")
        if src["gold_label"] != sel["gold_label"]:
            errors.append(f"index {sel['index']}: gold_label differs")
        pred = predicted_label(source, src)
        if pred is not None and pred != sel["predicted_label"]:
            errors.append(f"index {sel['index']}: predicted_label differs")
        out.append(build(src))
    if errors:
        sys.exit("Selection check failed:\n  " + "\n  ".join(errors))
    return out


def check(output: list[dict], reference_path: Path) -> bool:
    with open(reference_path, encoding="utf-8") as f:
        reference = {int(r["index"]): r for r in json.load(f)}
    produced = {int(r["index"]): r for r in output}
    if set(produced) != set(reference):
        print(f"Different comments: only in output {sorted(set(produced) - set(reference))}, "
              f"only in reference {sorted(set(reference) - set(produced))}")
        return False
    mismatched = [i for i in sorted(produced) if produced[i] != reference[i]]
    if mismatched:
        print(f"{len(mismatched)} comments differ from the reference: {mismatched}")
        return False
    print(f"Identical to {reference_path.name}: {len(produced)} comments, all fields equal.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["peitho"])
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--selection", default=DEFAULT_SELECTION, type=Path)
    parser.add_argument("--check", type=Path, help="existing file to compare against")
    args = parser.parse_args()

    selection = load_selection(args.selection)
    with open(args.predictions, encoding="utf-8") as f:
        predictions = json.load(f)

    output = extract(args.source, predictions, selection)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(output)} {args.source} traces to {args.out}")

    if args.check and not check(output, args.check):
        sys.exit(1)


if __name__ == "__main__":
    main()
