"""
PEITHO — Batch Runner
=====================
Loads the tweets of one dataset, runs the full pipeline (4 SECs + Convergence)
on each tweet, and saves results progressively to JSON in
results/classification/raw/.

Select the dataset with DATASET below:
  semeval2017  SemEval-2017 Task 4A, sentiment (positive / negative / neutral)
  semeval2018  SemEval-2018 Task 3A, irony (irony / not_irony)
  tweeteval    TweetEval Emotion (anger / joy / optimism / sadness)

Each dataset sets its own loader, label set, convergence variant (prompt and
schema of the convergence node) and output file. Everything else is shared.

Input formats:
  semeval2017  Excel with header; columns tweet_id, gold_label, tweet_text.
  semeval2018  Two TSV files with header, aligned by tweet index:
                 input file: Tweet index \t Tweet text
                 gold file:  Tweet index \t Label \t Tweet text
                 Label: 0 = not_irony, 1 = irony
  tweeteval    Three text files, no header:
                 test_text.txt:   one tweet per line
                 test_labels.txt: one numeric label per line (0..3)
                 mapping.txt:     "<num>\t<label>" per line, e.g. "0\tanger"
                 Lines in test_text.txt and test_labels.txt are aligned by index.

Supports checkpointing: if interrupted, re-running the same command
resumes from where it left off.

Includes retry with exponential backoff for rate limits (429) and
server errors (500).

Usage (from src/):
    python -m peitho.batch_runner
"""

import asyncio
import json
import os
import time

import openpyxl
from dotenv import load_dotenv
from peitho.Graph import graph
from peitho.paths import raw_path

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================
DATASET = "semeval2017"   # "semeval2017" | "semeval2018" | "tweeteval"

AVATAR = "Anglophone Twitter user"
START_INDEX = 0
MAX_COMMENTS = None       # None = whole dataset

MAX_RETRIES = 3
BASE_DELAY = 2  # seconds, doubles each retry


# ============================================================
# DATASET LOADERS
# ============================================================

SEMEVAL2018_LABEL_MAP = {"0": "not_irony", "1": "irony"}


def load_semeval2017(
    paths: dict,
    valid_labels: set[str],
    start: int = 0,
    limit: int | None = None,
) -> list[dict]:
    """Load tweets from the unified Excel dataset.

    Expected columns: tweet_id, gold_label, tweet_text.
    """
    wb = openpyxl.load_workbook(paths["excel"], read_only=True)
    ws = wb.active

    comments = []
    for i, row in enumerate(ws.iter_rows(min_row=2, values_only=True)):
        if i < start:
            continue

        tweet_id, gold_label, tweet_text = row
        gold_label = str(gold_label).strip().lower()

        if gold_label not in valid_labels:
            print(f"Skipping row {i}: unknown label '{gold_label}'")
            continue

        comments.append({
            "index": i,
            "tweet_id": str(tweet_id),
            "gold_label": gold_label,
            "text": str(tweet_text).strip(),
        })

        if limit and len(comments) >= limit:
            break

    wb.close()
    return comments


def load_semeval2018(
    paths: dict,
    valid_labels: set[str],
    start: int = 0,
    limit: int | None = None,
) -> list[dict]:
    """Load tweets and gold labels from SemEval-2018 Task 3A files.

    Both files are TSV with header. Indices are aligned 1-to-1.
    """
    # Read gold labels first: index -> label string
    gold = {}
    with open(paths["gold"], "r", encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            tweet_id, label_num = parts[0], parts[1]
            label = SEMEVAL2018_LABEL_MAP.get(label_num.strip())
            if label is None:
                print(f"Skipping gold row {tweet_id}: unknown label '{label_num}'")
                continue
            gold[tweet_id] = label

    # Read input tweets and merge with gold
    comments = []
    with open(paths["input"], "r", encoding="utf-8") as f:
        next(f)  # skip header
        for i, line in enumerate(f):
            if i < start:
                continue

            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue
            tweet_id, tweet_text = parts[0], parts[1]

            gold_label = gold.get(tweet_id)
            if gold_label not in valid_labels:
                print(f"Skipping tweet {tweet_id}: missing or invalid gold label")
                continue

            comments.append({
                "index": i,
                "tweet_id": tweet_id,
                "gold_label": gold_label,
                "text": tweet_text.strip(),
            })

            if limit and len(comments) >= limit:
                break

    return comments


def _load_label_map(mapping_path: str) -> dict[str, str]:
    """Load 'num <TAB> label' mapping into a dict {str_num: str_label}."""
    label_map = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            num, label = parts[0].strip(), parts[1].strip().lower()
            label_map[num] = label
    return label_map


def load_tweeteval(
    paths: dict,
    valid_labels: set[str],
    start: int = 0,
    limit: int | None = None,
) -> list[dict]:
    """Load tweets and gold labels from TweetEval Emotion files.

    Files have NO header. Lines are aligned 1-to-1: line N of test_text.txt
    corresponds to line N of test_labels.txt. The label is a numeric code
    that is mapped to a string via mapping.txt.
    """
    label_map = _load_label_map(paths["mapping"])

    # Read tweets and labels in parallel
    with open(paths["input"], "r", encoding="utf-8") as f_in, \
         open(paths["labels"], "r", encoding="utf-8") as f_lab:

        tweets = [line.rstrip("\n") for line in f_in]
        labels_raw = [line.strip() for line in f_lab if line.strip() != ""]

    if len(tweets) != len(labels_raw):
        print(f"WARNING: tweets ({len(tweets)}) and labels ({len(labels_raw)}) "
              f"have different lengths. Will iterate up to the smaller one.")

    n = min(len(tweets), len(labels_raw))

    comments = []
    for i in range(n):
        if i < start:
            continue

        tweet_text = tweets[i].strip()
        label_num  = labels_raw[i]
        gold_label = label_map.get(label_num)

        if gold_label not in valid_labels:
            print(f"Skipping line {i}: unknown label code '{label_num}'")
            continue

        comments.append({
            "index": i,
            "tweet_id": str(i),  # TweetEval has no native ID; use line index
            "gold_label": gold_label,
            "text": tweet_text,
        })

        if limit and len(comments) >= limit:
            break

    return comments


# ============================================================
# DATASETS
# ============================================================
# Paths are relative to src/ (run the script from that folder).

DATASET_CONFIG = {
    "semeval2017": {
        "loader": load_semeval2017,
        "paths": {
            "excel": "peitho/Datasets/SemEval_Dataset_Unido.xlsx",
        },
        "labels": {"positive", "negative", "neutral"},
        "convergence_variant": "semeval2017",
        "output": "results_semeval2017.json",
    },
    "semeval2018": {
        "loader": load_semeval2018,
        "paths": {
            "input": "peitho/Datasets/SemEval2018-T3_input_test_taskA_emoji.txt",
            "gold": "peitho/Datasets/SemEval2018-T3_gold_test_taskA_emoji.txt",
        },
        "labels": {"irony", "not_irony"},
        "convergence_variant": "semeval2018",
        "output": "results_semeval2018.json",
    },
    "tweeteval": {
        "loader": load_tweeteval,
        "paths": {
            "input": "peitho/Datasets/test_text.txt",
            "labels": "peitho/Datasets/test_labels.txt",
            "mapping": "peitho/Datasets/mapping.txt",
        },
        "labels": {"anger", "joy", "optimism", "sadness"},
        "convergence_variant": "tweeteval",
        "output": "results_tweeteval.json",
    },
}


def load_comments(dataset: str, start: int = 0, limit: int | None = None) -> list[dict]:
    """Load the tweets of `dataset` with its own loader."""
    cfg = DATASET_CONFIG[dataset]
    return cfg["loader"](cfg["paths"], cfg["labels"], start=start, limit=limit)


# ============================================================
# CHECKPOINT HELPERS
# ============================================================

def load_checkpoint(path: str) -> tuple[list[dict], set[int]]:
    """Load existing results and extract processed indices."""
    if not os.path.exists(path):
        return [], set()

    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)

    processed = {r["index"] for r in results}
    print(f"Checkpoint loaded: {len(results)} tweets already processed")
    return results, processed


# ============================================================
# RETRY HELPERS
# ============================================================

def _is_retryable(error: Exception) -> bool:
    """Check if an error is retryable (rate limit or server error)."""
    error_str = str(error).lower()
    retryable_signals = ["429", "rate limit", "500", "502", "503", "504",
                         "server error", "timeout", "timed out", "overloaded"]
    return any(signal in error_str for signal in retryable_signals)


async def invoke_with_retry(topic: str, avatar: str, convergence_variant: str) -> dict:
    """Call graph.ainvoke with exponential backoff on retryable errors.

    Passes convergence_variant via RunnableConfig so the convergence node
    selects the prompt and schema of the dataset.
    """
    config = {"configurable": {"convergence_variant": convergence_variant}}

    for attempt in range(MAX_RETRIES + 1):
        try:
            return await graph.ainvoke(
                {
                    "topic": topic,
                    "perfil_avatar": avatar,
                },
                config=config,
            )
        except Exception as e:
            if attempt < MAX_RETRIES and _is_retryable(e):
                delay = BASE_DELAY * (2 ** attempt)
                print(f"  Retryable error (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
                print(f"  Waiting {delay}s before retry...")
                await asyncio.sleep(delay)
            else:
                raise


# ============================================================
# RUNNER
# ============================================================

async def run_batch(dataset: str = DATASET):
    cfg = DATASET_CONFIG[dataset]
    variant = cfg["convergence_variant"]
    output_file = raw_path(cfg["output"])

    comments = load_comments(dataset, start=START_INDEX, limit=MAX_COMMENTS)

    dist = {l: sum(1 for c in comments if c["gold_label"] == l) for l in cfg["labels"]}
    print(f"Loaded {len(comments)} tweets (from index {START_INDEX}) — variant: {variant}")
    print(f"  Distribution: {dist}")

    # Load checkpoint
    results, processed_indices = load_checkpoint(output_file)
    remaining = [c for c in comments if c["index"] not in processed_indices]

    if not remaining:
        print("All tweets already processed. Nothing to do.")
        return

    if processed_indices:
        print(f"Resuming: {len(remaining)} tweets remaining")

    batch_start = time.time()
    total_input_tokens = 0
    total_output_tokens = 0

    for i, comment in enumerate(remaining):
        progress = len(processed_indices) + i + 1
        total = len(comments)
        print(f"\n[{progress}/{total}] Processing: {comment['text'][:80]}...")

        tweet_start = time.time()

        try:
            state = await invoke_with_retry(comment["text"], AVATAR, variant)

            elapsed = time.time() - tweet_start
            input_tok = state.get("total_input_tokens", 0)
            output_tok = state.get("total_output_tokens", 0)
            total_input_tokens += input_tok
            total_output_tokens += output_tok

            print(f"  {elapsed:.1f}s | tokens: {input_tok} in / {output_tok} out")

            result = {
                "index": comment["index"],
                "tweet_id": comment["tweet_id"],
                "comment": comment["text"],
                "gold_label": comment["gold_label"],
                "relevance": state.get("relevance"),
                "implication": state.get("implication"),
                "coping": state.get("coping"),
                "normative": state.get("normative"),
                "convergence": state.get("convergence"),
                "loop_counts": {
                    "relevance": state.get("relevance_loop", 0),
                    "implication": state.get("implication_loop", 0),
                    "coping": state.get("coping_loop", 0),
                    "normative": state.get("normative_loop", 0),
                },
                "elapsed_seconds": round(elapsed, 2),
                "input_tokens": input_tok,
                "output_tokens": output_tok,
            }

        except Exception as e:
            elapsed = time.time() - tweet_start
            print(f"  Error ({elapsed:.1f}s): {e}")
            result = {
                "index": comment["index"],
                "tweet_id": comment["tweet_id"],
                "comment": comment["text"],
                "gold_label": comment["gold_label"],
                "error": str(e),
                "elapsed_seconds": round(elapsed, 2),
            }

        results.append(result)

        # Save progressively
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    batch_elapsed = time.time() - batch_start
    print(f"\nBatch complete. Results saved to: {output_file}")
    print(f"  Processed this run: {len(remaining)} tweets in {batch_elapsed:.1f}s")
    print(f"  Total in file: {len(results)} tweets")
    print(f"  Tokens this run: {total_input_tokens} in / {total_output_tokens} out")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    asyncio.run(run_batch())
