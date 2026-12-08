# PEITHO: A Cognitive Agent with LLMs for Sentiment Classification and Interpretability in Social Media Sarcasm

Peitho (formerly HERMES) is a cognitive appraisal agent for sentiment classification grounded in Scherer's Component Process Model (CPM). It implements Theory-Driven Chain-of-Thought (TD-CoT) reasoning via a multi-stage pipeline built with LangGraph and Llama 4 Scout (via Groq).

This repository contains the **English** version of Peitho, evaluated on SemEval-2017 Task 4A (sentiment), SemEval-2018 Task 3A (irony) and TweetEval Emotion. The TASS 2019 PE (Spanish) version lives in [Peitho-reasoning-eval](https://github.com/Jeylop1313/Peitho-reasoning-eval).

## Architecture

Peitho processes each tweet through 4 sequential Stimulus Evaluation Checks (SECs), followed by a convergence node that produces the final label:

```
Relevance ⇄ Tools → Implication → Coping → Normative → Convergence → END
```

Each SEC analyzes a different dimension of cognitive appraisal as defined by CPM:

- **SEC 1 — Relevance**: Novelty, familiarity, intrinsic pleasantness, goal relevance. Has access to web search tools for context verification.
- **SEC 2 — Implication**: Causal attribution, goal conduciveness, discrepancy from expectation, urgency.
- **SEC 3 — Coping**: Control, power, adjustment potential.
- **SEC 4 — Normative**: Internal and external standards, self-positioning.
- **Convergence**: Integrates the 4 SEC outputs into the final label. The SECs are the same for every dataset; only the convergence prompt and its label set change.

## Benchmarks

| Dataset | Task | Tweets | Labels | Primary metric |
|---|---|---|---|---|
| SemEval-2017 Task 4A | Sentiment | 11,906 | positive, negative, neutral | AvgRec (also Macro-F1, F1^PN) |
| SemEval-2018 Task 3A | Irony | 784 | irony, not_irony | F1(irony) |
| TweetEval Emotion | Emotion | 1,421 | anger, joy, optimism, sadness | Macro-F1 |

All three are the test partitions. For SemEval-2018 the emoji version of the test set was used. Accuracy and Micro-F1 are also reported for every dataset.

**Model**: Llama 4 Scout via Groq API.

## Results

**SemEval-2017 Task 4A (sentiment)**

| System | Tweets | AvgRec | Macro-F1 | F1^PN | Accuracy |
|---|---|---|---|---|---|
| Peitho (4 SECs + Convergence) | 11,843 | 0.6677 | 0.5729 | 0.6572 | 0.5825 |
| Zero-shot baseline | 11,906 | 0.6841 | 0.5942 | 0.6662 | 0.6005 |
| CoT baseline | 11,906 | 0.6893 | 0.6271 | 0.6729 | 0.6280 |

**SemEval-2018 Task 3A (irony)**

| System | Tweets | F1(irony) | Macro-F1 | Accuracy |
|---|---|---|---|---|
| Peitho (4 SECs + Convergence) | 781 | 0.5660 | 0.6716 | 0.7055 |
| Zero-shot baseline | 784 | 0.6659 | 0.6441 | 0.6454 |
| CoT baseline | 784 | 0.6845 | 0.7117 | 0.7143 |

**TweetEval Emotion**

| System | Tweets | Macro-F1 | Accuracy |
|---|---|---|---|
| Peitho (4 SECs + Convergence) | 1,374 | 0.7434 | 0.7809 |

No baselines were run on TweetEval.

Peitho skipped 63 tweets in SemEval-2017, 3 in SemEval-2018 and 47 in TweetEval after repeated API failures. Full reports, including per-class metrics, confusion matrices, token usage and the reasoning traces of every correct and incorrect prediction, are written by `benchmarks.py` and `res_ablation.py` to `results/classification/`; that folder is not tracked by git. The predictions used in the article are deposited in Zenodo with restricted access. `classification_tables.py` computes the per-class recall and row-normalized confusion matrices of the article's appendix for the three conditions.
### Reasoning evaluation (TASS 2019 PE, 40 comments, 40 participants; see Peitho-reasoning-eval for the Spanish pipeline)

Similarity between Peitho's summarized SEC traces and the human traces written under the same protocol (cosine similarity, `paraphrase-multilingual-mpnet-base-v2`; comment as unit of analysis, n = 40; paired t-test; TOST equivalence with margin dz = ±0.5). Code: `reasoning_evaluation/`.

| SEC | Peitho-Human | Human-Human | p |
|---|---|---|---|
| Relevance | 0.582 ± 0.082 | 0.574 ± 0.107 | 0.607 |
| Implication | 0.551 ± 0.102 | 0.547 ± 0.119 | 0.789 |
| Coping | 0.527 ± 0.097 | 0.531 ± 0.098 | 0.754 |
| Normative | 0.488 ± 0.105 | 0.495 ± 0.123 | 0.681 |
| **Global** | **0.537 ± 0.068** | **0.537 ± 0.085** | **0.985** |

Global: t(39) = 0.019; equivalent within the margin (TOST p = 0.002; 90% CI of the difference [−0.018, 0.018]).

Discriminative capacity of the metric (Peitho-Human vs Human-Human by correspondence level): equivalence appears only when traces share comment and SEC.

| Level | Peitho-Human | Human-Human | p |
|---|---|---|---|
| 1. Same comment, same SEC | 0.537 | 0.537 | 0.985 |
| 2. Same comment, different SEC | 0.498 | 0.474 | 0.021 |
| 3. Different comment, same SEC | 0.380 | 0.420 | < 0.001 |
| 4. Different comment, different SEC | 0.354 | 0.380 | < 0.001 |

Taken together with the classification results, Peitho reasons as close to humans as humans do to each other, yet does not classify better than zero-shot or CoT on the same base model.


## Project Structure

```
requirements.txt                      # Exact package versions used for the reported results
pyproject.toml                        # Project metadata and minimum dependencies
langgraph.json                        # LangGraph Studio configuration
.env.example                          # Template for API keys
src/
├── peitho/
│   ├── Graph.py                      # LangGraph pipeline (4 SECs + Convergence)
│   ├── State.py                      # Agent state and convergence output schemas
│   ├── configuration.py              # Runtime configuration
│   ├── paths.py                      # Where results are stored (results/classification/)
│   ├── relevance.py                  # SEC 1 prompt
│   ├── implications.py               # SEC 2 prompt
│   ├── coping.py                     # SEC 3 prompt
│   ├── normative.py                  # SEC 4 prompt
│   ├── converge_semeval2017.py       # Convergence prompt (positive / negative / neutral)
│   ├── converge_semeval2018.py       # Convergence prompt (irony / not_irony)
│   ├── converge_tweeteval.py         # Convergence prompt (anger / joy / optimism / sadness)
│   ├── tools.py                      # Tavily search tools (SEC 1 only)
│   ├── utils.py                      # Model initialization
│   ├── batch_runner.py               # Batch evaluation with checkpointing and retry
│   ├── benchmarks.py                 # Metrics and error diagnostics for the full pipeline
│   ├── ablation.py                   # Zero-shot and CoT baselines (no CPM pipeline)
│   ├── res_ablation.py               # Metrics, error diagnostics and comparison for the baselines
│   ├── classification_tables.py      # Per-class recall and confusion matrices (article appendix)
│   └── Datasets/                     # Test sets, not tracked by git (see "Datasets" below)
results/                                  # Not tracked by git
└── classification/
    ├── raw/                              # Raw JSON outputs (not tracked by git)
    ├── diagnostics_output_semeval2017/   # Full-pipeline reports, one folder per dataset
    ├── diagnostics_output_semeval2018/
    ├── diagnostics_output_tweeteval/
    ├── diagnostics_ablation_semeval2017/ # Baseline reports (zero_shot/, cot/ and comparison.md)
    └── diagnostics_ablation_semeval2018/
reasoning_evaluation/                     # Reasoning evaluation (see reasoning_evaluation/README.md)
```

`batch_runner.py`, `benchmarks.py`, `ablation.py` and `res_ablation.py` each serve every dataset: the dataset is selected with the `DATASET` constant at the top of the file (default `semeval2017`), and everything that differs between datasets (input files, labels, metrics, convergence variant, output names) is in a `DATASET_CONFIG` table next to it.

## Datasets

The dataset files are not included in the repository; download them from the official task pages and place them in `src/peitho/Datasets/`.

| Dataset | Files in `src/peitho/Datasets/` |
|---|---|
| SemEval-2017 | `SemEval_Dataset_Unido.xlsx` (columns `tweet_id`, `gold_label`, `tweet_text`), built from the official `SemEval2017-task4-test.subtask-A.english.txt` and `SemEval2017_task4_subtaskA_test_english_gold.txt`, also included |
| SemEval-2018 | `SemEval2018-T3_input_test_taskA_emoji.txt` and `SemEval2018-T3_gold_test_taskA_emoji.txt` |
| TweetEval | `test_text.txt`, `test_labels.txt` and `mapping.txt` |

The official SemEval-2017 test set has 12,284 tweets; the merged Excel file used in the experiments contains 11,906 of them. Every tweet in the Excel file is in the official set with the same gold label.

## Getting Started

### 1. Clone and install

Python 3.13 was used to produce the reported results.

```bash
git clone https://github.com/Jeylop1313/Peitho.git
cd Peitho
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux), then install the exact versions and the package:

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Set up API keys

```bash
cp .env.example .env
```

Edit `.env` and add:

```
GROQ_API_KEY=your-groq-api-key
TAVILY_API_KEY=your-tavily-api-key
```

### 3. Run interactively (LangGraph Studio)

From the repository root:

```bash
langgraph dev
```

Studio uses the default convergence variant (`semeval2017`). The other variants are selected by `batch_runner.py` through `DATASET`.

### 4. Run the batch evaluation

Set `DATASET` at the top of `batch_runner.py`. The dataset paths are relative to `src/`, so run the scripts from that folder:

```bash
cd src
python -m peitho.batch_runner
```

Writes `results/classification/raw/results_<dataset>.json` (the folder is created automatically). Supports checkpointing: if interrupted, re-running the same command resumes from where it left off.

### 5. Generate diagnostics

Set the same `DATASET` in `benchmarks.py`, then:

```bash
python -m peitho.benchmarks
```

Reads the raw results from `results/classification/raw/` and writes `results/classification/diagnostics_output_<dataset>/` with the metrics summary, confusion matrix, error traces and per-pattern error files.

### 6. Run and evaluate the baselines

```bash
python -m peitho.ablation
python -m peitho.res_ablation
```

Set `TECHNIQUE` (`"zero_shot"` or `"cot"`) and `DATASET` (`"semeval2017"` or `"semeval2018"`) at the top of `ablation.py` and run it once per technique; each run writes its JSON to `results/classification/raw/`. Then set the same `DATASET` in `res_ablation.py`, which writes `results/classification/diagnostics_ablation_<dataset>/` with one report per technique and `comparison.md`.

On Windows, if the console cannot display some characters, set `PYTHONIOENCODING=utf-8` before running the scripts.

## Reproducibility

Settings used to produce the results reported in the paper.

**Environment**
- Python 3.13.2 with the package versions in `requirements.txt`.
- In that file, `grpcio` and `protobuf` are set to versions compatible with `langgraph-api`; they are used only by LangGraph Studio and do not affect the pipeline or the baselines.

**Model**
- `meta-llama/llama-4-scout-17b-16e-instruct`, served through the Groq API.
- Temperature 0 in every call.
- Maximum output tokens: 2048 per call in Peitho (SEC nodes and convergence); 1024 in the baselines.

**Peitho pipeline**
- Each SEC node runs a two-phase loop: phase 0 is exploratory reasoning; phase 1 forces the node to commit to a text output without tools.
- Only SEC 1 (Relevance) has tools: Tavily web and news search, `search_depth="basic"`, at most 3 results per query (`max_search_results` in `configuration.py`).
- The avatar passed to every SEC is "Anglophone Twitter user".
- The convergence node returns the label through a structured tool call. The prompt and label set are selected with `convergence_variant`: `semeval2017` (default), `semeval2018` or `tweeteval`. `batch_runner.py` sets it from `DATASET`.
- Output: `results/classification/raw/results_<dataset>.json`, one record per tweet with the four SEC traces, the convergence reasoning and label, loop counts, time and token usage.

**Baselines (`ablation.py`)**
- One model call per tweet, no tools, no CPM pipeline.
- Zero-shot: task description and output format only.
- CoT: the zero-shot prompt plus "Let's think step by step." No reasoning steps are prescribed.

**Failures and retries**
- API calls are retried up to 3 times with exponential backoff on rate limits (429) and server errors (5xx).
- A tweet that still fails is stored with the error and without a label, and is reported as skipped by `benchmarks.py`.

**Run dates**
- Peitho: SemEval-2017, SemEval-2018 and TweetEval, April 2026.
- Baselines (zero-shot and CoT): SemEval-2017 and SemEval-2018, May 2026.

**Determinism**
- Temperature 0 does not guarantee identical outputs from a hosted model, and Tavily results depend on the date of the search. Re-running the pipeline can therefore produce small differences; the reports in `results/classification/` are the reference results.

**Reports**
- The scripts were consolidated into one per step (one `batch_runner.py`, `benchmarks.py`, `ablation.py` and `res_ablation.py` for all datasets) after the experiments. Regenerating the reports from the raw outputs with the current scripts gives the same metrics, counts and traces as the published ones.
- The published baseline reports (`diagnostics_ablation_*`) were produced by an earlier version of the script with Spanish headings; the current `res_ablation.py` writes the same content with English headings. The SemEval-2017 full-pipeline summary names its source file `results_current.json`, the earlier name of `results_semeval2017.json`.

## Key Features

- **Theory-Driven CoT**: Each SEC implements a specific cognitive appraisal dimension from Scherer's CPM, constraining the LLM's reasoning toward theoretically meaningful dimensions.
- **One pipeline, several tasks**: The same four SECs are used for sentiment, irony and emotion; only the convergence step changes.
- **Checkpointing**: Batch runner saves progress after each tweet. Resume by re-running the same command.
- **Retry with backoff**: Exponential backoff on rate limits (429) and server errors (5xx).
- **Token tracking**: Accumulated across all nodes and loops via LangGraph reducers.
- **Error diagnostics**: Per-pattern error files with full SEC traces for qualitative analysis.

## Naming note

Peitho was originally developed under the name **HERMES**, and the experiments reported in the paper were run with that name. For this reason:

- The agent prompts (`relevance.py`, `implications.py`, `coping.py`, `normative.py` and the three `converge_*.py` files) still address the model as "HERMES". They are kept unchanged so that the code matches exactly what produced the reported results.
- The model-generated reasoning traces in `results/classification/diagnostics_output_*/` (`correct_all.md` and the `errors_*.md` files) also refer to the agent as "HERMES", because that is what the model actually wrote.

Everywhere else (documentation, package name, script headers and report titles) the project is called Peitho.

## License

MIT. See `LICENSE`. The project started from LangChain's data-enrichment template, whose copyright notice is kept in the license file.

## Author

Yeison López — Psychology undergraduate at Universidad Nacional de Colombia (UNAL). Thesis project on NLP-based sentiment classification using cognitive appraisal theory.
