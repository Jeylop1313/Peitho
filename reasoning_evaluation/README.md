# Reasoning evaluation

Code for the reasoning evaluation of Peitho on the 40 TASS 2019 PE comments used in the human study: comment selection, trace extraction, trace summarization, similarity analysis and dissociation analysis. It reproduces the results of the article; it does not reproduce the analyses of the thesis.

**Language.** The evaluation was run in Spanish, on TASS 2019 PE, with Spanish-speaking participants; the code is the same as in [Peitho-reasoning-eval](https://github.com/Jeylop1313/Peitho-reasoning-eval), which holds the reference version. To run it on SemEval-2017 or SemEval-2018 you need: (1) human reasoning traces in English for the selected comments, which do not exist yet; (2) an English version of the summarization prompts in `summarize_traces.py`; (3) a selection file built from this repository's results. The similarity model (`paraphrase-multilingual-mpnet-base-v2`) is multilingual and can be kept.

## Data

The data are not in this repository. Model predictions, reasoning traces and the human traces are deposited in Zenodo with restricted access, as required by the informed consent of the study, and are shared on justified request.

Before running anything:

1. Request and download the Zenodo deposit.
2. Unzip it into `reasoning_evaluation/data/zenodo/`. The deposit is organized by stage:

```
data/zenodo/
  1_clasificacion/predicciones/   stage 1 predictions of the three conditions
  1_clasificacion/metricas/       stage 1 metric summaries
  1_clasificacion/anexo/          per-class recall and confusion matrices
  3_recoleccion/                  human reasoning traces (Peitho_reasoning_evaluation.xlsx)
  4_trazas/                       Peitho traces of the 40 comments and their summaries
  5_similitud/                    metric selection, Tables 2 and 3, Appendix C
```

All commands below are run from `reasoning_evaluation/` and write their outputs to `data/generated/`. The `data/` folder is ignored by git.

```
reasoning_evaluation/
  data/
    zenodo/       files from Zenodo (inputs and reference outputs)
    generated/    files produced by the scripts
  selected_comments.csv
  extract_traces.py
  summarize_traces.py
  metric_selection/
    select_metric.py
  similarity_analysis.py
  requirements_colab.txt
  README.md
```

## Model provider

All model calls of this study, the classification of stage 1 and the summaries of stage 4, were run on **Groq** with `meta-llama/llama-4-scout-17b-16e-instruct`. This is the configuration in the code.

Groq deprecated that model on 17 July 2026 ([Groq deprecations](https://console.groq.com/docs/deprecations)), so the scripts can no longer be run against Groq as they are. The same model is available on **Cloudflare Workers AI**, which offers an OpenAI-compatible endpoint. To use it with `summarize_traces.py`, change two constants at the top of the script and put your Cloudflare API token in `.env` as `GROQ_API_KEY`:

```
GROQ_URL = "https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1/chat/completions"
MODEL = "@cf/meta/llama-4-scout-17b-16e-instruct"
```

## Stages

| Stage | Script | Status |
|---|---|---|
| 2. Comment selection | `selected_comments.csv` | done |
| 4. Trace extraction | `extract_traces.py` | done |
| 4. Trace summarization | `summarize_traces.py` | done |
| 5. Metric selection | `metric_selection/select_metric.py` | done |
| 5. Similarity | `similarity_analysis.py` | done |

### Stage 2. Comment selection

`selected_comments.csv` lists the 40 comments of the human study, selected from Peitho's classification of TASS 2019 PE (20 correctly and 20 incorrectly classified; the criterion is described in the article). Every later script reads the comments from this file.

| Column | Content |
|---|---|
| `index` | Position of the comment in TASS 2019 PE (train, Peru); key used to join all files |
| `tweet_id` | Tweet ID in TASS 2019 PE |
| `gold_label` | Gold label (P, N, NEU, NONE) |
| `predicted_label` | Peitho's label |
| `correct` | 1 if Peitho's label equals the gold label, 0 otherwise |

The tweet text is not included.

### Stage 4. Trace extraction

Takes the reasoning traces of the 40 selected comments from the full classification outputs of stage 1. The first argument, `peitho`, keeps the four SEC traces and the convergence reasoning.

Input: `data/zenodo/1_clasificacion/predicciones/tass2019pe_peitho_predictions.json`
Output: `data/generated/peitho_traces_40.json`

```
python extract_traces.py peitho --predictions data/zenodo/1_clasificacion/predicciones/tass2019pe_peitho_predictions.json --out data/generated/peitho_traces_40.json --check data/zenodo/4_trazas/peitho_traces_40.json
```

`--check` compares the output, comment by comment, with the files used in the article and stops with an error if any field differs. The script also stops if a selected comment is missing from the predictions or if its labels disagree with `selected_comments.csv`.

### Stage 4. Trace summarization

Summarizes each of Peitho's SEC traces with the base model at temperature 0 (one summary per SEC; the prompt names the SEC). The script reads its input and writes its output in the current folder, so it is run from `data/generated/`. The API key goes in `reasoning_evaluation/.env` as `GROQ_API_KEY=...`; the model and endpoint are set at the top of the script (see *Model provider* below).

Input: `data/generated/peitho_traces_40.json`
Output: `data/generated/peitho_traces_40_summarized.json`

```
cd data/generated
python ../../summarize_traces.py
```

The script saves after each comment and, if interrupted, resumes from where it stopped.

The analyses of the article use the summaries deposited in Zenodo (`data/zenodo/4_trazas/peitho_traces_40_summarized.json`); later stages read that file.

### Stage 5. Metric selection

Compares five similarity configurations (cosine with `paraphrase-multilingual-mpnet-base-v2`, LaBSE and `multilingual-e5-large`; BERTScore F1 with `xlm-roberta-large`, with and without baseline rescaling) by how well each one separates Peitho-Human pairs on the same comment from Peitho-Human pairs on different comments, within the same SEC.

The unit of analysis is the comment (n = 40). For each comment, the same-comment score is the mean similarity between Peitho's summary of each SEC and the three human answers to that comment, and the different-comment score is the mean similarity between Peitho's summary and the human answers to the other 39 comments; both are averaged over the four SECs. Each configuration is tested with a paired t-test on the difference, with Bonferroni correction for five configurations (alpha = 0.01). The configuration with the largest paired effect size (dz) is selected.

Input: `data/zenodo/4_trazas/peitho_traces_40_summarized.json`, `data/zenodo/3_recoleccion/Peitho_reasoning_evaluation.xlsx`
Output: `data/generated/metric_selection/metric_selection.csv`, `data/generated/metric_selection/comment_scores.csv`

```
pip install -r requirements_colab.txt
python metric_selection/select_metric.py --peitho data/zenodo/4_trazas/peitho_traces_40_summarized.json --students data/zenodo/3_recoleccion/Peitho_reasoning_evaluation.xlsx
```

`requirements_colab.txt` lists the versions with which the results of the article were obtained (Google Colab with GPU, Python 3.13, torch 2.14.1 with CUDA 13.0). The script downloads the four models from Hugging Face; a GPU is recommended.

The dissociation between reasoning and classification is established by contrasting the results of stage 1 (classification) with those of stage 5 (similarity); it needs no separate script.

### Stage 5. Similarity

Compares Peitho-Human with Human-Human similarity, with the comment as unit of analysis (n = 40) and the global score as the mean of the four SECs. Paired t-tests per SEC and global, TOST equivalence on the global score (margin dz = ±0.5), and the four correspondence levels that test the discriminative capacity of the metric. No correction for multiple comparisons is applied.

Input: `data/zenodo/4_trazas/peitho_traces_40_summarized.json`, `data/zenodo/3_recoleccion/Peitho_reasoning_evaluation.xlsx`
Output: `table2_proximity.csv` (Table 2), `table3_discriminative_capacity.csv` (Table 3), `annex_level_drop.csv` (Appendix C), `comment_level_scores.csv` (per-comment means), written to the working directory. The files used in the article are in `data/zenodo/5_similitud/`.

```
pip install -r requirements_colab.txt
python similarity_analysis.py --peitho data/zenodo/4_trazas/peitho_traces_40_summarized.json --students data/zenodo/3_recoleccion/Peitho_reasoning_evaluation.xlsx
```
