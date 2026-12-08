"""
Similarity metric selection for the reasoning evaluation (stage 5).

Compares five similarity configurations by how well each one separates
Peitho-Human pairs on the same comment from Peitho-Human pairs on different
comments, always within the same SEC:

    1. cosine, paraphrase-multilingual-mpnet-base-v2
    2. cosine, LaBSE
    3. cosine, multilingual-e5-large
    4. BERTScore F1, xlm-roberta-large, without baseline rescaling
    5. BERTScore F1, xlm-roberta-large, with baseline rescaling

Design:
    Unit of analysis : the comment (n = 40).
    Same comment     : for comment c, the mean similarity between Peitho's
                       summary of each SEC and the three human answers to c in
                       that SEC, averaged over the four SECs.
    Different comment: for comment c, the mean similarity between Peitho's
                       summary of each SEC and the human answers to the other
                       39 comments in that SEC, averaged over the four SECs.
    Test             : paired t-test on d = same - different (df = 39), with
                       Bonferroni correction for five configurations
                       (alpha = 0.05 / 5 = 0.01).
    Criterion        : the configuration with the largest paired effect size
                       dz = mean(d) / sd(d) is selected.

Usage (from reasoning_evaluation/, with the Zenodo files in data/zenodo/):
    python metric_selection/select_metric.py \\
        --peitho data/zenodo/peitho_traces_40_summarized.json \\
        --students data/zenodo/Peitho_reasoning_evaluation.xlsx

Outputs (in --out-dir, default data/generated/metric_selection/):
    metric_selection.csv   one row per configuration: means, d, dz, t, p, CI
    comment_scores.csv     per configuration and comment: same, different, d
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

SECS = ["relevance", "implication", "coping", "normative"]
SHEET_SEC_COLUMNS = ["sec1", "sec2", "sec3", "sec4"]  # same order as SECS
N_CONFIGS = 5
BONFERRONI_ALPHA = 0.05 / N_CONFIGS
DEFAULT_SELECTION = Path(__file__).resolve().parent.parent / "selected_comments.csv"

# A scorer takes a list of (text_a, text_b) pairs and returns one score per pair.
Scorer = Callable[[list[tuple[str, str]]], np.ndarray]


# ============================================================
# DATA
# ============================================================

def load_selection(path: Path) -> list[int]:
    with open(path, encoding="utf-8", newline="") as f:
        return [int(row["index"]) for row in csv.DictReader(f)]


def load_peitho(path: Path) -> dict[int, dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return {int(r["index"]): {sec: r["summaries"][sec] for sec in SECS}
                for r in json.load(f)}


def load_students(path: Path, sheet: str) -> dict[int, list[dict[str, str]]]:
    """Returns {comment index: [answers of each participant, by SEC]}."""
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows)]
    missing = [c for c in ["index", *SHEET_SEC_COLUMNS] if c not in header]
    if missing:
        sys.exit(f"Sheet '{sheet}' is missing columns: {missing}")
    col = {name: header.index(name) for name in ["index", *SHEET_SEC_COLUMNS]}
    students: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if row[col["index"]] is None:
            continue
        answers = {sec: str(row[col[c]] or "").strip()
                   for sec, c in zip(SECS, SHEET_SEC_COLUMNS)}
        students.setdefault(int(row[col["index"]]), []).append(answers)
    return students


def check_data(selection, peitho, students) -> None:
    errors = []
    for c in selection:
        if c not in peitho:
            errors.append(f"comment {c}: no Peitho summary")
        if len(students.get(c, [])) != 3:
            errors.append(f"comment {c}: {len(students.get(c, []))} human answers (expected 3)")
    extra = (set(peitho) | set(students)) - set(selection)
    if extra:
        errors.append(f"comments not in the selection: {sorted(extra)}")
    empty = [(c, sec) for c in selection for a in students.get(c, []) for sec in SECS if not a[sec]]
    if empty:
        errors.append(f"empty human answers: {empty}")
    if errors:
        sys.exit("Data check failed:\n  " + "\n  ".join(errors))


# ============================================================
# PAIRS AND SCORES
# ============================================================

def build_pairs(selection, peitho, students) -> pd.DataFrame:
    """Every Peitho summary against every human answer of the same SEC."""
    rows = []
    for sec in SECS:
        for c in selection:
            for other in selection:
                for h, answers in enumerate(students[other]):
                    rows.append({"sec": sec, "comment": c, "other": other,
                                 "human": h, "same": c == other,
                                 "text_a": peitho[c][sec], "text_b": answers[sec]})
    return pd.DataFrame(rows)


def comment_scores(pairs: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Same and different-comment similarity per comment (mean over SECs)."""
    df = pairs[["sec", "comment", "same"]].assign(score=scores)
    per_sec = df.groupby(["comment", "same", "sec"])["score"].mean()
    per_comment = per_sec.groupby(["comment", "same"]).mean().unstack("same")
    out = pd.DataFrame({"same": per_comment[True], "different": per_comment[False]})
    out["d"] = out["same"] - out["different"]
    return out.reset_index()


def summarize(name: str, cs: pd.DataFrame) -> dict:
    d = cs["d"].to_numpy()
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    test = stats.ttest_rel(cs["same"], cs["different"])
    se = sd / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)
    return {"config": name, "n": n,
            "same": cs["same"].mean(), "different": cs["different"].mean(),
            "mean_d": mean, "sd_d": sd, "dz": mean / sd,
            "t": float(test.statistic), "df": n - 1, "p": float(test.pvalue),
            "ci95_low": mean - t_crit * se, "ci95_high": mean + t_crit * se,
            "significant_bonferroni": float(test.pvalue) < BONFERRONI_ALPHA}


# ============================================================
# SCORERS
# ============================================================

def cosine_scorer(model_name: str) -> Scorer:
    def score(pairs):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        texts = sorted({t for pair in pairs for t in pair})
        emb = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False)
        index = {t: i for i, t in enumerate(texts)}
        a = emb[[index[x] for x, _ in pairs]]
        b = emb[[index[y] for _, y in pairs]]
        return np.sum(a * b, axis=1)
    return score


def bertscore_scorer(rescale: bool) -> Scorer:
    def score(pairs):
        from bert_score import score as bert_score
        _, _, f1 = bert_score([x for x, _ in pairs], [y for _, y in pairs],
                              model_type="xlm-roberta-large", lang="es",
                              rescale_with_baseline=rescale, verbose=False)
        return f1.numpy()
    return score


CONFIGS: list[tuple[str, Scorer]] = [
    ("cosine mpnet (paraphrase-multilingual-mpnet-base-v2)",
     cosine_scorer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")),
    ("cosine LaBSE", cosine_scorer("sentence-transformers/LaBSE")),
    ("cosine multilingual-e5-large", cosine_scorer("intfloat/multilingual-e5-large")),
    ("BERTScore F1 xlm-roberta-large, no rescaling", bertscore_scorer(rescale=False)),
    ("BERTScore F1 xlm-roberta-large, rescaled", bertscore_scorer(rescale=True)),
]


# ============================================================
# MAIN
# ============================================================

def run(peitho_path, students_path, sheet, selection_path, out_dir, configs=CONFIGS):
    selection = load_selection(selection_path)
    peitho = load_peitho(peitho_path)
    students = load_students(students_path, sheet)
    check_data(selection, peitho, students)

    pairs = build_pairs(selection, peitho, students)
    pair_list = list(zip(pairs["text_a"], pairs["text_b"]))
    print(f"{len(selection)} comments, {len(pairs)} Peitho-Human pairs "
          f"({int(pairs['same'].sum())} same comment)\n")

    summaries, per_comment = [], []
    for name, scorer in configs:
        print(f"Scoring: {name} ...")
        cs = comment_scores(pairs, np.asarray(scorer(pair_list), dtype=float))
        summaries.append(summarize(name, cs))
        per_comment.append(cs.assign(config=name))

    table = pd.DataFrame(summaries)
    table["selected"] = table["dz"] == table["dz"].max()
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "metric_selection.csv", index=False)
    pd.concat(per_comment)[["config", "comment", "same", "different", "d"]].to_csv(
        out_dir / "comment_scores.csv", index=False)

    print(f"\nPaired t-test per configuration (n = 40, Bonferroni alpha = {BONFERRONI_ALPHA})")
    print(f"{'Configuration':<52}{'same':>7}{'diff':>7}{'d':>8}{'dz':>7}{'t':>8}{'p':>10}")
    for r in table.sort_values("dz", ascending=False).itertuples():
        mark = "  <- selected" if r.selected else ""
        print(f"{r.config:<52}{r.same:>7.3f}{r.different:>7.3f}{r.mean_d:>8.3f}"
              f"{r.dz:>7.2f}{r.t:>8.2f}{r.p:>10.1e}{mark}")
    print(f"\nSaved {out_dir / 'metric_selection.csv'} and {out_dir / 'comment_scores.csv'}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peitho", required=True, type=Path)
    parser.add_argument("--students", required=True, type=Path)
    parser.add_argument("--sheet", default="respuestas_2017")
    parser.add_argument("--selection", default=DEFAULT_SELECTION, type=Path)
    parser.add_argument("--out-dir", default=Path("data/generated/metric_selection"), type=Path)
    args = parser.parse_args()
    run(args.peitho, args.students, args.sheet, args.selection, args.out_dir)


if __name__ == "__main__":
    main()
