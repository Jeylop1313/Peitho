"""
Stage 5 similarity analysis: proximity of Peitho's reasoning traces to the
human traces (Table 2 of the article) and discriminative capacity of the
metric (Table 3).

Definitive version. Fixes relative to the June notebooks:
  1. Unit of analysis is the COMMENT (n = 40), not the individual pair of
     traces. Pairs share traces, so they are not independent; testing them
     as independent inflated t. Every test here is a paired t-test over
     comment-level means (PH_c vs HH_c), df = n_comments - 1.
  2. Levels 3 and 4 use ALL other comments instead of one random comment,
     and PH and HH are computed against the same set of comments. Results
     no longer depend on a random seed.
  3. A single procedure for level 1: the "Global" row of Table 2 and
     level 1 of Table 3 are the same test.
  4. Exact p-values (never "n.s.") and TOST equivalence for the main
     result.
  5. Optional exclusion of same-participant HH pairs (set PARTICIPANT_COL).

Outputs (printed and saved as CSV):
  - table2_proximity.csv          Table 2: PH vs HH per SEC + global (level 1)
  - table3_discriminative_capacity.csv
                                  Table 3: PH and HH per correspondence level,
                                  with PH vs HH at each level
  - annex_level_drop.csv          Annex: drop from level 1 to levels 2, 3, 4
                                  within PH and within HH (t, p, dz)
  - comment_level_scores.csv      per-comment means, for auditing

Usage (Colab, files in the working directory):
  !pip install -q -r requirements_colab.txt
  !python similarity_analysis.py \
      --peitho peitho_traces_40_summarized.json \
      --students Peitho_reasoning_evaluation.xlsx
"""

import argparse
import json
from itertools import combinations
from typing import Callable, Optional

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

SECS = ["relevance", "implication", "coping", "normative"]
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# 1-based column of the participant id in the sheet, if the sheet has one.
# When set, HH pairs written by the same person are excluded.
PARTICIPANT_COL: Optional[int] = None

# Equivalence margin for TOST, as a paired effect size: |dz| < 0.5.
# The margin in cosine units is 0.5 * sd(PH - HH) of each comparison.
EQUIV_DZ = 0.5

LEVELS = {
    1: "Mismo comentario, mismo SEC",
    2: "Mismo comentario, distinto SEC",
    3: "Distinto comentario, mismo SEC",
    4: "Distinto comentario, distinto SEC",
}


# ============================================================
# DATA LOADING
# ============================================================

def load_peitho(path: str) -> dict:
    """Return {comment_id: record} from the summarized Peitho traces."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {str(r["index"]).strip(): r for r in data}


def load_students(path: str, sheet: str,
                  participant_col: Optional[int]) -> dict:
    """Return {comment_id: [{"pid": ..., "secs": [4 texts]}, ...]}.

    Layout: column 1 = comment id, columns 2-5 = the four SEC traces.
    """
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet]
    students: dict = {}
    for row_idx, row in enumerate(ws.iter_rows(min_row=2, values_only=True),
                                  start=2):
        if row[0] is None:
            continue
        tid = str(row[0]).strip()
        secs = [str(v or "").strip() for v in row[1:5]]
        if participant_col is not None:
            pid = str(row[participant_col - 1]).strip()
        else:
            pid = f"row{row_idx}"  # unique: no same-person exclusion possible
        students.setdefault(tid, []).append({"pid": pid, "secs": secs})
    wb.close()
    return students


# ============================================================
# EMBEDDINGS
# ============================================================

def sentence_transformer_encoder(model_name: str = MODEL_NAME) -> Callable:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    def encode(texts: list) -> np.ndarray:
        return model.encode(texts, convert_to_numpy=True,
                            show_progress_bar=False, batch_size=64)
    return encode


def embed_all(peitho_map: dict, students: dict, encode: Callable):
    """Encode every trace once and return L2-normalized arrays.

    peitho_emb[c]: (4, d)       one trace per SEC
    human_emb[c]:  (k, 4, d)    k participants x 4 SECs
    human_pid[c]:  list of k participant ids
    """
    comments = sorted(c for c in students if c in peitho_map)
    texts, n_empty = [], 0

    def add(text: str) -> int:
        nonlocal n_empty
        if not text.strip():
            n_empty += 1
            text = " "  # same convention as the original notebooks
        texts.append(text)
        return len(texts) - 1

    p_idx = {c: [add(peitho_map[c]["summaries"].get(s, "")) for s in SECS]
             for c in comments}
    h_idx = {c: [[add(ann["secs"][i]) for i in range(len(SECS))]
                 for ann in students[c]] for c in comments}

    emb = encode(texts)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

    peitho_emb = {c: emb[p_idx[c]] for c in comments}
    human_emb = {c: emb[np.array(h_idx[c])] for c in comments}
    human_pid = {c: [ann["pid"] for ann in students[c]] for c in comments}
    return comments, peitho_emb, human_emb, human_pid, n_empty


# ============================================================
# COMMENT-LEVEL SCORES
# ============================================================

SAME_SEC = np.eye(len(SECS), dtype=bool)
DIFF_SEC = ~SAME_SEC


def block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosines between trace sets a (m,4,d) and b (n,4,d) -> (m,n,4,4)."""
    return np.einsum("isd,jtd->ijst", a, b)


def comment_scores(comments, peitho_emb, human_emb, human_pid) -> pd.DataFrame:
    """One row per comment with PH/HH means for each level and SEC cell."""
    rows = []
    for c in comments:
        P = peitho_emb[c][None]          # (1,4,d)
        H = human_emb[c]                 # (k,4,d)
        pids = human_pid[c]
        k = H.shape[0]
        row = {"comment": c, "n_humans": k}

        # ---- same comment (levels 1 and 2) ----
        ph = block(P, H)[0]              # (k,4,4)
        hh = block(H, H)                 # (k,k,4,4)
        hh_pairs = [(a, b) for a, b in combinations(range(k), 2)
                    if pids[a] != pids[b]]

        row["PH_L1"] = ph[:, SAME_SEC].mean()
        row["PH_L2"] = ph[:, DIFF_SEC].mean()
        row["HH_L1"] = np.mean([hh[a, b][SAME_SEC] for a, b in hh_pairs])
        row["HH_L2"] = np.mean([hh[a, b][DIFF_SEC] for a, b in hh_pairs])
        for i, s in enumerate(SECS):   # SEC cells for the similarity table
            row[f"PH_{s}"] = ph[:, i, i].mean()
            row[f"HH_{s}"] = np.mean([hh[a, b, i, i] for a, b in hh_pairs])

        # ---- different comments (levels 3 and 4): all other comments ----
        ph3, ph4, hh3, hh4 = [], [], [], []
        for o in comments:
            if o == c:
                continue
            Ho, pids_o = human_emb[o], human_pid[o]
            ph_o = block(P, Ho)[0]       # (k_o,4,4)
            ph3.append(ph_o[:, SAME_SEC].ravel())
            ph4.append(ph_o[:, DIFF_SEC].ravel())
            hh_o = block(H, Ho)          # (k,k_o,4,4)
            for a in range(k):
                for b in range(Ho.shape[0]):
                    if pids[a] == pids_o[b]:
                        continue         # same person on two comments
                    hh3.append(hh_o[a, b][SAME_SEC])
                    hh4.append(hh_o[a, b][DIFF_SEC])
        row["PH_L3"] = np.concatenate(ph3).mean()
        row["PH_L4"] = np.concatenate(ph4).mean()
        row["HH_L3"] = np.concatenate(hh3).mean()
        row["HH_L4"] = np.concatenate(hh4).mean()
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# TESTS
# ============================================================

def paired_test(ph: pd.Series, hh: pd.Series) -> dict:
    """Paired t-test of PH vs HH over comments, plus CI, dz and Wilcoxon."""
    d = (ph - hh).to_numpy()
    n = d.size
    mean_d, sd_d = d.mean(), d.std(ddof=1)
    se = sd_d / np.sqrt(n)
    t_res = stats.ttest_rel(ph, hh)
    crit = stats.t.ppf(0.975, n - 1)
    return {
        "PH": ph.mean(), "HH": hh.mean(), "delta": mean_d,
        "CI95_low": mean_d - crit * se, "CI95_high": mean_d + crit * se,
        "t": float(t_res.statistic), "df": n - 1, "p": float(t_res.pvalue),
        "dz": mean_d / sd_d if sd_d > 0 else np.nan,
        "p_wilcoxon": float(stats.wilcoxon(ph, hh).pvalue),
        "n": n,
    }


def tost(ph: pd.Series, hh: pd.Series, dz_margin: float) -> dict:
    """Paired TOST: is |dz| < dz_margin? Equivalent if p_tost < .05.

    The margin is converted to cosine units with the sd of the differences.
    """
    d = (ph - hh).to_numpy()
    n = d.size
    margin = dz_margin * d.std(ddof=1)
    se = d.std(ddof=1) / np.sqrt(n)
    p_lower = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)
    p_upper = stats.t.cdf((d.mean() - margin) / se, n - 1)
    crit = stats.t.ppf(0.95, n - 1)
    return {"margin": margin, "CI90_low": d.mean() - crit * se,
            "CI90_high": d.mean() + crit * se,
            "p_tost": max(p_lower, p_upper)}


# ============================================================
# TABLES
# ============================================================

def table2_proximity(scores: pd.DataFrame) -> pd.DataFrame:
    """Table 2: PH vs HH per SEC and global, over comments.

    Means and SDs are computed over comment-level scores. Every row has a
    paired t-test (uncorrected p); the global row also has the TOST.
    """
    cells = [(s, f"PH_{s}", f"HH_{s}") for s in SECS]
    cells.append(("Global", "PH_L1", "HH_L1"))
    rows = []
    for name, ph_col, hh_col in cells:
        ph, hh = scores[ph_col], scores[hh_col]
        test = paired_test(ph, hh)
        row = {"SEC": name,
               "PH_M": ph.mean(), "PH_SD": ph.std(ddof=1),
               "HH_M": hh.mean(), "HH_SD": hh.std(ddof=1),
               "t": test["t"], "df": test["df"], "p": test["p"]}
        if name == "Global":
            row.update({f"tost_{k}": v
                        for k, v in tost(ph, hh, EQUIV_DZ).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def table3_discriminative_capacity(scores: pd.DataFrame) -> pd.DataFrame:
    """Table 3: similarity by correspondence level, over comments.

    For each level: PH and HH means and SDs and a paired t-test of PH vs HH
    (uncorrected p). Equivalence attributed to the full correspondence
    appears at level 1 and not at the levels that share only the SEC (3),
    only the comment (2) or nothing (4).
    """
    rows = []
    for lvl, name in LEVELS.items():
        ph, hh = scores[f"PH_L{lvl}"], scores[f"HH_L{lvl}"]
        test = paired_test(ph, hh)
        rows.append({"level": lvl, "name": name,
                     "PH_M": ph.mean(), "PH_SD": ph.std(ddof=1),
                     "HH_M": hh.mean(), "HH_SD": hh.std(ddof=1),
                     "t": test["t"], "df": test["df"], "p": test["p"]})
    return pd.DataFrame(rows)


def annex_level_drop(scores: pd.DataFrame) -> pd.DataFrame:
    """Annex: drop from level 1 to levels 2, 3, 4 within PH and within HH.

    Paired t-test over comments (uncorrected p) and dz of the drop. Level 1
    vs level 2 shows whether traces are differentiated by construct.
    """
    rows = []
    for kind in ("PH", "HH"):
        for lvl in (2, 3, 4):
            a, b = scores[f"{kind}_L1"], scores[f"{kind}_L{lvl}"]
            d = a - b
            t_res = stats.ttest_rel(a, b)
            rows.append({"kind": kind, "comparison": f"L1 vs L{lvl}",
                         "mean_L1": a.mean(), "mean_level": b.mean(),
                         "drop": d.mean(), "t": float(t_res.statistic),
                         "df": len(d) - 1, "p": float(t_res.pvalue),
                         "dz": d.mean() / d.std(ddof=1)})
    return pd.DataFrame(rows)


# ============================================================
# ENTRY POINT
# ============================================================

def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def print_tables(sim: pd.DataFrame, tab3: pd.DataFrame,
                 drop: pd.DataFrame) -> None:
    line = "-" * 96
    print("\nTABLE 2: PROXIMITY TO HUMAN REASONING (paired over comments)")
    print(line)
    print(f"{'SEC':<13}{'PH (M +/- SD)':>18}{'HH (M +/- SD)':>18}"
          f"{'t':>8}{'df':>4}{'p':>9}")
    for _, r in sim.iterrows():
        ph = f"{r.PH_M:.3f} +/- {r.PH_SD:.3f}"
        hh = f"{r.HH_M:.3f} +/- {r.HH_SD:.3f}"
        print(f"{r.SEC:<13}{ph:>18}{hh:>18}"
              f"{r.t:>8.3f}{r.df:>4}{fmt_p(r.p):>9}")
    g = sim.iloc[-1]
    verdict = "equivalent" if g.tost_p_tost < 0.05 else "not shown"
    print(f"Global TOST (dz = +/-{EQUIV_DZ}): margin +/-{g.tost_margin:.3f}  "
          f"CI90 [{g.tost_CI90_low:+.3f}, {g.tost_CI90_high:+.3f}]  "
          f"p_tost = {fmt_p(g.tost_p_tost)}  -> {verdict}")

    print("\nTABLE 3: DISCRIMINATIVE CAPACITY OF THE METRIC "
          "(paired over comments, uncorrected p)")
    print(line)
    print(f"{'Level':<36}{'PH (M +/- SD)':>17}{'HH (M +/- SD)':>17}"
          f"{'t':>8}{'df':>4}{'p':>9}")
    for _, r in tab3.iterrows():
        ph = f"{r.PH_M:.3f} +/- {r.PH_SD:.3f}"
        hh = f"{r.HH_M:.3f} +/- {r.HH_SD:.3f}"
        print(f"{r['name']:<36}{ph:>17}{hh:>17}"
              f"{r.t:>8.3f}{r.df:>4}{fmt_p(r.p):>9}")

    print("\nANNEX: DROP FROM LEVEL 1 (within group, paired over comments, "
          "uncorrected p)")
    print(line)
    print(f"{'Group':<7}{'Comparison':<12}{'L1':>7}{'Level':>7}{'Drop':>8}"
          f"{'t':>9}{'df':>4}{'p':>9}{'dz':>7}")
    for _, r in drop.iterrows():
        print(f"{r.kind:<7}{r.comparison:<12}{r.mean_L1:>7.3f}"
              f"{r.mean_level:>7.3f}{r['drop']:>+8.3f}{r.t:>9.3f}{r.df:>4}"
              f"{fmt_p(r.p):>9}{r.dz:>7.2f}")


def run(peitho_path: str, students_path: str, sheet: str,
        encode: Callable) -> dict:
    peitho_map = load_peitho(peitho_path)
    students = load_students(students_path, sheet, PARTICIPANT_COL)
    comments, p_emb, h_emb, h_pid, n_empty = embed_all(
        peitho_map, students, encode)

    k_counts = pd.Series([h_emb[c].shape[0] for c in comments]).value_counts()
    print(f"Comments analysed: {len(comments)}")
    print(f"Participants per comment: {k_counts.to_dict()}")
    print(f"Empty traces replaced by ' ': {n_empty}")
    print("Same-participant exclusion: "
          + ("ON" if PARTICIPANT_COL else "OFF (no participant column set)"))

    scores = comment_scores(comments, p_emb, h_emb, h_pid)
    sim = table2_proximity(scores)
    tab3 = table3_discriminative_capacity(scores)
    drop = annex_level_drop(scores)

    print_tables(sim, tab3, drop)
    scores.to_csv("comment_level_scores.csv", index=False)
    sim.to_csv("table2_proximity.csv", index=False)
    tab3.to_csv("table3_discriminative_capacity.csv", index=False)
    drop.to_csv("annex_level_drop.csv", index=False)
    print("\nSaved: table2_proximity.csv, table3_discriminative_capacity.csv, "
          "annex_level_drop.csv, comment_level_scores.csv")
    return {"scores": scores, "table2": sim, "table3": tab3,
            "annex_drop": drop}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peitho", required=True)
    parser.add_argument("--students", required=True)
    parser.add_argument("--sheet", default="respuestas_2017")
    args = parser.parse_args()
    run(args.peitho, args.students, args.sheet,
        sentence_transformer_encoder())


if __name__ == "__main__":
    main()
