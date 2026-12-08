from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
BERT_DIR = ROOT / "bert_out"
PROMPT_DIR = ROOT / "prompting_out"
OUT = ROOT / "results_out"

SEED = 42
N_BOOT = 1000

# Family, size (billions) and type of every prompted model.
# Add a line here when a new model is run.
MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct": ("Qwen", 0.5, "instruct"),
    "Qwen/Qwen2.5-1.5B": ("Qwen", 1.5, "base"),
    "Qwen/Qwen2.5-1.5B-Instruct": ("Qwen", 1.5, "instruct"),
    "Qwen/Qwen2.5-7B-Instruct": ("Qwen", 7.0, "instruct"),
    "EleutherAI/pythia-1.4b": ("Pythia", 1.4, "base"),
    "mistralai/Mistral-7B-Instruct-v0.3": ("Mistral", 7.0, "instruct"),
}

GROUPS = ["1-152", "153-200", "201-287", "288-510", ">510"]


# Load BERT's predictions on the 500-review test sample.
def load_bert():
    bert = pd.read_csv(BERT_DIR / "preds_test_sample.csv")

    bert["model"] = "BERT"
    bert["shots"] = -1  # BERT uses no examples

    return bert


# Same checks as evaluate.py: 500 reviews, same reviews and labels as BERT, and a known model name.
def check(df, bert, name):
    assert len(df) == 500, name
    assert df["uid"].is_unique, name
    assert set(df["uid"]) == set(bert["uid"]), name
    assert df["pred_id"].isin([0, 1]).all(), name
    assert df["model"].nunique() == 1, name
    assert df["shots"].nunique() == 1, name

    model = df["model"].iloc[0]
    assert model in MODELS, f"{name}: add {model} to MODELS"

    matched = df.merge(
        bert[["uid", "label_id"]],
        on="uid",
        suffixes=("", "_bert")
    )
    assert (
        matched["label_id"] == matched["label_id_bert"]
    ).all(), name


# Load every prompted run from prompting_out.
def load_runs(bert):
    runs = []

    for path in sorted(PROMPT_DIR.glob("*_test.csv")):
        df = pd.read_csv(path)
        check(df, bert, path.name)
        runs.append(df)

    print("Prompted runs found:", len(runs))
    return runs


# Accuracy and macro F1 for one set of predictions.
def score(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }


# 95% bootstrap interval for macro F1.
def f1_interval(y, pred):
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    pred = np.asarray(pred)

    scores = []

    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        scores.append(
            f1_score(y[idx], pred[idx], average="macro")
        )

    low, high = np.percentile(scores, [2.5, 97.5])
    return low, high


# Exact McNemar test: does this run get different reviews right than BERT, more than chance would?
def mcnemar(run, bert):
    merged = run.merge(
        bert[["uid", "pred_id"]],
        on="uid",
        suffixes=("", "_bert")
    )

    run_ok = merged["pred_id"] == merged["label_id"]
    bert_ok = merged["pred_id_bert"] == merged["label_id"]

    only_bert = int((bert_ok & ~run_ok).sum())
    only_run = int((run_ok & ~bert_ok).sum())

    if only_bert + only_run == 0:
        return only_bert, only_run, 1.0

    p = binomtest(only_run, only_bert + only_run).pvalue
    return only_bert, only_run, p


# Score BERT and every run, overall and by length group.
def score_all(bert, runs):
    overall = []
    by_length = []

    for df in [bert] + runs:
        model = df["model"].iloc[0]
        shots = int(df["shots"].iloc[0])

        row = {"model": model, "shots": shots}
        row.update(score(df["label_id"], df["pred_id"]))

        low, high = f1_interval(df["label_id"], df["pred_id"])
        row["f1_low"] = low
        row["f1_high"] = high

        if model != "BERT":
            only_bert, only_run, p = mcnemar(df, bert)
            row["only_bert_right"] = only_bert
            row["only_model_right"] = only_run
            row["mcnemar_p"] = p

        row["pred_positive"] = int((df["pred_id"] == 1).sum())
        overall.append(row)

        for group, subset in df.groupby("length_group"):
            g = {
                "model": model,
                "shots": shots,
                "length_group": group,
                "n": len(subset),
            }
            g.update(score(subset["label_id"], subset["pred_id"]))
            by_length.append(g)

    overall = add_info(pd.DataFrame(overall))
    by_length = add_info(pd.DataFrame(by_length))
    return overall, by_length


# Add family, size and type columns from MODELS.
def add_info(df):
    info = dict(MODELS)
    info["BERT"] = ("BERT", 0.11, "fine-tuned")

    df["family"] = [info[m][0] for m in df["model"]]
    df["size_b"] = [info[m][1] for m in df["model"]]
    df["type"] = [info[m][2] for m in df["model"]]

    return df


# Short display name, e.g. "Qwen 1.5B instruct".
def short_name(row):
    if row["model"] == "BERT":
        return "BERT (fine-tuned)"

    return f"{row['family']} {row['size_b']:g}B {row['type']}"


# Each family's best setting (highest macro F1).
def best_per_family(overall):
    prompted = overall[overall["model"] != "BERT"]
    best = prompted.loc[
        prompted.groupby("family")["macro_f1"].idxmax()
    ]
    return best.sort_values("macro_f1", ascending=False)


# Format a score as a percent with one decimal.
def pct(x):
    return f"{100 * x:.1f}"


# Main LaTeX table: macro F1 by model and number of examples.
def main_table(overall):
    bert = overall[overall["model"] == "BERT"].iloc[0]
    prompted = overall[overall["model"] != "BERT"]
    best = prompted.groupby("shots")["macro_f1"].max()

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Type & 0-shot & 4-shot & 8-shot \\",
        r"\midrule",
        r"BERT-base (fine-tuned) & -- & \multicolumn{3}{c}{"
        + pct(bert["macro_f1"]) + r"} \\",
        r"\midrule",
    ]

    for model in MODELS:
        rows = prompted[prompted["model"] == model]

        if rows.empty:
            continue

        cells = []

        for shots in [0, 4, 8]:
            match = rows[rows["shots"] == shots]

            if match.empty:
                cells.append("--")
                continue

            f1 = match["macro_f1"].iloc[0]
            text = pct(f1)

            if f1 == best[shots]:
                text = r"\textbf{" + text + "}"

            cells.append(text)

        first = rows.iloc[0]
        name = f"{first['family']} {first['size_b']:g}B"
        lines.append(
            f"{name} & {first['type']} & "
            + " & ".join(cells) + r" \\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro F1 (\%) on the 500-review test sample. "
        r"BERT is fine-tuned on $\sim$22.6k training reviews; "
        r"the other models are prompted with 0, 4, or 8 labeled "
        r"examples (Mistral runs in 4-bit). Best prompted score "
        r"per column in bold. 95\% confidence intervals are "
        r"about $\pm$2 points.}",
        r"\label{tab:main}",
        r"\end{table}",
    ]

    (OUT / "main_table.tex").write_text("\n".join(lines) + "\n")


# Length LaTeX table: BERT vs. each family's best setting.
def length_table(overall, by_length):
    keep = [overall[overall["model"] == "BERT"].iloc[0]]
    keep += [row for _, row in best_per_family(overall).iterrows()]

    header = " & ".join(g.replace(">", r"$>$") for g in GROUPS)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & " + header + r" \\",
        r"\midrule",
    ]

    for row in keep:
        subset = by_length[
            (by_length["model"] == row["model"])
            & (by_length["shots"] == row["shots"])
        ].set_index("length_group")

        cells = [pct(subset.loc[g, "macro_f1"]) for g in GROUPS]
        name = short_name(row)

        if row["model"] != "BERT":
            name += f", {row['shots']}-shot"

        lines.append(name + " & " + " & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro F1 (\%) by review length in BERT tokens "
        r"(100 reviews per group, so differences under about "
        r"5 points are within noise). Reviews over 510 tokens "
        r"are cut to their first 510.}",
        r"\label{tab:length}",
        r"\end{table}",
    ]

    (OUT / "length_table.tex").write_text("\n".join(lines) + "\n")


# Score everything and save the tables.
def main():
    OUT.mkdir(exist_ok=True)

    bert = load_bert()
    runs = load_runs(bert)

    overall, by_length = score_all(bert, runs)

    overall.to_csv(OUT / "scores.csv", index=False)
    by_length.to_csv(OUT / "scores_by_length.csv", index=False)

    main_table(overall)
    length_table(overall, by_length)

    columns = [
        "model", "shots", "accuracy", "macro_f1",
        "f1_low", "f1_high", "mcnemar_p",
    ]

    print("\nOverall Results")
    print(
        overall.sort_values("macro_f1", ascending=False)[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAll checks passed.")
    print("Saved scores.csv, scores_by_length.csv")
    print("Saved main_table.tex, length_table.tex")


if __name__ == "__main__":
    main()
