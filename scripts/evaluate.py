from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "prompting_out"

bert = pd.read_csv(
    ROOT / "bert_out/preds_test_sample.csv"
)

summary = []
length_results = []


# Validate predictions against the BERT test sample.
def validate(df):
    assert len(df) == 500
    assert df["uid"].is_unique
    assert set(df["uid"]) == set(bert["uid"])

    matched = df.merge(
        bert[["uid", "label_id", "length_group_id"]],
        on="uid",
        suffixes=("", "_bert")
    )

    for col in ["label_id", "length_group_id"]:
        assert (matched[col] ==
                matched[col + "_bert"]).all()

    assert df["pred_id"].isin([0, 1]).all()
    assert df["label_id"].isin([0, 1]).all()

    assert (df["correct"] ==
            (df["label_id"] == df["pred_id"]).astype(int)).all()

    assert np.isfinite(df["prob_pos"]).all()
    assert df["prob_pos"].between(0, 1).all()

    if "logprob_neg" in df.columns:
        assert np.isfinite(
            df[["logprob_neg", "logprob_pos"]]
            .to_numpy()
        ).all()


# Calculate overall and length-group metrics.
def evaluate(df, model, shots):
    validate(df)

    acc = accuracy_score(df["label_id"], df["pred_id"])
    f1 = f1_score(
        df["label_id"], df["pred_id"], average="macro"
    )

    summary.append({
        "model": model,
        "shots": shots,
        "samples": len(df),
        "accuracy": acc,
        "macro_f1": f1,
        "correct": int(df["correct"].sum()),
        "incorrect": int(len(df) - df["correct"].sum()),
        "pred_positive": int((df["pred_id"] == 1).sum()),
        "pred_negative": int((df["pred_id"] == 0).sum()),
        "inference_minutes": (
            df["seconds"].sum() / 60
            if "seconds" in df.columns else None
        )
    })

    for group, subset in df.groupby("length_group_id"):
        length_results.append({
            "model": model,
            "shots": shots,
            "length_group_id": group,
            "samples": len(subset),
            "accuracy": accuracy_score(
                subset["label_id"], subset["pred_id"]
            ),
            "macro_f1": f1_score(
                subset["label_id"],
                subset["pred_id"],
                average="macro"
            )
        })

    print(
        f"{model:10s} {str(shots):10s} "
        f"Accuracy={acc:.4f} "
        f"Macro F1={f1:.4f} PASSED"
    )


evaluate(bert, "BERT", "fine-tuned")

for model in ["qwen", "pythia", "mistral", "qwen_base", "qwen_small"]:
    for shots in [0, 4, 8]:
        df = pd.read_csv(
            OUT / f"{model}_{shots}shot_test.csv"
        )
        evaluate(df, model, shots)

summary_df = pd.DataFrame(summary)
length_df = pd.DataFrame(length_results)

summary_df.to_csv(
    OUT / "overall_metrics.csv", index=False
)

length_df.to_csv(
    OUT / "length_metrics.csv", index=False
)

print("\n===== Overall Results =====")
print(summary_df.round(4).to_string(index=False))

print("\n===== Accuracy by Length =====")
print(length_df.pivot(
    index=["model", "shots"],
    columns="length_group_id",
    values="accuracy"
).to_string())

print("\nAll experiment checks passed.")
print("Saved overall_metrics.csv")
print("Saved length_metrics.csv")
