"""Load the shared IMDb data made by 01_data_prep.ipynb.

Usage:
    from imdb_data import load_imdb
    df = load_imdb("data_out")
    train = df[df.split == "train"]      # BERT training; few-shot examples come from here only
    val   = df[df.split == "val"]        # checkpoint selection / prompt checks
    test_sample = df[df.in_test_sample]  # the 500 reviews every model is scored on
    test_full   = df[df.split == "test"] # all 25,000 test reviews (BERT only)

Model input is the column `text`: the review cut to its first 510 BERT tokens.
Labels: `label` ("pos"/"neg") and `label_id` (1/0). Length group: `length_group`, `length_group_id`.
"""
import pandas as pd


def load_imdb(data_dir="data_out"):
    meta = pd.read_csv(f"{data_dir}/imdb_meta.csv")
    text = pd.read_csv(f"{data_dir}/imdb_text.csv.gz", keep_default_na=False)
    df = meta.merge(text, on="uid", how="left", validate="one_to_one")
    df["text"] = [t[:e] for t, e in zip(df.text_clean, df.trunc_end)]
    return df
