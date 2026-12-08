from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_out"

SEED = 42


# Load metadata and review text, then merge by UID.
def load_data():
    meta = pd.read_csv(DATA_DIR / "imdb_meta.csv")

    text = pd.read_csv(
        DATA_DIR / "imdb_text.csv.gz",
        keep_default_na=False
    )

    df = meta.merge(
        text, on="uid", validate="one_to_one"
    )

    assert len(df) == 50000
    assert df["uid"].is_unique

    # Apply the same truncation as BERT.
    df["review"] = [
        text[:int(end)]
        for text, end in zip(
            df["text_clean"], df["trunc_end"]
        )
    ]

    return df


# Select balanced examples from training data only.
def select_examples(train):
    train = train[train['n_tokens'].between(20, 100)]
    positive = train[
        train["label_id"] == 1
    ].sample(n=4, random_state=SEED)

    negative = train[
        train["label_id"] == 0
    ].sample(n=4, random_state=SEED)

    examples = []

    for i in range(4):
        examples.append(positive.iloc[i])
        examples.append(negative.iloc[i])

    return pd.DataFrame(examples).reset_index(drop=True)


# Load the exact 500 test reviews used by BERT.
def select_test_sample(df):
    ids = (
        DATA_DIR / "test_sample_ids.txt"
    ).read_text().splitlines()

    test = df[df["split"] == "test"]

    sample = test.set_index("uid").loc[ids].reset_index()

    assert len(sample) == 500
    assert sample["uid"].is_unique

    return sample


# Verify dataset integrity and print statistics.
def main():
    df = load_data()

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    examples = select_examples(train)
    sample = select_test_sample(df)

    assert not set(examples["uid"]) & set(sample["uid"])
    assert not set(examples["uid"]) & set(val["uid"])

    print("Dataset loaded successfully.")
    print("Training:", len(train))
    print("Validation:", len(val))
    print("Test sample:", len(sample))

    print("\nTest sample distribution:")
    print(pd.crosstab(
        sample["length_group_id"],
        sample["label"]
    ))

    print("\nFew-shot examples:")
    print(examples[["uid", "label", "n_tokens"]])

    print("\nAll data checks passed.")


if __name__ == "__main__":
    main()
