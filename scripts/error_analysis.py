import argparse
import csv
import gzip
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path


def read_rows(archive, name):
    with archive.open(name) as member:
        stream = gzip.GzipFile(fileobj=member) if name.endswith(".gz") else member
        with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            yield from csv.DictReader(text)


def index(rows):
    result = {}
    for row in rows:
        uid = row["uid"]
        if uid in result:
            raise ValueError(f"Duplicate ID {uid}")
        result[uid] = row
    return result


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(archive, out):
    with archive.open("data_out/test_sample_ids.txt") as source:
        ids = source.read().decode().splitlines()
    bert = index(read_rows(archive, "bert_out/preds_test_sample.csv"))
    suffix = "/prompting_out/mistral_4shot_test.csv"
    lm_file, = [name for name in archive.namelist() if name.endswith(suffix)]
    lm = index(read_rows(archive, lm_file))
    meta = index(read_rows(archive, "data_out/imdb_meta.csv"))
    if len(ids) != 500 or len(set(ids)) != 500 or set(ids) != bert.keys() or bert.keys() != lm.keys():
        raise ValueError("Expected predictions for the same 500 unique sample IDs")
    sample = set(ids)
    train_texts = set()
    train_count = 0
    reviews = {}
    for row in read_rows(archive, "data_out/imdb_text.csv.gz"):
        uid, text = row["uid"], row["text_clean"]
        if meta[uid]["split"] == "train":
            train_texts.add(text)
            train_count += 1
        if uid in sample:
            reviews[uid] = text

    paired = []
    for uid in sorted(ids):
        b, m, info = bert[uid], lm[uid], meta[uid]
        gold = info["label"]
        if (info["split"] != "test" or b["label"] != gold or m["label"] != gold
                or m["shots"] != "4" or gold not in ("pos", "neg")
                or any(row["pred_label"] not in ("pos", "neg") for row in (b, m))):
            raise ValueError(f"Inconsistent predictions or metadata for {uid}")
        group = {(True, True): "both_right", (False, False): "both_wrong",
                 (False, True): "bert_only_wrong", (True, False): "mistral_only_wrong"}[
                     b["pred_label"] == gold, m["pred_label"] == gold]
        paired.append(dict(uid=uid, gold=gold, bert=b["pred_label"], mistral=m["pred_label"],
                           outcome=group, length_group=info["length_group"]))

    rng = random.Random(42)
    chosen = []
    for group in ("both_wrong", "bert_only_wrong", "mistral_only_wrong"):
        chosen.extend(rng.sample([r for r in paired if r["outcome"] == group], 6))
    rng.shuffle(chosen)
    key, sheet = [], []
    for i, row in enumerate(chosen[:9], 1):
        uid = row["uid"]
        case = f"R{i:02d}"
        key.append(dict(case=case, **row))
        sheet.append(dict(case=case, review=reviews[uid][:int(meta[uid]["trunc_end"])],
                          primary_tag="", evidence=""))
    counts = Counter(row["outcome"] for row in paired)
    length_counts = []
    for length in ("1-152", "153-200", "201-287", "288-510", ">510"):
        rows = [r for r in paired if r["length_group"] == length]
        if len(rows) != 100:
            raise ValueError(f"Expected 100 reviews in {length}")
        tally = Counter(r["outcome"] for r in rows)
        length_counts.append(dict(length_group=length, total=len(rows), **{k: tally[k] for k in sorted(counts)}))
    summary = dict(sample_size=len(ids), overlap=counts, training_records=train_count,
                   exact_train_matches=[uid for uid in sorted(ids) if reviews[uid] in train_texts])
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "paired_predictions.csv", paired)
    save_csv(out / "counts_by_length.csv", length_counts)
    save_csv(out / "review_key.csv", key)
    save_csv(out / "blind_reviews.csv", sheet)
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_file", type=Path)
    parser.add_argument("output", type=Path, help="A new directory for generated outputs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve earlier annotations")
    with zipfile.ZipFile(args.zip_file) as data:
        analyze(data, args.output)
