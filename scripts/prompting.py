import argparse
import csv
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

from prepare_data import (
    load_data,
    select_examples,
    select_test_sample
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "prompting_out"

MODELS = {
    "qwen_base": "Qwen/Qwen2.5-1.5B",
    "qwen_small": "Qwen/Qwen2.5-0.5B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
    "pythia": "EleutherAI/pythia-1.4b"
}

LABELS = ["negative", "positive"]


# Load a pretrained language model onto the GPU.
def load_model(name):
    model_id = MODELS[name]

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=(name != 'mistral')
    )

    if name == "mistral":
        from transformers import BitsAndBytesConfig

        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_use_double_quant=True
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=config,
            torch_dtype=torch.float32,
            device_map={"": 0},
            attn_implementation="eager"
        )

        model.eval()
        return tokenizer, model

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map={"": 0},
        attn_implementation="eager"
    )

    model.eval()
    return tokenizer, model


# Construct a prompt with the requested examples.
def build_prompt(review, examples, shots):
    prompt = (
        "Classify the sentiment of each movie "
        "review as positive or negative.\n\n"
    )

    for _, row in examples.head(shots).iterrows():
        label = LABELS[int(row["label_id"])]

        prompt += (
            f"Review: {row['review']}\n"
            f"Sentiment: {label}\n\n"
        )

    prompt += (
        f"Review: {review}\n"
        "Sentiment:"
    )

    return prompt


# Calculate the conditional log probability
# of a complete candidate label.
@torch.inference_mode()
def score_labels(prompt, tokenizer, model):
    prefix = tokenizer.encode(
        prompt, add_special_tokens=False
    )

    scores = []

    for label in LABELS:
        full = tokenizer.encode(
            prompt + " " + label,
            add_special_tokens=False
        )

        if full[:len(prefix)] != prefix:
            raise ValueError(
                "Tokenizer boundary mismatch."
            )

        target = full[len(prefix):]

        if not target:
            raise ValueError("Empty label tokens.")

        if len(full) > model.config.max_position_embeddings:
            raise ValueError("Context limit exceeded.")

        ids = torch.tensor(
            [full[:-1]], device="cuda"
        )

        outputs = model(
            input_ids=ids,
            use_cache=False
        )

        logits = outputs.logits[
            0,
            len(prefix)-1:len(full)-1,
            :
        ].float()

        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite logits detected')

        log_probs = torch.log_softmax(
            logits, dim=-1
        )

        target_ids = torch.tensor(
            target, device="cuda"
        )

        score = log_probs.gather(
            1, target_ids.unsqueeze(1)
        ).sum().item()

        scores.append(score)

        del outputs, logits, log_probs

    probs = torch.softmax(
        torch.tensor(scores), dim=0
    )

    if not torch.isfinite(probs).all():
        raise RuntimeError('Invalid label probabilities')

    pred_id = int(probs.argmax().item())

    return (
        pred_id,
        float(probs[1]),
        scores[0],
        scores[1],
        len(prefix)
    )


# Run experiments and save each prediction.
def run_experiment(args):
    OUT.mkdir(exist_ok=True)

    df = load_data()

    train = df[df["split"] == "train"]
    examples = select_examples(train)

    if args.split == "val":
        sample = df[df["split"] == "val"]
        sample = sample.sample(
            frac=1, random_state=42
        )
    else:
        sample = select_test_sample(df)

    if args.limit:
        sample = sample.head(args.limit)

    tokenizer, model = load_model(args.model)

    print("Model loaded:", MODELS[args.model])
    print("Examples:", len(examples))

    examples[[
        "uid", "label", "review"
    ]].to_csv(
        OUT / "few_shot_examples.csv",
        index=False
    )

    for shots in args.shots:
        path = OUT / (
            f"{args.model}_{shots}shot_"
            f"{args.split}.csv"
        )

        done = set()

        if path.exists():
            with path.open() as f:
                done = {
                    r["uid"]
                    for r in csv.DictReader(f)
                }

        fields = [
            "uid", "label", "label_id",
            "pred_label", "pred_id",
            "prob_pos", "correct",
            "n_tokens", "length_group",
            "length_group_id",
            "logprob_neg", "logprob_pos",
            "prompt_tokens", "seconds",
            "model", "shots"
        ]

        print(f"\nStarting {shots}-shot")
        print("Existing predictions:", len(done))

        with path.open("a", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=fields
            )

            if path.stat().st_size == 0:
                writer.writeheader()

            for i, (_, row) in enumerate(
                sample.iterrows(), 1
            ):
                if row["uid"] in done:
                    continue

                start = time.perf_counter()

                prompt = build_prompt(
                    row["review"], examples, shots
                )

                pred, prob, neg, pos, tokens = (
                    score_labels(
                        prompt, tokenizer, model
                    )
                )

                elapsed = time.perf_counter() - start

                correct = int(
                    pred == int(row["label_id"])
                )

                writer.writerow({
                    "uid": row["uid"],
                    "label": row["label"],
                    "label_id": row["label_id"],
                    "pred_label": "pos" if pred else "neg",
                    "pred_id": pred,
                    "prob_pos": prob,
                    "correct": correct,
                    "n_tokens": row["n_tokens"],
                    "length_group": row["length_group"],
                    "length_group_id": row["length_group_id"],
                    "logprob_neg": neg,
                    "logprob_pos": pos,
                    "prompt_tokens": tokens,
                    "seconds": round(elapsed, 4),
                    "model": MODELS[args.model],
                    "shots": shots
                })

                f.flush()

                print(
                    f"[{i}/{len(sample)}] "
                    f"{row['uid']} "
                    f"pred={pred} "
                    f"correct={correct} "
                    f"tokens={tokens} "
                    f"time={elapsed:.2f}s",
                    flush=True
                )

        print("Saved:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS,
        default="qwen"
    )

    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        choices=[0, 4, 8],
        default=[0, 4, 8]
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()
    torch.manual_seed(42)

    run_experiment(args)
