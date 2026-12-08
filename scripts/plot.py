import matplotlib.pyplot as plt
import pandas as pd

from score import GROUPS, OUT, best_per_family, short_name

FIG_DIR = OUT / "figures"

# One color per model family.
COLORS = {
    "BERT": "#191919",
    "Qwen": "#257de0",
    "Pythia": "#f47230",
    "Mistral": "#00b894",
}

# One marker per model size, so same-family lines differ.
MARKERS = {0.5: "v", 1.4: "o", 1.5: "o", 7.0: "D"}

TEXT = "#191919"
GRAY = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 8,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


# Solid line for instruct models, dashed for base models.
def line_style(model_type):
    return "-" if model_type == "instruct" else "--"


# Save a figure as PDF (for Overleaf) and PNG (for previews).
def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print("Saved", name)


# Write labels at the right end of lines, nudged apart
# so they don't overlap.
def end_labels(ax, labels, x, gap=0.75):
    labels = sorted(labels)

    for i in range(1, len(labels)):
        if labels[i][0] < labels[i - 1][0] + gap:
            labels[i][0] = labels[i - 1][0] + gap

    for y, text in labels:
        ax.text(x, y, text, va="center", fontsize=6.5, color=TEXT)


# Figure 1: macro F1 vs. number of examples, one line per
# model, with BERT as a dotted reference line.
def plot_shots(overall):
    bert = overall[overall["model"] == "BERT"].iloc[0]
    prompted = overall[overall["model"] != "BERT"]

    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    labels = []

    for model, rows in prompted.groupby("model"):
        rows = rows.sort_values("shots")
        first = rows.iloc[0]

        ax.plot(
            rows["shots"],
            100 * rows["macro_f1"],
            color=COLORS[first["family"]],
            ls=line_style(first["type"]),
            marker=MARKERS.get(first["size_b"], "o"),
            lw=1.5,
            ms=5,
            mec="white",
            mew=0.8,
        )

        labels.append([
            100 * rows["macro_f1"].iloc[-1],
            short_name(first),
        ])

    ax.axhline(
        100 * bert["macro_f1"], color=COLORS["BERT"],
        lw=1, ls=":"
    )
    labels.append([100 * bert["macro_f1"], "BERT (fine-tuned)"])

    end_labels(ax, labels, x=8.4)

    ax.set_xticks([0, 4, 8])
    ax.set_xlim(-0.4, 8.3)
    ax.set_xlabel("Labeled examples in the prompt")
    ax.set_ylabel("Macro F1 (%)")
    ax.text(
        0, -0.32,
        "Solid = instruction-tuned, dashed = base. "
        "500 test reviews.",
        transform=ax.transAxes, fontsize=6, color=GRAY
    )

    save(fig, "fig_shots")


# Figure 2: macro F1 by review length, BERT vs. each
# family's best setting.
def plot_length(overall, by_length):
    keep = [overall[overall["model"] == "BERT"].iloc[0]]
    keep += [row for _, row in best_per_family(overall).iterrows()]

    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    x = range(len(GROUPS))

    for row in keep:
        subset = by_length[
            (by_length["model"] == row["model"])
            & (by_length["shots"] == row["shots"])
        ].set_index("length_group").loc[GROUPS]

        label = short_name(row)

        if row["model"] != "BERT":
            label += f", {row['shots']}-shot"

        ax.plot(
            x,
            100 * subset["macro_f1"],
            color=COLORS[row["family"]],
            marker="o",
            lw=1.5,
            ms=4.5,
            mec="white",
            mew=0.8,
            label=label,
        )

    # Shade the group whose reviews were cut to 510 tokens.
    ax.axvspan(3.5, 4.5, color=GRID, alpha=0.6, lw=0)
    ax.text(
        4, ax.get_ylim()[1], "cut to\n510",
        ha="center", va="top", fontsize=6, color=GRAY
    )

    ax.set_xticks(list(x), GROUPS, fontsize=6.5)
    ax.set_xlabel("Review length (BERT tokens)")
    ax.set_ylabel("Macro F1 (%)")
    ax.legend(
        fontsize=6.5, loc="upper center",
        bbox_to_anchor=(0.5, -0.25)
    )

    save(fig, "fig_length")


# Figure 3: macro F1 vs. model size, one panel per number
# of examples. Only drawn once a family has two or more
# sizes of the same type.
def plot_size(overall):
    prompted = overall[overall["model"] != "BERT"]
    sizes = prompted.groupby(["family", "type"])["size_b"].nunique()

    if sizes.max() < 2:
        print("Skipped fig_size: no family has two sizes yet")
        return

    bert = overall[overall["model"] == "BERT"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)

    for ax, shots in zip(axes, [0, 4, 8]):
        subset = prompted[prompted["shots"] == shots]

        for (family, model_type), rows in subset.groupby(
            ["family", "type"]
        ):
            rows = rows.sort_values("size_b")

            ax.plot(
                rows["size_b"],
                100 * rows["macro_f1"],
                color=COLORS[family],
                ls=line_style(model_type),
                marker="o" if model_type == "instruct" else "s",
                lw=1.5,
                ms=4.5,
                mec="white",
                mew=0.8,
                label=f"{family} {model_type}",
            )

        ax.axhline(
            100 * bert["macro_f1"], color=COLORS["BERT"],
            lw=1, ls=":"
        )
        # Log scale with plain tick labels at the model sizes.
        # Sizes within 20% (like 1.4B and 1.5B) share a tick.
        ticks = []
        for size in sorted(prompted["size_b"].unique()):
            if ticks and size < ticks[-1] * 1.2:
                ticks[-1] = size
            else:
                ticks.append(size)

        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(ticks, [f"{t:g}B" for t in ticks], fontsize=6.5)
        ax.set_xlim(min(ticks) / 1.5, max(ticks) * 1.5)
        ax.set_title(f"{shots}-shot", fontsize=8, color=TEXT)

    axes[1].set_xlabel("Model size (log scale)")
    axes[0].set_ylabel("Macro F1 (%)")
    axes[0].text(
        0.02, 100 * bert["macro_f1"], " BERT",
        transform=axes[0].get_yaxis_transform(),
        va="bottom", fontsize=7, color=TEXT
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center",
        ncol=len(labels), bbox_to_anchor=(0.5, -0.2),
        fontsize=7
    )

    save(fig, "fig_size")


# Read the scores from score.py and draw every figure.
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    overall = pd.read_csv(OUT / "scores.csv")
    by_length = pd.read_csv(OUT / "scores_by_length.csv")

    plot_shots(overall)
    plot_length(overall, by_length)
    plot_size(overall)

    print("\nAll figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
