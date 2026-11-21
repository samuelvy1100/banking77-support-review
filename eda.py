"""Profile BANKING77 training data and create grouped development splits."""

import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/banking77/train.parquet"
OUTPUT = ROOT / "artifacts/eda"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
SOURCE_URL = (
    f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REVISION}"
    "/data/train-00000-of-00001.parquet"
)
SHA256 = "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a"
SEED = 6000
SPLITS = ("fit", "validation", "replay")
FRACTIONS = (0.70, 0.15, 0.15)
PRIORITY = (16, 20, 22, 28, 41, 42)
SIMILARITY = 0.92

# Reviewed exceptions at the threshold, keyed by source row numbers.
KEEP_APART = {
    (3156, 3206): "Top-up status vs. reason for cancellation",
    (3183, 3228): "Top-up status vs. reason for reversal",
    (4464, 4495): "Account fraud vs. card fraud",
    (6326, 6443): "Duplicate on card vs. on account",
    (7747, 7759): "Reason for verification vs. whether it is required",
    (8064, 8154): "Steps to get a physical card vs. whether one is offered",
    (9876, 9925): "Ordering steps vs. eligibility in the US",
}


def load_training():
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE_URL, timeout=30) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != SHA256:
            raise ValueError("Downloaded training shard has an unexpected checksum.")
        with tempfile.NamedTemporaryFile(dir=SOURCE.parent, delete=False) as temporary:
            temporary.write(contents)
        Path(temporary.name).replace(SOURCE)

    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Unexpected training shard checksum: {SOURCE}")

    frame = pd.read_parquet(SOURCE)
    metadata = pq.read_schema(SOURCE).metadata
    names = json.loads(metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    if frame.shape != (10003, 2) or set(frame.columns) != {"text", "label"}:
        raise ValueError("Unexpected BANKING77 training schema.")
    if (
        frame.isna().any().any()
        or frame["text"].str.strip().eq("").any()
        or len(names) != 77
        or set(frame["label"]) != set(range(len(names)))
    ):
        raise ValueError("Invalid BANKING77 text or labels.")

    frame.index.name = "source_row"
    frame["message_id"] = [f"banking77-train-{row:05d}" for row in frame.index]
    frame["intent"] = frame["label"].map(dict(enumerate(names)))
    frame["priority"] = frame["label"].isin(PRIORITY)
    frame["characters"] = frame["text"].str.len()
    frame["tokens"] = frame["text"].str.count(r"\b\w+\b")
    return frame


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "").replace("'", "")
    return re.sub(r"[\W_]+", " ", text).strip()


def review_pairs(frame, normalized):
    representatives = normalized.drop_duplicates()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float64)
    vectors = vectorizer.fit_transform(representatives)
    source_rows = representatives.index.to_numpy()
    rows = []
    for start in range(0, len(representatives), 256):
        similarities = (vectors[start:start + 256] @ vectors.T).tocoo()
        left = similarities.row + start
        right = similarities.col
        selected = (left < right) & (similarities.data >= SIMILARITY)
        rows.extend(zip(
            source_rows[left[selected]], source_rows[right[selected]], similarities.data[selected],
        ))

    pairs = pd.DataFrame(rows, columns=["left_row", "right_row", "similarity"])
    keys = list(zip(pairs["left_row"], pairs["right_row"]))
    if len(keys) != 90 or not KEEP_APART.keys() <= set(keys):
        raise ValueError("Similarity screen differs from the reviewed BANKING77 pairs.")
    pairs["review_note"] = [KEEP_APART.get(key, "Same support request") for key in keys]
    pairs["group_together"] = [key not in KEEP_APART for key in keys]
    for side in ("left", "right"):
        pairs[f"{side}_intent"] = pairs[f"{side}_row"].map(frame["intent"])
    return pairs.sort_values(
        ["similarity", "left_row", "right_row"], ascending=[False, True, True],
    )


def duplicate_groups(frame, normalized, pairs):
    # Connected components keep linked variants together, including conflicting labels.
    representatives = normalized.drop_duplicates()
    exact = normalized.map(pd.Series(representatives.index, index=representatives))
    near = pairs.loc[pairs["group_together"]]
    left = np.concatenate([frame.index.to_numpy(), near["left_row"].to_numpy()])
    right = np.concatenate([exact.to_numpy(), near["right_row"].to_numpy()])
    links = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(frame), len(frame)))
    component = connected_components(links, directed=False, return_labels=True)[1]
    first_message = frame["message_id"].groupby(component).transform("first")
    return first_message.rename("group_id")


def assign_splits(frame):
    counts = pd.crosstab(frame["group_id"], frame["label"])
    group_sizes = counts.sum(axis=1).to_numpy()
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(len(counts))
    order = shuffled[np.argsort(-group_sizes[shuffled], kind="stable")]

    targets = np.outer(FRACTIONS, counts.sum(axis=0).to_numpy())
    remaining = targets.copy()
    assignments = np.empty(len(counts), dtype=int)
    # Place larger groups first. Choose the smallest change in class balance error.
    for group in order:
        group_counts = counts.iloc[group].to_numpy()
        loss_change = ((group_counts**2 - 2 * remaining * group_counts) / targets).sum(axis=1)
        split = int(loss_change.argmin())
        remaining[split] -= group_counts
        assignments[group] = split

    group_split = pd.Series(np.array(SPLITS)[assignments], index=counts.index)
    return frame["group_id"].map(group_split)


def write_charts(frame, profile):
    sorted_profile = profile.sort_values(["rows", "intent"])
    colors = np.where(sorted_profile["priority"], "#9a3412", "#486581")
    fig, ax = plt.subplots(figsize=(10, 16), layout="constrained")
    ax.barh(sorted_profile["intent"], sorted_profile["rows"], color=colors)
    ax.set(title="BANKING77 training messages by intent", xlabel="Messages")
    ax.tick_params(axis="y", labelsize=7)
    ax.text(0.98, 0.02, "Orange marks priority intents", transform=ax.transAxes,
            ha="right", color="#9a3412", fontsize=9)
    fig.savefig(OUTPUT / "intent_counts.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharey=True)
    for ax, column, label in zip(axes, ("characters", "tokens"), ("Characters", "Regex tokens")):
        ax.hist(frame[column], bins=30, color="#486581")
        median = frame[column].median()
        ax.axvline(median, color="#9a3412", label=f"Median = {median:g}")
        ax.set(xlabel=label, ylabel="Messages")
        ax.legend(frameon=False)
    fig.suptitle("BANKING77 training message lengths")
    fig.savefig(OUTPUT / "message_lengths.png", dpi=145)
    plt.close(fig)


def run():
    frame = load_training()
    normalized = frame["text"].map(normalize)
    pairs = review_pairs(frame, normalized)
    frame["group_id"] = duplicate_groups(frame, normalized, pairs)
    frame["split"] = assign_splits(frame)

    profile = frame.groupby(["label", "intent", "priority"], sort=True).agg(
        rows=("text", "size"),
        median_characters=("characters", "median"),
        median_tokens=("tokens", "median"),
    ).reset_index()
    support = pd.crosstab([frame["label"], frame["intent"], frame["priority"]], frame["split"])
    support = support.reindex(columns=SPLITS, fill_value=0)
    summary = frame.groupby("split").agg(
        rows=("message_id", "size"),
        groups=("group_id", "nunique"),
        intents=("label", "nunique"),
        priority_rows=("priority", "sum"),
        median_characters=("characters", "median"),
        median_tokens=("tokens", "median"),
    ).reindex(SPLITS)
    summary["p95_characters"] = frame.groupby("split")["characters"].quantile(.95).round(1)
    summary["p95_tokens"] = frame.groupby("split")["tokens"].quantile(.95).round(1)

    group_splits = frame.groupby("group_id")["split"].nunique()
    if (
        frame["split"].isna().any()
        or not frame["message_id"].is_unique
        or group_splits.gt(1).any()
        or not support.gt(0).all().all()
    ):
        raise RuntimeError("Split audit failed: missing assignment, group overlap, or missing intent.")

    normalized_duplicates = normalized.duplicated(keep=False)
    sample_labels = (*PRIORITY, 4, 11, 35, 45, 48, 66)
    sample = frame.loc[frame["label"].isin(sample_labels)].groupby("label").sample(
        n=1, random_state=SEED,
    )
    examples = pd.concat([sample, frame.nlargest(4, "characters")]).drop_duplicates("message_id")
    manifest = frame[["message_id", "group_id", "split"]].reset_index()
    stats = {
        "source_revision": REVISION,
        "source_sha256": SHA256,
        "seed": SEED,
        "target_fractions": dict(zip(SPLITS, FRACTIONS)),
        "rows": len(frame),
        "normalized_duplicate_rows": int(normalized_duplicates.sum()),
        "normalized_duplicate_groups": int(normalized[normalized_duplicates].nunique()),
        "normalized_label_conflicts": int(frame.groupby(normalized)["label"].nunique().gt(1).sum()),
        "near_duplicate_threshold": SIMILARITY,
        "reviewed_near_pairs": len(pairs),
        "grouped_near_pairs": int(pairs["group_together"].sum()),
        "multirow_groups": int(frame.groupby("group_id").size().gt(1).sum()),
        "groups_with_conflicting_labels": int(frame.groupby("group_id")["label"].nunique().gt(1).sum()),
        "groups_spanning_splits": int(group_splits.gt(1).sum()),
        "length_quantiles": frame[["characters", "tokens"]].quantile([0, .5, .95, 1]).to_dict(),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT / "split_manifest.csv", index=False, lineterminator="\n")
    profile.to_csv(OUTPUT / "intent_profile.csv", index=False)
    support.to_csv(OUTPUT / "split_support.csv")
    summary.to_csv(OUTPUT / "split_summary.csv")
    pairs.to_csv(OUTPUT / "near_duplicate_review.csv", index=False, float_format="%.8f")
    examples[["message_id", "intent", "characters", "tokens", "text"]].to_csv(
        OUTPUT / "text_examples.csv", index=False,
    )
    stats["split_manifest_sha256"] = hashlib.sha256(
        (OUTPUT / "split_manifest.csv").read_bytes()
    ).hexdigest()
    (OUTPUT / "run.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    write_charts(frame, profile)
    return stats


if __name__ == "__main__":
    run()
    print(f"EDA reports saved to {OUTPUT}")
