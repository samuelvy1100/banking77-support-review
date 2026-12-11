"""Freeze and verify the grouped split for the December 2026 course release."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from itertools import permutations
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet
from sklearn.feature_extraction.text import TfidfVectorizer

from banking77.data.eda import PRIORITY, SEED, SHA256, SIMILARITY, normalize
from banking77.data.prepare_data import TEST_SHA256

COURSE_SHA = "50f59ede7c419ccf81d5782c283b85d3ae3945d76335eb798f0530ff5b5c7732"
BASE_SPLIT_SHA = "1c70be4901e68c633c6dd68ad797a213f0714279a3ec58766158392ad93c7402"
SPLITS = ("fit", "validation", "test")
FRACTIONS = np.array([.8, .1, .1])
PREFIX = re.compile(
    r"^(?:hi there,|hi,|hello,|sorry,|hey,|quick question:|could you tell me:|"
    r"just wondering,|can someone explain this\?|i was hoping you could help —|"
    r"not sure what is going on —)\s*", re.I)
SENTENCE = re.compile(r"(?<=[?!.])\s+")
MANIFEST = "manifest.parquet"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_core(text):
    return normalize(SENTENCE.split(PREFIX.sub("", text), maxsplit=1)[0])


def core_index(cores):
    index = defaultdict(list)
    for core in sorted(cores):
        tokens = core.split()
        index[tokens[0]].append((tokens, core))
    return index


def find_cores(index, wording):
    tokens = wording.split()
    hits = set()
    for i, word in enumerate(tokens):
        for pattern, core in index.get(word, ()):
            if tokens[i:i + len(pattern)] == pattern:
                hits.add(core)
    return hits


def load_references(directory, manifest):
    base = pd.read_csv(manifest)
    train = pd.read_parquet(directory / "train.parquet").join(base.set_index("source_row"))
    test = pd.read_parquet(directory / "test.parquet").assign(split="test", group_id=None)
    train["source"], test["source"] = "orig_train", "orig_test"
    ref = pd.concat([train, test], ignore_index=True)
    ref["anchor"] = ref.text.map(normalize)
    return ref


def connect_wordings(ref, cores):
    # Include the 14 official rows absent from the course CSV as reference nodes.
    words = sorted(set(ref.anchor) | set(cores))
    graph = DisjointSet(words)
    for _, family in ref.dropna(subset=["group_id"]).groupby("group_id"):
        for word in family.anchor:
            graph.merge(family.anchor.iloc[0], word)
    originals = core_index({w for w in ref.anchor if len(w.split()) >= 5})
    contained = []
    for core in sorted(cores):
        for original in sorted(find_cores(originals, core) - {core}):
            graph.merge(core, original)
            contained.append((original, core))
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(words)
    near = []
    for start in range(0, len(words), 192):
        scores = (vectors[start:start + 192] @ vectors.T).tocoo()
        left = start + scores.row
        keep = (left < scores.col) & (scores.data >= SIMILARITY)
        for a, b, similarity in zip(left[keep], scores.col[keep], scores.data[keep]):
            graph.merge(words[a], words[b])
            near.append((words[a], words[b], similarity))
    return (graph, pd.DataFrame(near, columns=["wording_a", "wording_b", "cosine"]),
            pd.DataFrame(contained, columns=["original_wording", "synthetic_core"]))


def index_release(data, ref, cores, graph):
    index = core_index(cores)
    original = {(r.source, r.text, r.label): r for r in ref.itertuples()}
    full_text = {}
    records = []
    with data.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            text, source, label = r["text"], r["source"], int(r["label"])
            wording = normalize(text)
            hits = find_cores(index, wording)
            if source.startswith("orig_"):
                parent = original[source, text, label]
                anchor, baseline = parent.anchor, parent.split
            else:
                if len(hits) != 1:
                    raise ValueError(f"Unresolved synthetic request in {source}: {sorted(hits)}")
                anchor, baseline = next(iter(hits)), None
            for hit in hits:
                graph.merge(anchor, hit)
            norm_id = key(wording)
            graph.merge(anchor, full_text.setdefault(norm_id, anchor))
            records.append((key(source + "\0" + text), norm_id, source, label, anchor, baseline))
    return pd.DataFrame(records, columns=[
        "message_id", "normalized_id", "source", "label", "anchor", "baseline_split"])


def assign_groups(rows, ref, groups):
    rows["group_id"] = rows.anchor.map(groups)
    # Official test wins a collision with historical fit. Retain an exposure flag.
    refs = ref.assign(group_id=ref.anchor.map(groups))
    test = set(refs.loc[refs.split == "test", "group_id"])
    fit = set(refs.loc[refs.split == "fit", "group_id"])
    validation = set(refs.loc[refs.split == "validation", "group_id"])
    rows["baseline_fit_group"] = rows.group_id.isin(fit)
    counts = pd.crosstab(rows.group_id, rows.label)
    goals = FRACTIONS[:, None] * counts.sum().to_numpy()
    total_goals = goals.sum(axis=1)
    by_label = np.zeros_like(goals)
    total = np.zeros(3)
    result = {}
    pending = []
    for group, vector in zip(counts.index, counts.to_numpy()):
        if group in test:
            split = 2
        elif group in fit:
            split = 0
        elif group in validation:
            split = 1
        else:
            pending.append((group, vector))
            continue
        by_label[split] += vector
        total[split] += vector.sum()
        result[group] = SPLITS[split]
    # Three distinct request cores per priority intent allow one in each split.
    # Honor inherited assignments; among feasible permutations favor the target sizes.
    synthetic = rows.loc[rows.baseline_split.isna()]
    for label in PRIORITY:
        families = sorted(synthetic.loc[synthetic.label == label, "group_id"].unique())
        if len(families) != 3:
            raise ValueError(f"Priority intent {label} requires three independent families.")
        options = []
        for order in permutations(range(3)):
            if any(g in result and result[g] != SPLITS[i] for g, i in zip(families, order)):
                continue
            proposed = total.copy()
            for g, i in zip(families, order):
                if g not in result:
                    proposed[i] += counts.loc[g].sum()
            options.append((float(((proposed-total_goals)**2 / total_goals).sum()), order))
        if not options:
            raise ValueError(f"Historical group constraints block priority intent {label}.")
        for g, i in zip(families, min(options)[1]):
            if g not in result:
                vector = counts.loc[g].to_numpy()
                total[i] += vector.sum()
                by_label[i] += vector
                result[g] = SPLITS[i]
    pending = [(g, v) for g, v in pending if g not in result]
    # Largest families first. Weight overall row balance while also balancing intents.
    pending.sort(key=lambda item: (-item[1].sum(), key(f"{SEED}/{item[0]}")))
    for group, vector in pending:
        n = vector.sum()
        cost = (vector * (2 * (by_label - goals) + vector) / goals).sum(axis=1)
        cost += 40 * n * (2 * (total - total_goals) + n) / total_goals
        split = int(cost.argmin())
        by_label[split] += vector
        total[split] += n
        result[group] = SPLITS[split]
    rows["split"] = rows.group_id.map(result)
    return rows


def audit(rows):
    if (len(rows) != 1175670 or not rows.message_id.is_unique
            or rows.drop(columns="baseline_split").isna().any().any()):
        raise ValueError("Incomplete manifest or duplicate event keys.")
    if set(rows.split) != set(SPLITS):
        raise ValueError("Unexpected split names.")
    for column in ("normalized_id", "anchor", "group_id"):
        if rows.groupby(column).split.nunique().max() != 1:
            raise ValueError(f"Cross-split {column}.")
    official = rows.loc[rows.source == "orig_test"]
    if len(official) != 3076 or not official.split.eq("test").all():
        raise ValueError("Official course test rows left the test split.")
    if (rows.groupby("split").label.nunique() != 77).any():
        raise ValueError("An intent is missing from a split.")
    synthetic = rows.loc[rows.baseline_split.isna()]
    for name in SPLITS:
        if not set(PRIORITY) <= set(synthetic.loc[synthetic.split == name, "label"]):
            raise ValueError(f"Missing a synthetic priority intent in {name}.")
    shares = rows.split.value_counts(normalize=True).reindex(SPLITS)
    if np.max(np.abs(shares.to_numpy() - FRACTIONS)) > .01:
        raise ValueError("Achieved shares deviate by more than one percentage point.")


def freeze(args, dest):
    directory = args.data
    data = directory / "banking77_expanded.csv"
    for path, expected in [(data, COURSE_SHA), (directory / "train.parquet", SHA256),
                           (directory / "test.parquet", TEST_SHA256), (args.baseline, BASE_SPLIT_SHA)]:
        if checksum(path) != expected:
            raise ValueError(f"Input revision mismatch: {path}")
    ref = load_references(directory, args.baseline)
    with data.open(encoding="utf-8", newline="") as stream:
        cores = {canonical_core(r["text"]) for r in csv.DictReader(stream)
                 if r["source"] == "synthetic_v3"}
    if len(cores) != 231:
        raise ValueError("Unexpected request inventory in the pinned release.")
    graph, near, contained = connect_wordings(ref, cores)
    rows = index_release(data, ref, cores, graph)
    groups = {word: key(min(component)) for component in graph.subsets() for word in component}
    rows = assign_groups(rows, ref, groups)
    audit(rows)
    rows.to_parquet(dest / MANIFEST, index=False, compression="zstd")
    saved = pd.read_parquet(dest / MANIFEST)
    audit(saved)
    pd.testing.assert_frame_equal(rows, saved)
    contained.to_csv(dest / "contained_pairs.csv", index=False)
    near.to_csv(dest / "near_pairs.csv", index=False)
    cells = saved.groupby(["split", "source", "label"]).size().rename("messages")
    cells.to_csv(dest / "support.csv")
    synth = saved.loc[saved.baseline_split.isna()]
    repeated = saved.groupby("normalized_id").size()
    summary = {
        "course_sha256": COURSE_SHA, "baseline_manifest_sha256": BASE_SPLIT_SHA,
        "train_shard_sha256": SHA256, "test_shard_sha256": TEST_SHA256,
        "manifest_sha256": checksum(dest / MANIFEST), "seed": SEED,
        "target_fractions": dict(zip(SPLITS, FRACTIONS)), "cosine_threshold": SIMILARITY,
        "contained_pairs": len(contained), "mixed_label_groups": int((saved.groupby("group_id").label.nunique() > 1).sum()),
        "evidence_sha256": {file: checksum(dest / file) for file in ("near_pairs.csv", "contained_pairs.csv", "support.csv")},
        "rows": len(saved), "groups": saved.group_id.nunique(), "near_pairs": len(near),
        "repeated_normalized_texts": int((repeated > 1).sum()),
        "rows_in_normalized_repeats": int(repeated[repeated > 1].sum()),
        "cross_split_groups": 0, "cross_split_normalized_texts": 0, "cross_split_cores": 0,
        "splits": {},
    }
    for split in SPLITS:
        part = saved.loc[saved.split == split]
        sy = synth.loc[synth.split == split]
        summary["splits"][split] = {
            "rows": len(part), "groups": part.group_id.nunique(), "intents": part.label.nunique(),
            "synthetic_rows": len(sy), "synthetic_cores": sy.anchor.nunique(),
            "synthetic_intents": sy.label.nunique(), "synthetic_priority_rows": int(sy.label.isin(PRIORITY).sum()), "original_rows": len(part)-len(sy),
            "baseline_fit_group_rows": int(part.baseline_fit_group.sum()),
            "sources": part.source.value_counts().sort_index().to_dict(),
        }
    (dest / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")


def verify(output, lock):
    expected = json.loads(lock.read_text())
    if checksum(output / MANIFEST) != expected["manifest_sha256"]:
        raise ValueError("Manifest differs from the frozen checksum.")
    for name, digest in expected["evidence_sha256"].items():
        if checksum(output / name) != digest:
            raise ValueError(f"Changed audit evidence: {name}")
    rows = pd.read_parquet(output / MANIFEST)
    audit(rows)
    if expected != json.loads((output / "audit.json").read_text()):
        raise ValueError("Run summary differs from the release lock.")
    print(f"Verified {len(rows):,} manifest rows and all split invariants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "verify"])
    parser.add_argument("--data", type=Path, default=Path("data/banking77"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/eda/split_manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/expanded/split-v1"))
    parser.add_argument("--lock", type=Path, default=Path("results/expanded-split-lock.json"))
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.output, args.lock)
        return
    if args.output.exists():
        parser.error("Choose a fresh output path. The frozen split already exists.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "release"
        staged.mkdir()
        freeze(args, staged)
        if args.lock.is_file():
            verify(staged, args.lock)
        staged.rename(args.output)


if __name__ == "__main__":
    main()
