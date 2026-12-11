"""Compare versioned Spark models on the same frozen Banking77 holdouts."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.metrics import f1_score

from banking77.data.prepare_data import write_json
from banking77.evaluation.evaluate import add_scores, read_json, read_spark_json

MODEL_VERSIONS = ("expanded-unigrams-v1", "expanded-bigrams-v1")


def compact_scores(path, version, policy):
    blocks = []
    columns = ["event_id", "message_id", "predicted_label", "probabilities", "model_version"]
    for batch in ds.dataset(path, format="parquet").to_batches(columns=columns, batch_size=8192):
        raw = batch.to_pandas()
        if set(raw["model_version"]) != {version}:
            raise ValueError(f"Unexpected model version in {path}.")
        blocks.append(add_scores(raw, policy)[
            ["event_id", "message_id", "predicted_label", "top_labels", "priority_mass", "uncertainty", "eligible"]
        ])
    if not blocks:
        raise ValueError(f"No scored messages in {path}.")
    return pd.concat(blocks, ignore_index=True)


def queue_indices(frame, policy, method):
    """Apply the original queue ordering once and draw each exploration sample from its remainder."""
    eligible = frame.loc[frame["eligible"]].sort_values("event_id")
    limit = min(int(len(frame) * policy["review_budget"]), len(eligible))
    if method == "Random":
        top = np.empty(0, dtype=np.int64)
        pool, draws = eligible.index.to_numpy(), limit
    else:
        weight = policy["priority_weight"] if method == "Security-aware" else 0
        score = weight * eligible["priority_mass"] + (1 - weight) * eligible["uncertainty"]
        draws = int(limit * policy["exploration_share"] + 0.5) if method == "Security-aware" else 0
        top = eligible.assign(rank_score=score).sort_values(
            ["rank_score", "event_id"], ascending=[False, True]
        ).index.to_numpy()[:limit - draws]
        pool = eligible.index.difference(top, sort=False).to_numpy()
    seeds = policy["seeds"] if draws else policy["seeds"][:1]
    return [np.concatenate((top, np.random.default_rng(seed).choice(pool, draws, replace=False)))
            for seed in seeds]


def assess(frame, policy, method="Security-aware", by_source=True):
    truth = frame["label"].to_numpy()
    predicted = frame["predicted_label"].to_numpy()
    actual_priority = np.isin(truth, policy["priority_labels"])
    eligible = frame["eligible"].to_numpy()
    miss = actual_priority & eligible
    wrong_priority = ~actual_priority & ~eligible
    correct_top3 = (np.stack(frame["top_labels"]) == truth[:, None]).any(axis=1)
    queues = queue_indices(frame, policy, method)

    def metrics(mask):
        support = int(mask.sum())
        intents = np.unique(truth[mask])
        misses = int(miss[mask].sum())
        reviews = np.array([mask[queue].sum() for queue in queues])
        caught = np.array([(mask & miss)[queue].sum() for queue in queues])
        return {
            "rows": support, "groups": int(frame.loc[mask, "group_id"].nunique()),
            "supported_intents": len(intents), "eligible_rows": int((mask & eligible).sum()),
            "accuracy": float(np.mean(truth[mask] == predicted[mask])),
            "macro_f1": f1_score(truth[mask], predicted[mask], labels=intents, average="macro", zero_division=0),
            "top3_recall": float(correct_top3[mask].mean()),
            "priority_misses_before_review": misses, "routine_routed_to_priority": int(wrong_priority[mask].sum()),
            "reviews_mean": float(reviews.mean()), "priority_misses_caught_mean": float(caught.mean()),
            "priority_misses_caught_range": [int(caught.min()), int(caught.max())],
            "priority_miss_recall": float(caught.mean() / misses) if misses else None,
            "priority_misses_caught_per_100_reviews":
                float(100 * caught.mean() / reviews.mean()) if reviews.mean() else None,
            "priority_misses_remaining_per_1000": float(1000 * (misses - caught.mean()) / support),
        }

    result = {"overall": metrics(np.ones(len(frame), dtype=bool))}
    if by_source:
        original = frame["source"].str.startswith("orig_").to_numpy()
        result["by_origin"] = {"original": metrics(original), "synthetic": metrics(~original)}
        result["by_source"] = {source: metrics(frame["source"].eq(source).to_numpy())
                               for source in sorted(frame["source"].unique())}
    return result


def read_frame(path, version, policy, truth, expected):
    scores = compact_scores(path, version, policy)
    if (len(scores) != expected or len(truth) != expected or not scores["event_id"].is_unique
            or not scores["event_id"].equals(scores["message_id"])):
        raise ValueError(f"Scoring event IDs or row count differ from the frozen cohort for {version}.")
    merged = scores.merge(truth, on="message_id", validate="one_to_one")
    if len(merged) != expected:
        raise ValueError("Predictions and ground truth must match one to one.")
    return merged


def model_hash(path):
    digest = sha256()
    files = sorted(file for file in path.rglob("*") if file.is_file() and not file.name.startswith("."))
    if not files:
        raise ValueError(f"Missing Spark model at {path}.")
    for file in files:
        digest.update(str(file.relative_to(path)).encode() + b"\0")
        with file.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def score_key(metrics):
    return (metrics["priority_misses_remaining_per_1000"], -metrics["macro_f1"],
            metrics["routine_routed_to_priority"])


def qualifies(candidate, incumbent):
    return (candidate["priority_misses_remaining_per_1000"] < incumbent["priority_misses_remaining_per_1000"]
            and candidate["macro_f1"] >= incumbent["macro_f1"] - 0.01
            and candidate["routine_routed_to_priority"] <= incumbent["routine_routed_to_priority"])


def validation_variants(frame, policy):
    variants = []
    for weight in (0.0, 0.5, 1.0):
        for exploration in (0.0, policy["exploration_share"]):
            varied = {**policy, "priority_weight": weight, "exploration_share": exploration}
            report = assess(frame, varied, by_source=False)
            variants.append({"policy": varied, "overall": report["overall"]})
    return variants


def run(args):
    trial = args.trial
    phase = args.phase
    freeze_path = trial / "selection.json"
    output = trial / f"{phase}-results.json"
    if output.exists() or (phase == "validation" and freeze_path.exists()):
        raise ValueError("Preserve existing results by using a fresh trial directory.")

    policy = read_json(args.baseline / "policy.json")
    baseline = policy["model_version"]
    release = read_json(args.lock)
    record, = read_spark_json(args.prepared / "run_info")
    manifest = record["manifest_sha256"]
    if manifest != release["manifest_sha256"] or policy["manifest_sha256"] != release["baseline_manifest_sha256"]:
        raise ValueError("Prepared data or baseline policy does not match the expanded split lock.")
    expected = release["splits"][phase]["rows"] - release["splits"][phase]["baseline_fit_group_rows"]
    if record["comparison_rows"][phase] != expected:
        raise ValueError("Prepared cohort size differs from the expanded split lock.")
    truth = pd.read_parquet(args.prepared / f"{phase}_truth")
    frame = read_frame(trial / phase / baseline, baseline, policy, truth, expected)
    incumbent = assess(frame, policy)

    if phase == "validation":
        candidates = []
        for version in MODEL_VERSIONS:
            scored = read_frame(trial / phase / version, version, policy, truth, expected)
            candidate_policy = {**policy, "policy_version": "expanded-queue-v1", "model_version": version,
                                "manifest_sha256": manifest}
            for variant in validation_variants(scored, candidate_policy):
                candidates.append({"version": version, **variant,
                                   "qualifies": qualifies(variant["overall"], incumbent["overall"])})
        candidates.sort(key=lambda row: (not row["qualifies"], *score_key(row["overall"])))
        best = candidates[0]
        selected = {"version": best["version"], "policy": best["policy"],
                    "qualified_on_validation": best["qualifies"], "manifest_sha256": manifest,
                    "incumbent_policy": policy, "incumbent_model_sha256": model_hash(args.baseline / "models" / baseline),
                    "model_sha256": model_hash(trial / "models" / best["version"])}
        report = {"candidates": candidates, "incumbent": incumbent, "selection": selected,
                  "incumbent_policy_variants": validation_variants(frame, policy)}
        write_json(output, report)
        write_json(freeze_path, selected)
    else:
        selected = read_json(freeze_path)
        version = selected["version"]
        if (selected["manifest_sha256"] != manifest or selected["incumbent_policy"] != policy
                or selected["policy"]["model_version"] != version or selected["policy"]["manifest_sha256"] != manifest
                or selected["incumbent_model_sha256"] != model_hash(args.baseline / "models" / baseline)
                or selected["model_sha256"] != model_hash(trial / "models" / version)):
            raise ValueError("Frozen test inputs, models, or incumbent policy have changed.")
        scored = read_frame(trial / phase / version, version, selected["policy"], truth, expected)
        candidate = assess(scored, selected["policy"])
        frozen_policy_comparison = {
            "incumbent_with_candidate_ranking": assess(frame, selected["policy"], by_source=False)["overall"],
            "candidate_with_incumbent_ranking": assess(scored, policy, by_source=False)["overall"],
        }
        queue_baselines = {key: {method: assess(rows, policy, method, by_source=False)["overall"]
                                for method in ("Uncertainty only", "Random")}
                           for key, rows in (("incumbent", frame), ("candidate", scored))}
        report = {"incumbent": incumbent, "candidate": candidate, "selection": selected,
                  "candidate_meets_test_gate": qualifies(candidate["overall"], incumbent["overall"]),
                  "frozen_policy_comparison": frozen_policy_comparison, "queue_baselines": queue_baselines}
        write_json(output, report)
    print(json.dumps({"results": str(output), "candidate": selected["version"],
                      "qualified_on_validation": selected["qualified_on_validation"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "test"))
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("results/expanded-split-lock.json"))
    run(parser.parse_args())
