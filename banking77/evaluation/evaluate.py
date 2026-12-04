"""Freeze the queue policy and evaluate BANKING77 predictions against held-out labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from banking77.data.prepare_data import write_json
from banking77.paths import PROJECT

POLICIES = ("Security-aware", "Uncertainty only", "Random")
BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.30)
SEEDS = tuple(range(6000, 6030))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_spark_json(path):
    return [json.loads(line) for part in sorted(path.glob("part-*"))
            for line in part.read_text(encoding="utf-8").splitlines() if line]


def new_policy(dataset, model_version):
    return {
        "policy_version": "queue-v1", "model_version": model_version,
        "manifest_sha256": dataset["manifest_sha256"], "priority_labels": dataset["priority_labels"],
        "priority_weight": 0.5, "review_budget": 0.10, "exploration_share": 0.10,
        "budget_curve": list(BUDGETS), "seeds": list(SEEDS),
        "batch": "one static batch per split",
        "eligible": "predicted routine only for all policies",
        "allocation": "floor(total batch rows * budget), capped by eligible rows",
        "exploration": "round half up, uniform draws from eligible unranked events",
        "tie_break": "ascending event ID",
    }


def add_scores(predictions, policy):
    frame = predictions.copy()
    if frame.empty or frame["event_id"].duplicated().any():
        raise ValueError("Scored batch must contain unique event IDs.")
    probabilities = np.stack(frame["probabilities"].to_numpy())
    if (probabilities.shape != (len(frame), 77) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("Each event must have a valid distribution over 77 intents.")
    top = np.argsort(-probabilities, axis=1, kind="stable")[:, :3]
    if not np.array_equal(frame["predicted_label"].to_numpy(), top[:, 0]):
        raise ValueError("Predicted labels do not match the probability vectors.")
    ranked = np.take_along_axis(probabilities, top, axis=1)
    priority = policy["priority_labels"]
    frame["top_labels"] = list(top)
    frame["top_probabilities"] = list(ranked)
    frame["confidence"] = ranked[:, 0]
    frame["margin"] = ranked[:, 0] - ranked[:, 1]
    frame["uncertainty"] = 1 - frame["margin"]
    frame["priority_mass"] = probabilities[:, priority].sum(axis=1)
    weight = policy["priority_weight"]
    frame["security_score"] = weight * frame["priority_mass"] + (1 - weight) * frame["uncertainty"]
    frame["eligible"] = ~frame["predicted_label"].isin(priority)
    return frame


def select_queue(frame, policy, method, budget, seed):
    if method not in POLICIES or not 0 <= budget <= 1:
        raise ValueError("Unknown queue or invalid review budget.")
    eligible = frame.loc[frame["eligible"]].sort_values("event_id")
    limit = min(int(len(frame) * budget), len(eligible))
    rng = np.random.default_rng(seed)

    def sample(rows, count):
        return rows.iloc[rng.choice(len(rows), size=count, replace=False)]

    if method == "Random":
        queue = sample(eligible, limit).assign(queue_reason="Uniform draw")
    else:
        security = method == "Security-aware"
        explore = int(limit * policy["exploration_share"] + 0.5) if security else 0
        score = "security_score" if security else "uncertainty"
        ranked = eligible.sort_values([score, "event_id"], ascending=[False, True], kind="stable")
        ranked = ranked.iloc[:limit - explore].assign(
            queue_reason="Priority alternatives and uncertainty" if security else "Low top-two margin",
        )
        pool = eligible.loc[~eligible["event_id"].isin(ranked["event_id"])]
        random_rows = sample(pool, explore).assign(queue_reason="Exploration draw")
        queue = pd.concat([ranked, random_rows])
    return queue.assign(queue_position=np.arange(1, len(queue) + 1))


def summarize(frame, policy, names):
    truth = frame["label"].to_numpy()
    predicted = frame["predicted_label"].to_numpy()
    top = np.stack(frame["top_labels"])
    errors = truth != predicted
    priority_truth = np.isin(truth, policy["priority_labels"])
    misses = priority_truth & frame["eligible"].to_numpy()
    frame = frame.assign(miss=misses, error=errors)
    matrix = confusion_matrix(truth, predicted, labels=np.arange(77))
    support = matrix.sum(axis=1)
    most_common = sorted(
        ({"actual": names[a], "predicted": names[b], "count": int(matrix[a, b])}
         for a, b in zip(*np.where(matrix > 0)) if a != b),
        key=lambda error: -error["count"],
    )[:15]
    expected_total = int(misses.sum())
    experiment = []
    for budget in sorted(set(policy["budget_curve"] + [policy["review_budget"]])):
        for method in POLICIES:
            seeds = policy["seeds"][:1] if method == "Uncertainty only" else policy["seeds"]
            queues = [select_queue(frame, policy, method, budget, seed) for seed in seeds]
            caught = np.array([queue["miss"].sum() for queue in queues])
            reviews = len(queues[0])
            experiment.append({
                "policy": method, "budget": budget, "reviews": reviews, "available_misses": expected_total,
                "misses_caught": int(caught[0]), "mean_caught": float(caught.mean()),
                "min_caught": int(caught.min()), "max_caught": int(caught.max()),
                "seed_standard_deviation": float(caught.std()),
                "miss_recall": float(caught.mean() / expected_total) if expected_total else None,
                "misses_per_100_reviews": float(100 * caught.mean() / reviews) if reviews else None,
                "mean_intent_errors": float(np.mean([q["error"].sum() for q in queues])),
                "seeds": len(seeds),
            })
    low_margin = []
    for lower, upper in ((0, .10), (.10, .25), (.25, .50), (.50, 1.01)):
        sample = frame.loc[frame["margin"].ge(lower) & frame["margin"].lt(upper)]
        low_margin.append({"lower": lower, "upper": min(1, upper), "rows": len(sample),
                           "error_rate": float(sample["error"].mean()) if len(sample) else None})
    return {
        "rows": len(frame), "eligible_rows": int(frame["eligible"].sum()),
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=np.arange(77), average="macro", zero_division=0),
        "top3_recall": float((top == truth[:, None]).any(axis=1).mean()),
        "priority_true": int(priority_truth.sum()), "security_misses": expected_total,
        "misses_with_priority_top3": int((misses & np.isin(top, policy["priority_labels"]).any(axis=1)).sum()),
        "priority_routing": {
            "priority_to_priority": int((priority_truth & ~misses).sum()),
            "priority_to_routine": expected_total,
            "routine_to_priority": int((~priority_truth & ~frame["eligible"]).sum()),
            "routine_to_routine": int((~priority_truth & frame["eligible"]).sum()),
        },
        "margin_bins": low_margin, "frequent_confusions": most_common,
        "per_intent": [{"intent": name, "support": int(support[i]),
                        "recall": float(matrix[i, i] / support[i]) if support[i] else None}
                       for i, name in enumerate(names)],
        "queue_comparison": experiment,
    }


def evaluate_predictions(project, split, scored_path, output, version=None):
    if split == "test" and output.exists():
        raise ValueError("Official test results already exist. Preserve the frozen evaluation.")
    dataset = read_json(project / "dataset.json")
    policy_path = project / "policy.json"
    policy = read_json(policy_path)
    if policy["manifest_sha256"] != dataset["manifest_sha256"]:
        raise ValueError("Evaluation policy does not match the development manifest.")
    if split == "test":
        freeze = read_json(project / "data/test_source.json")
        if hashlib.sha256(policy_path.read_bytes()).hexdigest() != freeze["policy_sha256"]:
            raise ValueError("The policy changed after the official test split was prepared.")
        if version and version != policy["model_version"]:
            raise ValueError("The official test is reserved for the frozen baseline.")
    model_version = version or policy["model_version"]
    predictions = pd.read_parquet(scored_path)
    truth = pd.read_parquet(project / "data" / f"{split}_truth.parquet")
    if set(predictions["model_version"]) != {model_version}:
        raise ValueError("Scored predictions use an unexpected model version.")
    merged = add_scores(predictions, policy).merge(truth, on="message_id", validate="one_to_one")
    if len(truth) != len(merged) or len(predictions) != len(merged):
        raise ValueError("Scored event IDs and ground truth do not match.")
    summary = {"split": split, "model_version": model_version, "review_budget": policy["review_budget"],
               **summarize(merged, policy, dataset["intents"])}
    if split == "test":
        summary["normalized_development_overlap"] = int(merged["development_overlap"].sum())
        nonoverlap = merged.loc[~merged["development_overlap"]]
        if 0 < len(nonoverlap) < len(merged):
            summary["nonoverlap"] = summarize(nonoverlap, policy, dataset["intents"])
    write_json(output, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Write the evaluation policy once.")
    freeze.add_argument("--version", default="baseline-v1")
    measure = commands.add_parser("measure")
    measure.add_argument("split", choices=("validation", "replay", "test"))
    measure.add_argument("--scored", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        path = args.project / "policy.json"
        if path.exists():
            parser.error("Policy already frozen.")
        write_json(path, new_policy(read_json(args.project / "dataset.json"), args.version))
    else:
        value = evaluate_predictions(
            args.project, args.split, args.scored or args.project / "scored" / args.split,
            args.project / "metrics" / f"{args.split}.json",
        )
        print(f"{value['model_version']} {args.split}: {value['rows']} rows, "
              f"{value['security_misses']} priority misses, macro-F1 {value['macro_f1']:.3f}")
