"""Prepare the frozen BANKING77 development splits and a separate demo inbox."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import pyarrow.parquet as pq

from eda import OUTPUT, PRIORITY, REVISION, SOURCE, load_training, normalize

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "artifacts/project"
COUNTS = {"fit": 7008, "validation": 1502, "replay": 1493}
TEST_SHA256 = "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341"
TEST_URL = (
    f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REVISION}"
    "/data/test-00000-of-00001.parquet"
)
DEMO = (
    "My card is still in the mail. Can you see where it is?",
    "Someone has my card number and is trying to use it.",
    "There's a cash withdrawal in the app that I never made.",
    "I left my phone on the train and it has my banking app.",
    "I need to change the PIN I use at the ATM.",
    "My monthly rent transfer still says pending.",
    "The restaurant charged my card twice last night.",
    "I can't find my physical card after getting off the bus.",
    "A subscription direct debit appeared that I never agreed to.",
    "The card merchant name is unfamiliar and I did not make this payment.",
    "The ATM kept the card and displayed an error.",
    "Can I add my card to Google Pay on this phone?",
    "I did not get the cash but the amount was taken from my balance.",
    "I need to order a physical card for an upcoming trip.",
    "The phone was stolen and I am worried someone will open my account.",
    "I do not recognize a card purchase listed as a weekend market.",
    "Why does the bank need proof of where my funds came from?",
    "I sent the money yesterday but the recipient cannot see it.",
    "My card was taken from my coat and is still active.",
    "I would like to close my account at the end of the month.",
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def labels_for(path):
    metadata = pq.read_schema(path).metadata
    return json.loads(metadata[b"huggingface"])["info"]["features"]["label"]["names"]


def inputs(frame, path, include_label=False):
    columns = ["message_id", "text"]
    if include_label:
        columns.append("label")
    else:
        columns.insert(0, "event_id")
        frame = frame.assign(event_id=frame["message_id"])
    frame[columns].to_parquet(path, index=False)


def prepare_development(project, manifest):
    run = json.loads((manifest.parent / "run.json").read_text())
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != run["split_manifest_sha256"] or run["source_revision"] != REVISION:
        raise ValueError("The split manifest does not match the audited dataset and revision.")
    original = load_training()
    split = pd.read_csv(manifest)
    frame = split.merge(
        original.reset_index()[["source_row", "message_id", "text", "label"]],
        on=["source_row", "message_id"], validate="one_to_one",
    )
    coverage = frame.groupby("split")["label"].nunique().to_dict()
    if (frame["split"].value_counts().to_dict() != COUNTS
            or set(coverage.values()) != {77}
            or frame.groupby("group_id")["split"].nunique().max() != 1):
        raise ValueError("The development manifest failed the split and group audit.")

    data = project / "data"
    data.mkdir(parents=True, exist_ok=True)
    frame[["message_id", "group_id", "split", "label"]].to_parquet(data / "split_audit.parquet", index=False)
    inputs(frame[frame["split"].eq("fit")], data / "fit.parquet", include_label=True)
    for name in ("validation", "replay"):
        rows = frame[frame["split"].eq(name)]
        inputs(rows, data / f"{name}.parquet")
        rows[["message_id", "label"]].to_parquet(data / f"{name}_truth.parquet", index=False)

    demo = pd.DataFrame({"message_id": [f"demo-{i:03d}" for i in range(len(DEMO))], "text": DEMO})
    if set(demo["text"].map(normalize)) & set(frame["text"].map(normalize)):
        raise ValueError("A demo ticket duplicates a benchmark message.")
    inputs(demo, data / "demo.parquet")
    write_json(project / "dataset.json", {
        "revision": REVISION, "manifest_sha256": digest, "development_counts": COUNTS,
        "intents": labels_for(SOURCE), "priority_labels": list(PRIORITY),
    })


def prepare_test(project, supplied_test):
    policy_path = project / "policy.json"
    if not policy_path.is_file():
        raise ValueError("Freeze the evaluation policy before preparing the official test split.")
    policy = json.loads(policy_path.read_text())
    dataset = json.loads((project / "dataset.json").read_text())
    if policy["manifest_sha256"] != dataset["manifest_sha256"]:
        raise ValueError("The policy and development data belong to different manifests.")
    source = supplied_test or ROOT / "data/banking77/test.parquet"
    if not source.exists():
        if supplied_test:
            raise FileNotFoundError(source)
        source.parent.mkdir(parents=True, exist_ok=True)
        temporary = source.with_suffix(".download")
        try:
            urlretrieve(TEST_URL, temporary)
            temporary.replace(source)
        finally:
            temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != TEST_SHA256:
        raise ValueError("The official test shard does not match the pinned checksum.")
    frame = pd.read_parquet(source)
    if (len(frame) != 3080 or frame.isna().any().any()
            or set(frame["label"]) != set(range(77)) or labels_for(source) != dataset["intents"]):
        raise ValueError("Unexpected official test shard size or label mapping.")
    frame["message_id"] = [f"banking77-test-{i:05d}" for i in range(len(frame))]
    training_text = set(load_training()["text"].map(normalize))
    frame["development_overlap"] = frame["text"].map(normalize).isin(training_text)
    data = project / "data"
    inputs(frame, data / "test.parquet")
    frame[["message_id", "label", "development_overlap"]].to_parquet(data / "test_truth.parquet", index=False)
    write_json(data / "test_source.json", {
        "sha256": digest,
        "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        "rows": len(frame),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--manifest", type=Path, default=OUTPUT / "split_manifest.csv")
    parser.add_argument("--official-test", action="store_true")
    parser.add_argument("--test-source", type=Path)
    args = parser.parse_args()
    if args.official_test:
        prepare_test(args.project, args.test_source)
    else:
        prepare_development(args.project, args.manifest)
