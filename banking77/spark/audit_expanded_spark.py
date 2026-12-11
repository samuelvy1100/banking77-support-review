"""Join the saved manifest to Spark message facts and verify scoring inputs before fitting."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from banking77.spark.spark_job import SCORE_COLUMNS, exists, write_json


def audit(spark, messages, manifest, output=None, lock=None):
    if output:
        if exists(spark, output):
            raise ValueError("Use a fresh output path for prepared expanded inputs.")
        with Path(manifest).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != lock["manifest_sha256"]:
            raise ValueError("Expanded manifest differs from the frozen checksum.")
    facts = spark.read.parquet(messages).withColumn(
        "message_id", F.sha2(F.concat("source", F.lit("\0"), "text"), 256))
    assignments = spark.read.parquet(manifest)
    keys = ["message_id", "source", "label"]
    # exceptAll checks missing and extra rows, including multiplicity.
    for left, right in ((facts, assignments), (assignments, facts)):
        if left.select(*keys).exceptAll(right.select(*keys)).limit(1).count():
            raise ValueError("Message IDs, sources or labels differ across the two inputs.")
    paired = facts.join(assignments, keys).persist()
    profile = paired.groupBy("split").agg(
        F.count("*").alias("rows"), F.countDistinct("message_id").alias("ids"),
        F.countDistinct("label").alias("intents")).collect()
    counts = {r.split: r.rows for r in profile}
    if (set(counts) != {"fit", "validation", "test"}
            or sum(r.rows for r in profile) != 1175670
            or any(r.ids != r.rows or r.intents != 77 for r in profile)):
        raise ValueError("Joined split sizes, unique message IDs or intent coverage failed.")
    crossed = assignments.groupBy("group_id").agg(F.countDistinct("split").alias("splits"))
    if crossed.filter(F.col("splits") != 1).limit(1).count():
        raise ValueError("A message group spans splits.")
    # Use the same strict schema as the project's scorer in spark_job.py.
    scoring = paired.filter(F.col("split") != "fit").select(
        F.col("message_id").alias("event_id"), "message_id", "text")
    if tuple(scoring.columns) != SCORE_COLUMNS:
        raise ValueError("Unexpected score input schema.")
    result = {"spark_version": spark.version, "master": spark.sparkContext.master,
            "application_id": spark.sparkContext.applicationId,
            "splits": counts, "cross_split_groups": 0,
            "held_out_input_columns": scoring.columns}
    if output:
        expected = {split: values["rows"] for split, values in lock["splits"].items()}
        if counts != expected:
            raise ValueError("Prepared split counts differ from the release lock.")
        paired.where(F.col("split") == "fit").select("message_id", "text", "label").write.parquet(f"{output}/fit")
        result["comparison_rows"] = {}
        for split in ("validation", "test"):
            cohort = paired.where((F.col("split") == split) & ~F.col("baseline_fit_group"))
            cohort.select(F.col("message_id").alias("event_id"), "message_id", "text").write.parquet(
                f"{output}/{split}"
            )
            cohort.select("message_id", "label", "source", "group_id").write.parquet(f"{output}/{split}_truth")
            rows = spark.read.parquet(f"{output}/{split}").count()
            if rows != counts[split] - lock["splits"][split]["baseline_fit_group_rows"]:
                raise ValueError(f"Unexpected comparison rows in {split}.")
            result["comparison_rows"][split] = rows
        paired.select(F.col("message_id").alias("event_id"), "message_id", "text").write.parquet(f"{output}/benchmark")
        result["manifest_sha256"] = digest
        write_json(spark, f"{output}/run_info", [result])
    paired.unpersist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", help="Fresh path for model inputs and label-free benchmark Parquet.")
    parser.add_argument("--lock", type=Path, default=Path("results/expanded-split-lock.json"))
    args = parser.parse_args()
    session = SparkSession.builder.appName("BANKING77 frozen split audit").getOrCreate()
    try:
        lock = json.loads(args.lock.read_text()) if args.output else None
        print(json.dumps(audit(session, args.messages, args.manifest, args.output, lock), sort_keys=True), flush=True)
    finally:
        session.stop()
