"""Join the saved manifest to Spark message facts and verify scoring inputs before fitting."""
import argparse
import json

from pyspark.sql import SparkSession, functions as F

from spark_job import SCORE_COLUMNS


def audit(spark, messages, manifest):
    facts = spark.read.parquet(messages).withColumn(
        "message_id", F.sha2(F.concat("source", F.lit("\0"), "text"), 256))
    assignments = spark.read.parquet(manifest)
    keys = ["message_id", "source", "label"]
    # exceptAll checks missing and extra rows, including multiplicity.
    for left, right in ((facts, assignments), (assignments, facts)):
        if left.select(*keys).exceptAll(right.select(*keys)).limit(1).count():
            raise ValueError("Message IDs, sources or labels differ across the two inputs.")
    paired = facts.join(assignments, keys)
    profile = paired.groupBy("split").agg(
        F.count("*").alias("rows"), F.countDistinct("message_id").alias("ids"),
        F.countDistinct("label").alias("intents")).collect()
    if ({r.split for r in profile} != {"fit", "validation", "test"}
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
    return {"spark_version": spark.version, "master": spark.sparkContext.master,
            "application_id": spark.sparkContext.applicationId,
            "splits": {r.split: r.rows for r in profile}, "cross_split_groups": 0,
            "held_out_input_columns": scoring.columns}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    session = SparkSession.builder.appName("BANKING77 frozen split audit").getOrCreate()
    try:
        print(json.dumps(audit(session, args.messages, args.manifest), sort_keys=True), flush=True)
    finally:
        session.stop()
