"""Build release-specific Parquet tables from the DSAN Banking77 message log."""
import argparse
import hashlib
import json
from time import perf_counter

from pyspark.sql import SparkSession, functions as F

HEADER = ["text", "label", "label_text", "source"]
# SHA-256 of the pinned PolyAI intent names in integer ID order, joined with LF.
INTENT_DIGEST = "6403179281fde61a6a68a95a38070ced5482113720e8d37751a0e24f422a767c"


def build(spark, source, output):
    root = spark._jvm.org.apache.hadoop.fs.Path(output)
    fs = root.getFileSystem(spark._jsc.hadoopConfiguration())
    if fs.exists(root):
        raise ValueError("Use a fresh output directory for each run.")
    started = perf_counter()
    raw = (spark.read.option("header", True).option("multiLine", True)
           .option("escape", '"').option("mode", "FAILFAST").csv(source))
    if raw.columns != HEADER:
        raise ValueError(f"Expected {HEADER}, found {raw.columns}")

    invalid = (F.col("label").isNull() | ~F.col("label").rlike(r"^(0|[1-9][0-9]?)$")
               | (F.col("label").cast("int") > 76))
    for name in ("text", "label_text", "source"):
        invalid = invalid | F.col(name).isNull() | F.col(name).rlike(r"^\s*$")
    if raw.where(invalid).limit(1).count():
        raise ValueError("Found a blank field or invalid integer label.")

    facts = raw.withColumn("label", F.col("label").cast("int")).withColumn(
        "characters", F.length("text"))
    names = facts.select("label", "label_text").distinct().orderBy("label").collect()
    digest = hashlib.sha256("\n".join(row.label_text for row in names).encode()).hexdigest()
    if [row.label for row in names] != list(range(77)) or digest != INTENT_DIGEST:
        raise ValueError("The label-to-intent mapping differs from the pinned PolyAI mapping.")

    # One row per input record. Identical text can represent multiple records.
    rows = raw.count()
    path = f"{output}/messages"
    (facts.select("text", "label", "source", "characters")
     .repartition(8, "source").write.partitionBy("source").parquet(path))
    stored = spark.read.parquet(path)
    dim = spark.createDataFrame(names, "label int, label_text string")
    dim.coalesce(1).write.parquet(f"{output}/intents")
    (stored.groupBy("source", "label").agg(
        F.count("*").alias("messages"), F.avg("characters").alias("mean_characters"))
     .coalesce(1).write.parquet(f"{output}/source_intent"))
    cells = spark.read.parquet(f"{output}/source_intent")
    profiles = (stored.groupBy("source").agg(
        F.count("*").alias("messages"), F.countDistinct("text").alias("distinct_texts"),
        F.countDistinct("label").alias("intents"),
        F.percentile_approx("characters", 0.5, 10000).alias("median_characters"))
        .orderBy("source").collect())
    if (sum(row.messages for row in profiles) != rows
            or cells.agg(F.sum("messages")).first()[0] != rows):
        raise ValueError("Parquet row totals differ from the raw CSV.")
    report = {
        "input": source, "spark_version": spark.version, "master": spark.sparkContext.master,
        "application_id": spark.sparkContext.applicationId, "rows": rows,
        "intents": len(names), "source_intent_cells": cells.count(),
        "sources": [row.asDict() for row in profiles],
        "seconds": round(perf_counter() - started, 2),
    }
    spark.createDataFrame([(json.dumps(report),)], ["value"]).coalesce(1).write.text(
        f"{output}/run_info")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    session = SparkSession.builder.appName("BANKING77 expanded OLAP").getOrCreate()
    try:
        build(session, args.input, args.output.rstrip("/"))
    finally:
        session.stop()
