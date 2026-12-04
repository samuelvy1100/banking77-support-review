"""Spark entry point for BANKING77 audit, model fitting, scoring, and layout benchmarks."""
import argparse
import json
from time import perf_counter

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import CountVectorizer, IDF, NGram, RegexTokenizer, SQLTransformer
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

COUNTS = {"fit": 7008, "validation": 1502, "replay": 1493}
SCORE_COLUMNS = ("event_id", "message_id", "text")


def location(spark, path):
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    return jpath.getFileSystem(spark._jsc.hadoopConfiguration()), jpath


def exists(spark, path):
    fs, jpath = location(spark, path)
    return fs.exists(jpath)


def write_json(spark, path, rows):
    payload = [json.dumps(row) for row in rows]
    spark.createDataFrame([(value,) for value in payload], ["value"]).coalesce(1).write.text(path)


def audit(spark, args):
    source = spark.read.parquet(args.input)
    profile = source.groupBy("split").agg(
        F.count("*").alias("rows"), F.countDistinct("label").alias("intents"),
        F.countDistinct("message_id").alias("unique_ids"),
    )
    actual = {row.split: row.rows for row in profile.collect()
              if row.intents == 77 and row.unique_ids == row.rows}
    overlap = source.groupBy("group_id").agg(F.countDistinct("split").alias("splits"))
    if (actual != COUNTS or profile.count() != len(COUNTS)
            or source.select("message_id").distinct().count() != sum(COUNTS.values())
            or overlap.filter(F.col("splits") > 1).count()):
        raise ValueError("Spark split audit failed.")
    profile.orderBy("split").write.parquet(args.output)
    return {"rows": sum(actual.values()), "counts": actual, "cross_split_groups": 0}


def fit(spark, args):
    if exists(spark, args.model):
        raise ValueError("The model path already exists. Give each fitted model its own version.")
    training = spark.read.parquet(args.input).select("message_id", "text", "label")
    if args.corrections:
        additions = spark.read.parquet(args.corrections).select("message_id", "text", "label")
        training = training.unionByName(additions)
    checks = training.agg(
        F.count("*").alias("rows"), F.countDistinct("message_id").alias("ids"),
        F.countDistinct("label").alias("classes"), F.min("label").alias("first_label"),
        F.max("label").alias("last_label"),
        F.sum(F.when(F.col("text").isNull() | (F.length(F.trim("text")) == 0)
                     | F.col("label").isNull(), 1).otherwise(0)).alias("invalid"),
    ).first()
    if (checks.rows != checks.ids or checks.invalid or checks.classes != 77
            or checks.first_label != 0 or checks.last_label != 76):
        raise ValueError("Training requires unique IDs, nonblank text, and all 77 intent IDs.")
    expected = args.expected_fit_rows
    if (not args.corrections and checks.rows != expected) or checks.rows < expected:
        raise ValueError("Training row count does not match the frozen fit split.")

    stages = [RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"[^\p{L}\p{N}]+")]
    term_column = "tokens"
    if args.bigrams:
        stages.extend([
            NGram(n=2, inputCol="tokens", outputCol="bigrams"),
            SQLTransformer(statement="SELECT *, concat(tokens, bigrams) AS terms FROM __THIS__"),
        ])
        term_column = "terms"
    stages.extend([
        CountVectorizer(inputCol=term_column, outputCol="term_counts", vocabSize=20000, minDF=2.0),
        IDF(inputCol="term_counts", outputCol="features"),
        LogisticRegression(family="multinomial", maxIter=40, regParam=0.05),
    ])
    model = Pipeline(stages=stages).fit(training)
    model.save(args.model)
    return {"rows": checks.rows, "model": args.model, "model_version": args.version,
            "bigrams": args.bigrams}


def transform(model, incoming, version):
    return model.transform(incoming.select(*SCORE_COLUMNS)).select(
        *SCORE_COLUMNS, F.col("prediction").cast("int").alias("predicted_label"),
        vector_to_array("probability").alias("probabilities"),
        F.lit(version).alias("model_version"),
    )


def validate_scored(incoming, scored, version):
    checks = scored.agg(
        F.count("*").alias("rows"), F.countDistinct("event_id").alias("events"),
        F.sum(F.when(
            F.col("model_version").isNull() | (F.col("model_version") != version)
            | F.col("predicted_label").isNull() | F.col("probabilities").isNull()
            | (F.size("probabilities") != 77), 1,
        ).otherwise(0)).alias("invalid"),
    ).first()
    expected = incoming.select(*SCORE_COLUMNS)
    if (checks.rows == 0 or checks.events != checks.rows or checks.invalid
            or expected.count() != checks.rows
            or expected.exceptAll(scored.select(*SCORE_COLUMNS)).limit(1).count()):
        raise ValueError("Scoring output does not match the input events and model version.")
    return checks.rows


def score(spark, args):
    incoming = spark.read.parquet(args.input)
    if set(incoming.columns) != set(SCORE_COLUMNS):
        raise ValueError(f"Scoring accepts the label-free columns {SCORE_COLUMNS}.")
    reused = exists(spark, f"{args.output}/_SUCCESS")
    if not reused:
        model = PipelineModel.load(args.model)
        transform(model, incoming, args.version).write.parquet(args.output)
    rows = validate_scored(incoming, spark.read.parquet(args.output), args.version)
    return {"rows": rows, "output": args.output, "model_version": args.version, "reused": reused}


def parquet_stats(spark, path):
    fs, jpath = location(spark, path)
    files = [status.getLen() for status in fs.listStatus(jpath)
             if status.isFile() and status.getPath().getName().endswith(".parquet")]
    return {"files": len(files), "input_bytes": sum(files)}


def benchmark(spark, args):
    if args.repeats < 2:
        raise ValueError("Use at least two timed runs for each layout.")
    if exists(spark, args.output) or exists(spark, args.work):
        raise ValueError("Choose fresh benchmark work and output paths.")
    replay = spark.read.parquet(args.input)
    base_rows = replay.count()
    expected = args.expected_input_rows
    if base_rows != expected or set(replay.columns) != set(SCORE_COLUMNS):
        raise ValueError(f"The benchmark needs all {expected:,} expected scoring rows.")
    model = PipelineModel.load(args.model)
    measurements = []
    for multiple in args.multipliers:
        expanded = replay
        if multiple != 1:
            expanded = replay.crossJoin(spark.range(multiple).withColumnRenamed("id", "copy")).select(
                F.concat_ws("-", "event_id", F.col("copy")).alias("event_id"), "message_id", "text",
            )
        layouts = {}
        for files in (2, 16):
            input_path = f"{args.work}/input-{multiple}x-{files}-files"
            expanded.repartition(files, "event_id").write.parquet(input_path)
            layouts[files] = (input_path, parquet_stats(spark, input_path))
        for trial in range(1, args.repeats + 1):
            order = (2, 16) if trial % 2 else (16, 2)
            for files in order:
                input_path, size = layouts[files]
                output = f"{args.work}/scored-{multiple}x-{files}-files-{trial}"
                began = perf_counter()
                incoming = spark.read.parquet(input_path)
                transform(model, incoming, args.version).write.parquet(output)
                elapsed = perf_counter() - began
                rows = validate_scored(incoming, spark.read.parquet(output), args.version)
                measurements.append({
                    "multiple": multiple, "layout_files_target": files, "trial": trial,
                    "rows": rows, **size, "seconds": round(elapsed, 4),
                    "rows_per_second": round(rows / elapsed, 1),
                })
    retry_input = f"{args.work}/input-{args.multipliers[0]}x-2-files"
    retry_output = f"{args.work}/scored-{args.multipliers[0]}x-2-files-1"
    retry = score(spark, argparse.Namespace(input=retry_input, output=retry_output,
                                           model=args.model, version=args.version))
    if not retry["reused"]:
        raise RuntimeError("Retry did not reuse the completed output.")
    write_json(spark, args.output, measurements)
    return {"measurements": len(measurements), "input_rows": base_rows, "retry_rows": retry["rows"],
            "retry_reused": retry["reused"], "output": args.output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("audit", audit), ("fit", fit), ("score", score), ("benchmark", benchmark)):
        sub = commands.add_parser(name)
        sub.add_argument("--input", required=True)
        sub.add_argument("--run-info", required=True, help="New directory for JSONL run metadata.")
        if name != "audit":
            sub.add_argument("--model", required=True)
            sub.add_argument("--version", required=True)
        if name != "fit":
            sub.add_argument("--output", required=True)
        if name == "fit":
            sub.add_argument("--corrections")
            sub.add_argument("--expected-fit-rows", type=int, default=COUNTS["fit"])
            sub.add_argument("--bigrams", action="store_true")
        if name == "benchmark":
            sub.add_argument("--work", required=True)
            sub.add_argument("--repeats", type=int, default=3)
            sub.add_argument("--multipliers", type=int, choices=(1, 10, 100), nargs="+", default=[1, 10, 100])
            sub.add_argument("--expected-input-rows", type=int, default=COUNTS["replay"])
        sub.set_defaults(function=function)

    args = parser.parse_args()
    spark = SparkSession.builder.appName(f"BANKING77 {args.command}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        started = perf_counter()
        result = args.function(spark, args)
        context = spark.sparkContext
        detail = {
            "operation": args.command, "spark_version": spark.version, "master": context.master,
            "application_id": context.applicationId, "seconds": round(perf_counter() - started, 4),
            **result,
        }
        write_json(spark, args.run_info, [detail])
        print(json.dumps(detail), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
