#!/usr/bin/env bash
# Prepare the frozen expanded data, run the model comparison, and benchmark the incumbent locally.
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 MESSAGES_DIR MANIFEST_PARQUET BASELINE_ARTIFACTS FRESH_OUTPUT_DIR" >&2
    exit 2
fi

repo="$(cd "$(dirname "$0")/.." && pwd)"
read_path() { python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1"; }
messages="$(read_path "$1")"
manifest="$(read_path "$2")"
baseline="$(read_path "$3")"
trial="$(read_path "$4")"
if [[ -e "$trial" ]]; then
    echo "Use a fresh output directory." >&2
    exit 2
fi
mkdir -p "$trial"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
export SPARK_LOCAL_HOSTNAME="${SPARK_LOCAL_HOSTNAME:-localhost}"
export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$(command -v python)}"
submit="${SPARK_SUBMIT:-$(dirname "$PYSPARK_PYTHON")/spark-submit}"
prepared="$trial/prepared"
lock="$repo/results/expanded-split-lock.json"
fit_rows="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["splits"]["fit"]["rows"])' "$lock")"
benchmark_rows="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["rows"])' "$lock")"
incumbent="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_version"])' "$baseline/policy.json")"

spark() {
    "$submit" --master 'local[4]' --driver-memory 5g --conf spark.sql.shuffle.partitions=16 \
        --conf spark.driver.bindAddress=127.0.0.1 --conf spark.driver.host=127.0.0.1 \
        --conf spark.driver.extraJavaOptions=-XX:ActiveProcessorCount=6 "$@"
}

spark banking77/spark/audit_expanded_spark.py --messages "$messages" --manifest "$manifest" --output "$prepared" --lock "$lock"

score() {
    local split="$1" version="$2" model="$3"
    spark banking77/spark/spark_job.py score --input "$prepared/$split" --output "$trial/$split/$version" \
        --model "$model" --version "$version" --run-info "$trial/runs/$split-$version"
}

score validation "$incumbent" "$baseline/models/$incumbent"
for version in expanded-unigrams-v1 expanded-bigrams-v1; do
    command=(banking77/spark/spark_job.py fit --input "$prepared/fit" --model "$trial/models/$version" --version "$version"
             --expected-fit-rows "$fit_rows" --run-info "$trial/runs/fit-$version")
    if [[ "$version" == expanded-bigrams-v1 ]]; then command+=(--bigrams); fi
    spark "${command[@]}"
    score validation "$version" "$trial/models/$version"
done

compare() {
    python -m banking77.evaluation.expanded_evaluate "$1" --trial "$trial" --prepared "$prepared" --baseline "$baseline" --lock "$lock"
}
compare validation
selected="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$trial/selection.json")"
score test "$incumbent" "$baseline/models/$incumbent"
score test "$selected" "$trial/models/$selected"
compare test

spark banking77/spark/spark_job.py benchmark --input "$prepared/benchmark" --model "$baseline/models/$incumbent" \
    --version "$incumbent" --multipliers 1 --expected-input-rows "$benchmark_rows" --work "$trial/benchmark-work" \
    --output "$trial/benchmark-results" --run-info "$trial/runs/benchmark"
