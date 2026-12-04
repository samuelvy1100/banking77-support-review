#!/usr/bin/env bash
# Submit jobs from this checkout to local Spark or a reachable standalone cluster.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
project="${BANKING77_PROJECT_DIR:-$repo/artifacts/project}"
cluster="${BANKING77_CLUSTER_DIR:-$project/cluster}"
mkdir -p "$cluster/events"
cluster="$(cd "$cluster" && pwd)"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
export SPARK_LOCAL_HOSTNAME="${SPARK_LOCAL_HOSTNAME:-localhost}"
export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$(command -v python)}"
spark_submit="${SPARK_SUBMIT:-$(dirname "$PYSPARK_PYTHON")/spark-submit}"

exec "$spark_submit" --master "${SPARK_MASTER:-local[2]}" \
    --driver-memory 1g --executor-memory 1g --executor-cores 1 \
    --conf spark.cores.max=2 --conf spark.sql.shuffle.partitions=8 \
    --conf "spark.driver.host=${BANKING77_DRIVER_HOST:-127.0.0.1}" \
    --conf "spark.driver.bindAddress=${BANKING77_DRIVER_BIND:-127.0.0.1}" \
    --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=file://$cluster/events" \
    --conf spark.driver.extraJavaOptions=-XX:ActiveProcessorCount=4 \
    --conf spark.executor.extraJavaOptions=-XX:ActiveProcessorCount=4 \
    "$repo/banking77/spark/spark_job.py" "$@"
