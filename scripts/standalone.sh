#!/usr/bin/env bash
# Start a Spark standalone master, two workers, and a history server on one host.
set -euo pipefail

python_bin="${PYSPARK_PYTHON:-python}"
spark_home="${SPARK_HOME:-$("$python_bin" -c 'import pathlib, pyspark; print(pathlib.Path(pyspark.__file__).parent)')}"
cluster_dir="${BANKING77_CLUSTER_DIR:-$PWD/artifacts/project/cluster}"
mkdir -p "$cluster_dir"/{events,worker-1,worker-2}
cluster_dir="$(cd "$cluster_dir" && pwd)"
spark_class="$spark_home/bin/spark-class"
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_LOCAL_HOSTNAME=localhost
export SPARK_DAEMON_MEMORY="${SPARK_DAEMON_MEMORY:-512m}"
export SPARK_DAEMON_JAVA_OPTS="${SPARK_DAEMON_JAVA_OPTS:--XX:ActiveProcessorCount=4}"

pids=()
cleanup() {
    if ((${#pids[@]})); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM

"$spark_class" org.apache.spark.deploy.master.Master --host 127.0.0.1 --port 7077 --webui-port 8080 \
    >"$cluster_dir/master.log" 2>&1 &
pids+=("$!")
for worker in 1 2; do
    "$spark_class" org.apache.spark.deploy.worker.Worker --host 127.0.0.1 --cores 1 --memory 1536m \
        --webui-port "$((8080 + worker))" --work-dir "$cluster_dir/worker-$worker" spark://127.0.0.1:7077 \
        >"$cluster_dir/worker-$worker.log" 2>&1 &
    pids+=("$!")
done
SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=file://$cluster_dir/events -Dspark.history.ui.port=18080" \
    "$spark_class" org.apache.spark.deploy.history.HistoryServer >"$cluster_dir/history.log" 2>&1 &
pids+=("$!")
echo "Master UI http://127.0.0.1:8080 and History UI http://127.0.0.1:18080"
wait "${pids[@]}"
