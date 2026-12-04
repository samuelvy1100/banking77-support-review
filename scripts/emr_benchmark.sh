#!/usr/bin/env bash
# Submit the fixed-model Parquet-layout benchmark to an existing EMR on EC2 cluster.
set -euo pipefail

if (($# < 1 || $# > 2)); then
    echo "Usage: BANKING77_S3_BUCKET=bucket $0 CLUSTER_ID [RUN_ID]" >&2
    exit 2
fi
cluster="$1"
run="${2:-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$cluster" =~ ^j-[A-Za-z0-9]+$ || ! "$run" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Use a valid EMR cluster ID and an alphanumeric run ID." >&2
    exit 2
fi
: "${BANKING77_S3_BUCKET:?Set BANKING77_S3_BUCKET to the authorized project bucket}"
region="${AWS_REGION:-us-east-1}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
project="${BANKING77_PROJECT_DIR:-$repo/artifacts/project}"
model_version="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_version"])' "$project/policy.json")"
model="$project/models/$model_version"
prefix="s3://$BANKING77_S3_BUCKET/banking77/benchmark/$run"
benchmark_input="$project/data/replay.parquet"
destination="benchmark-aws"
remote_input="$prefix/data/replay.parquet"
benchmark_options=()
if [[ -n "${BANKING77_EXPANDED_PREPARED:-}" ]]; then
    benchmark_input="$BANKING77_EXPANDED_PREPARED/benchmark"
    if [[ ! -f "$benchmark_input/_SUCCESS" ]]; then
        echo "Prepare the expanded benchmark Parquet first." >&2
        exit 1
    fi
    destination="benchmark-expanded-aws"
    remote_input="$prefix/data/expanded"
    benchmark_options=(--multipliers 1 --expected-input-rows 1175670)
fi
if [[ ! -d "$model" || ! -e "$benchmark_input" ]]; then
    echo "Prepare replay data and fit the frozen model first." >&2
    exit 1
fi
if [[ -e "$project/metrics/$destination" || -e "$project/spark-runs/$destination" ]]; then
    echo "Archive the previous AWS benchmark before importing another." >&2
    exit 1
fi
aws_run() { aws --region "$region" "$@"; }
state="$(aws_run emr describe-cluster --cluster-id "$cluster" --query 'Cluster.Status.State' --output text)"
case "$state" in
    WAITING|RUNNING) ;;
    *) echo "EMR cluster $cluster is $state. Use a running Spark cluster." >&2; exit 1 ;;
esac
staging="$(mktemp -d "$project/.emr.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
aws_run s3 cp "$repo/banking77/spark/spark_job.py" "$prefix/code/spark_job.py" --only-show-errors
if [[ -d "$benchmark_input" ]]; then
    aws_run s3 cp "$benchmark_input/" "$remote_input/" --recursive --exclude "*.crc" --only-show-errors
else
    aws_run s3 cp "$benchmark_input" "$remote_input" --only-show-errors
fi
aws_run s3 cp "$model/" "$prefix/models/$model_version/" --recursive --exclude "*.crc" --only-show-errors
python - "$prefix" "$model_version" "$staging/steps.json" "$remote_input" ${benchmark_options[@]+"${benchmark_options[@]}"} <<'PY'
import json
import sys

prefix, version, destination, incoming, *options = sys.argv[1:]
step = {
    "Name": "BANKING77 Parquet layout benchmark",
    "ActionOnFailure": "CONTINUE",
    "HadoopJarStep": {
        "Jar": "command-runner.jar",
        "Args": ["spark-submit", "--master", "yarn", "--deploy-mode", "cluster",
                 "--conf", "spark.eventLog.enabled=true", "--conf", "spark.sql.shuffle.partitions=8",
                 f"{prefix}/code/spark_job.py", "benchmark", "--input", incoming,
                 "--model", f"{prefix}/models/{version}", "--version", version, "--work", f"{prefix}/work",
                 "--output", f"{prefix}/measurements", "--run-info", f"{prefix}/run-info", "--repeats", "3", *options],
    },
}
with open(destination, "w") as output:
    json.dump([step], output)
PY
step_id="$(aws_run emr add-steps --cluster-id "$cluster" --steps "file://$staging/steps.json" --query 'StepIds[0]' --output text)"
echo "Submitted $step_id to $cluster in $region. Results prefix $prefix"
if ! aws_run emr wait step-complete --cluster-id "$cluster" --step-id "$step_id"; then
    aws_run emr describe-step --cluster-id "$cluster" --step-id "$step_id" --query 'Step.Status'
    exit 1
fi
aws_run s3 cp "$prefix/measurements/" "$staging/measurement/" --recursive --only-show-errors
aws_run s3 cp "$prefix/run-info/" "$staging/run-info/" --recursive --only-show-errors
mkdir -p "$project/metrics" "$project/spark-runs"
mv "$staging/measurement" "$project/metrics/$destination"
mv "$staging/run-info" "$project/spark-runs/$destination"
echo "Imported the AWS trial data and Spark run metadata into $project."
