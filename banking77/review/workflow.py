"""Run a demo replay or a candidate retraining job using Prefect and Spark."""
import argparse
from hashlib import file_digest
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from banking77.evaluation.evaluate import add_scores, read_json, read_spark_json, select_queue
from banking77.paths import PROJECT, ROOT
from banking77.review.review_store import ReviewStore


def project_path():
    return Path(os.environ.get("BANKING77_PROJECT_DIR", PROJECT)).expanduser().resolve()


def store_for(project):
    return ReviewStore(project / "review.sqlite3")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def create_job(project, kind, actor, retry_of=None):
    store = store_for(project)
    params = {}
    if retry_of is not None:
        failed = store.job(retry_of)
        if kind != "replay" or failed["kind"] != kind or failed["status"] != "failed":
            raise ValueError("Only a failed demo replay can be retried.")
        params["retry_of"] = retry_of
    params["policy_sha256"] = digest(project / "policy.json")
    if kind == "retrain":
        # One latest approved decision per demo message, including across replay batches.
        approved = {row["message_id"]: row for row in store.approved()}
        if not approved:
            raise ValueError("Approve a demo correction before training a candidate.")
        for batch_id in sorted({row["batch_id"] for row in approved.values()}):
            incoming = project / "runs" / batch_id / "incoming.parquet"
            artifacts = store.batch_snapshot(batch_id)
            if artifacts is not None and digest(incoming) != artifacts["incoming_sha256"]:
                raise ValueError(f"Reviewed inputs for batch {batch_id} have changed.")
            tickets = pd.read_parquet(incoming, columns=["message_id", "event_id", "text"]).set_index("event_id")
            for row in approved.values():
                if row["batch_id"] == batch_id:
                    ticket = tickets.loc[row["event_id"]]
                    if ticket["message_id"] != row["message_id"] or not row["message_id"].startswith("demo-"):
                        raise ValueError("The approved correction does not match a recorded demo input.")
                    row["text"] = ticket["text"]
        params["corrections"] = sorted(approved.values(), key=lambda row: row["message_id"])
        params["input_hashes"] = {name: digest(project / name) for name in (
            "dataset.json", "data/fit.parquet", "data/validation.parquet", "data/validation_truth.parquet",
            "metrics/validation.json",
        )}
    else:
        params["demo_sha256"] = digest(project / "data/demo.parquet")
    return store.create_job(kind, actor, params)


def worker_env(project):
    env = os.environ.copy()
    env["BANKING77_PROJECT_DIR"] = str(project)
    env.setdefault("PYSPARK_PYTHON", sys.executable)
    env["PYSPARK_PYTHON"] = shutil.which(env["PYSPARK_PYTHON"]) or env["PYSPARK_PYTHON"]
    env.setdefault("MPLCONFIGDIR", str(project / "mpl"))
    env.setdefault("PREFECT_HOME", str(project / "prefect"))
    env.setdefault("PREFECT_SERVER_ALLOW_EPHEMERAL_MODE", "true")
    env.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    return env


def check_runtime(project):
    env = worker_env(project)
    missing = [name for name in ("prefect", "pyspark") if find_spec(name) is None]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} missing from {sys.executable}. Run "
            "`python -m pip install -e '.[project]'` in that environment and restart Streamlit."
        )
    try:
        subprocess.run([sys.executable, "-c", "import prefect, pyspark"], env=env,
                       capture_output=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f"Prefect or PySpark could not load in {sys.executable}. Check the project dependencies."
        ) from error
    submit = env.get("SPARK_SUBMIT", str(Path(env["PYSPARK_PYTHON"]).with_name("spark-submit")))
    if not shutil.which(submit):
        raise ValueError(f"Spark submit is unavailable at {submit}. Check SPARK_SUBMIT or the Python environment.")
    java_home = env.get("JAVA_HOME")
    java = str(Path(java_home) / "bin/java") if java_home else "java"
    try:
        subprocess.run([java, "-version"], env=env, capture_output=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Spark needs a working JDK 17. Set JAVA_HOME and restart Streamlit.") from error


def launch(project, kind, actor, retry_of=None):
    check_runtime(project)
    job_id = create_job(project, kind, actor, retry_of)
    log_dir = project / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / f"{job_id}.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-m", "banking77.review.workflow", "--project", str(project), "run", job_id],
                cwd=ROOT, env=worker_env(project), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
    except OSError as error:
        store_for(project).fail(job_id, error)
        raise
    return job_id


def spark_step(project, run_dir, name, operation, *arguments):
    info = run_dir / f"{name}-spark"
    try:
        subprocess.run(
            [str(ROOT / "scripts/submit.sh"), operation, *map(str, arguments), "--run-info", str(info)],
            cwd=ROOT, env=worker_env(project), check=True, timeout=900,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Spark {operation} exited with status {error.returncode}. See the run log.") from error
    return read_spark_json(info)[0]


def run_job(project, job_id):
    for name, value in worker_env(project).items():
        os.environ.setdefault(name, value)
    store = store_for(project)
    store.start(job_id)
    try:
        from prefect import flow, task
        from prefect.runtime import flow_run

        job = store.job(job_id)
        params = json.loads(job["params"])
        policy_path = project / "policy.json"
        if digest(policy_path) != params["policy_sha256"]:
            raise ValueError("The policy changed after this job was queued. Start a fresh run.")
        policy = read_json(policy_path)
        if policy["manifest_sha256"] != read_json(project / "dataset.json")["manifest_sha256"]:
            raise ValueError("The scoring policy and dataset manifest refer to different releases.")

        @task(name="Prepare label-free demo replay")
        def ingest(run, batch_id):
            source_path = project / "data/demo.parquet"
            if digest(source_path) != params["demo_sha256"]:
                raise ValueError("The demo inbox changed after this replay was queued.")
            source = pd.read_parquet(source_path)
            if source["message_id"].duplicated().any() or not source["message_id"].str.startswith("demo-").all():
                raise ValueError("The demo inbox must contain unique demo tickets.")
            source["event_id"] = batch_id + "-" + source["message_id"]
            path = run / "incoming.parquet"
            source.to_parquet(path, index=False)
            return path

        @task(name="Submit Spark application")
        def submit(run, name, operation, *arguments):
            return spark_step(project, run, name, operation, *arguments)

        @flow(name="BANKING77 ingest and score")
        def replay():
            store.attach_prefect(job_id, flow_run.id)
            version = policy["model_version"]
            run = project / "runs" / job_id
            run.mkdir(parents=True)
            incoming = ingest(run, job_id)
            output = run / "predictions"
            spark = submit(run, "score", "score", "--input", incoming, "--output", output,
                           "--model", project / "models" / version, "--version", version)
            predictions = pd.read_parquet(output)
            frame = add_scores(predictions, policy)
            seed = policy["seeds"][0]
            budget = policy["review_budget"]
            queue = select_queue(frame, policy, "Security-aware", budget, seed)
            snapshot = {"model_version": version, "policy": policy, "policy_sha256": params["policy_sha256"],
                        "dataset_manifest_sha256": policy["manifest_sha256"], "demo_sha256": params["demo_sha256"],
                        "incoming_sha256": digest(incoming), "budget": budget, "seed": seed, "slots": len(queue),
                        "queue": queue[["event_id", "queue_position", "queue_reason"]].to_dict("records")}
            tickets = predictions[["event_id", "message_id", "model_version", "predicted_label"]]
            store.finish(job_id, {"spark": spark, "rows": len(tickets)}, tickets.assign(
                batch_id=job_id,
            ).to_dict("records"), snapshot=snapshot)

        @flow(name="BANKING77 candidate retraining")
        def retrain():
            from banking77.evaluation.evaluate import evaluate_predictions

            store.attach_prefect(job_id, flow_run.id)
            if any(digest(project / name) != expected for name, expected in params["input_hashes"].items()):
                raise ValueError("A baseline training or validation artifact changed after this candidate was queued.")
            incumbent = read_json(project / "metrics/validation.json")
            if incumbent["model_version"] != policy["model_version"]:
                raise ValueError("Baseline validation metrics belong to a different model.")
            run = project / "runs" / job_id
            run.mkdir(parents=True)
            corrections = pd.DataFrame.from_records(params["corrections"])
            additions = run / "corrections.parquet"
            corrections.to_parquet(additions, index=False)
            version = f"candidate-{job_id}"
            model = project / "models" / version
            train = submit(run, "fit", "fit", "--input", project / "data/fit.parquet",
                           "--corrections", additions, "--model", model, "--version", version)
            output = run / "validation-predictions"
            spark = submit(run, "validation", "score", "--input", project / "data/validation.parquet",
                           "--output", output, "--model", model, "--version", version)
            measured = evaluate_predictions(project, "validation", output, run / "metrics.json", version=version)
            def candidate_metrics(report):
                queue = next(row for row in report["queue_comparison"]
                             if row["policy"] == "Security-aware" and row["budget"] == report["review_budget"])
                return {"accuracy": report["accuracy"], "macro_f1": report["macro_f1"],
                        "priority_misses_before_review": report["security_misses"],
                        "priority_misses_remaining_per_1000":
                            1000 * (report["security_misses"] - queue["mean_caught"]) / report["rows"],
                        "priority_misses_caught_per_100_reviews": queue["misses_per_100_reviews"],
                        "routine_routed_to_priority": report["priority_routing"]["routine_to_priority"]}

            before, after = candidate_metrics(incumbent), candidate_metrics(measured)
            store.finish(job_id, {
                "model_version": version, "incumbent": policy["model_version"], "corrections": len(corrections),
                "fit_spark": train, "spark": spark,
                "corrections_sha256": digest(additions),
                "metrics": {field: [before[field], after[field]] for field in before},
            })

        if job["kind"] == "replay":
            replay()
        else:
            retrain()
    except Exception as error:
        store.fail(job_id, error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=project_path())
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Start a job and wait for it to complete.")
    start.add_argument("kind", choices=("replay", "retrain"))
    start.add_argument("--actor", default="Demo operator")
    run = commands.add_parser("run", help="Run a job already queued in the demo database.")
    run.add_argument("job_id")
    args = parser.parse_args()
    area = args.project.resolve()
    if args.command == "start":
        try:
            check_runtime(area)
            job_id = create_job(area, args.kind, args.actor)
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    else:
        job_id = args.job_id
    run_job(area, job_id)
    print(f"Completed {job_id}.")
