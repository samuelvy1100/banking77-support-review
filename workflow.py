"""Run a demo replay or a candidate retraining job using Prefect and Spark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from evaluate import read_json, read_spark_json
from prepare_data import PROJECT, ROOT
from review_store import ReviewStore


def project_path():
    return Path(os.environ.get("BANKING77_PROJECT_DIR", PROJECT)).expanduser().resolve()


def store_for(project):
    return ReviewStore(project / "review.sqlite3")


def create_job(project, kind, actor):
    store = store_for(project)
    params = {}
    if kind == "retrain":
        # One latest approved decision per demo message, including across replay batches.
        approved = {row["message_id"]: row for row in store.approved()}
        if not approved:
            raise ValueError("Approve a demo correction before training a candidate.")
        params = {"corrections": sorted(approved.values(), key=lambda row: row["message_id"])}
    return store.create_job(kind, actor, params)


def worker_env(project):
    env = os.environ.copy()
    env["BANKING77_PROJECT_DIR"] = str(project)
    env.setdefault("PYSPARK_PYTHON", sys.executable)
    env.setdefault("MPLCONFIGDIR", str(project / "mpl"))
    env.setdefault("PREFECT_HOME", str(project / "prefect"))
    env.setdefault("PREFECT_SERVER_ALLOW_EPHEMERAL_MODE", "true")
    env.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    return env


def launch(project, kind, actor):
    job_id = create_job(project, kind, actor)
    log_dir = project / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (log_dir / f"{job_id}.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, str(ROOT / "workflow.py"), "--project", str(project), "run", job_id],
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

        @task(name="Prepare label-free demo replay")
        def ingest(run, batch_id):
            source = pd.read_parquet(project / "data/demo.parquet")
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
            policy = read_json(project / "policy.json")
            version = policy["model_version"]
            run = project / "runs" / job_id
            run.mkdir(parents=True)
            incoming = ingest(run, job_id)
            output = run / "predictions"
            spark = submit(run, "score", "score", "--input", incoming, "--output", output,
                           "--model", project / "models" / version, "--version", version)
            tickets = pd.read_parquet(output, columns=["event_id", "message_id", "model_version", "predicted_label"])
            store.finish(job_id, {"spark": spark, "rows": len(tickets)}, tickets.assign(
                batch_id=job_id,
            ).to_dict("records"))

        @flow(name="BANKING77 candidate retraining")
        def retrain(job):
            from evaluate import evaluate_predictions

            store.attach_prefect(job_id, flow_run.id)
            policy = read_json(project / "policy.json")
            incumbent = read_json(project / "metrics/validation.json")
            if incumbent["model_version"] != policy["model_version"]:
                raise ValueError("Baseline validation metrics belong to a different model.")
            run = project / "runs" / job_id
            run.mkdir(parents=True)
            snapshot = pd.DataFrame.from_records(json.loads(job["params"])["corrections"])
            demo = pd.read_parquet(project / "data/demo.parquet")[["message_id", "text"]]
            corrections = snapshot.merge(demo, on="message_id", validate="one_to_one")
            if len(corrections) != len(snapshot) or not corrections["message_id"].str.startswith("demo-").all():
                raise ValueError("The correction snapshot must contain only known demo tickets.")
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
            fields = ("accuracy", "macro_f1", "security_misses")
            store.finish(job_id, {
                "model_version": version, "incumbent": policy["model_version"], "corrections": len(corrections),
                "fit_spark": train, "spark": spark,
                "metrics": {field: [incumbent[field], measured[field]] for field in fields},
            })

        job = store.job(job_id)
        if job["kind"] == "replay":
            replay()
        else:
            retrain(job)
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
    job_id = create_job(area, args.kind, args.actor) if args.command == "start" else args.job_id
    run_job(area, job_id)
    print(f"Completed {job_id}.")
