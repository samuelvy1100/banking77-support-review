# BANKING77 support review

This DSAN 6000 project compares three ways to allocate a fixed number of reviews to banking support requests that a 77-intent classifier routed to routine support. Spark fits and scores the classifier, Prefect runs replay and candidate-training workflows, and Streamlit presents the review queue, audit history, and measurements.

[Research plan](docs/eda-plan.md) · [EDA and splits](docs/eda-results.md) · [Measured results](docs/final-results.md)

## Start the demo

Use Python 3.11 and JDK 17. Set `JAVA_HOME` to the JDK 17 installation for the Spark commands.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-project.txt
streamlit run streamlit_app.py
```

If the app opens with no prepared data, run the build below before starting a demo replay. Existing prepared artifacts are in `artifacts/project/`. The app binds to localhost, uses synthetic inbox tickets, and stores decisions in SQLite. Review and approval use separate demo names. Use the sidebar to move between the queue, evaluation, Spark runs, and corrections.

A short demo sequence:

1. Select **Run demo replay**. Follow the Prefect flow and Spark application under **Spark runs**.
2. Open the completed batch in **Review queue**. Inspect the queue reason, original message, and model alternatives. For the card-number compromise case, choose **Suggest corrected intent**, select **Compromised card**, and save a reason.
3. Switch to **Approver**, enter a different demo name, and approve the correction. Open **Corrections and models** to see both audit events and train a candidate. Follow the job under **Spark runs**, then return to compare validation metrics.
4. Open **Queue evaluation** to compare the three policies at a common budget. **Spark runs** also shows measured file-layout results.

The app keeps the baseline as the scoring model. A candidate uses only approved synthetic corrections and the original fit split. Live deployment would require bank-managed identity, access control, and approved data handling.

## Rebuild the baseline and measurements

Work from the repository root in a fresh checkout or a fresh artifact directory. Set `MPLCONFIGDIR` to a writable location when running in a restricted shell. The first two commands can download the pinned BANKING77 training shard.

```sh
python eda.py
python prepare_data.py
P="$PWD/artifacts/project"
```

The default Spark master is `local[2]`. For a Spark standalone cluster on one host, run the following in a separate terminal with the same environment. The master UI is at `http://127.0.0.1:8080` and History Server is at `http://127.0.0.1:18080`.

```sh
scripts/standalone.sh
```

In the job terminal, use `export SPARK_MASTER=spark://127.0.0.1:7077` to submit to those two workers. Start Streamlit from that terminal if its Prefect jobs should use the same cluster.

```sh
scripts/submit.sh audit --input "$P/data/split_audit.parquet" \
  --output "$P/audit" --run-info "$P/spark-runs/audit"

scripts/submit.sh fit --input "$P/data/fit.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --run-info "$P/spark-runs/fit"

for split in validation replay; do
  scripts/submit.sh score --input "$P/data/$split.parquet" --model "$P/models/baseline-v1" \
    --version baseline-v1 --output "$P/scored/$split" --run-info "$P/spark-runs/$split"
done

python evaluate.py freeze
python evaluate.py measure validation
python evaluate.py measure replay
```

Once model and queue decisions are frozen, prepare the pinned official test shard, score the 3,080 messages, and run the final evaluation. The evaluation command preserves an existing test result.

```sh
python prepare_data.py --official-test
scripts/submit.sh score --input "$P/data/test.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --output "$P/scored/test" --run-info "$P/spark-runs/test"
python evaluate.py measure test
```

Spark scores label-free Parquet. The evaluator joins labels by stable message ID and performs the overlap check. For each split, one static batch supplies all policy candidates. All three queues draw from routine predictions, with the review cap set to 10% of all batch messages. The security-aware score combines top-two uncertainty and summed priority probability at equal weights, with a 10% random exploration share. Policies and seeds are saved in `policy.json`.

### Run the Spark throughput benchmark

```sh
scripts/submit.sh benchmark --input "$P/data/replay.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --work "$P/benchmark/standalone-v1" \
  --output "$P/metrics/benchmark-standalone" --run-info "$P/spark-runs/benchmark-standalone"
```

This measures three trials per cell for three replay sizes and two Parquet layouts. The timer covers reading, scoring, and writing after the model is loaded. Input bytes are compressed Parquet bytes. The retry matches keys and payloads against the completed output. Use fresh output and work paths for another benchmark.

### Run on an existing AWS EMR cluster

Use an authenticated AWS CLI profile for the course AWS account and an existing Spark 3.5.x EMR on EC2 cluster with access to the project bucket. The script uploads the fixed model, script, and label-free replay input to a fresh S3 prefix, submits a cluster-mode Spark step, and imports the resulting measurements and run metadata into the app.

```sh
export AWS_REGION=us-east-1
export BANKING77_S3_BUCKET=dsan6000-sv635
aws emr list-clusters --active --region "$AWS_REGION"
scripts/emr_benchmark.sh j-YOUR_EXISTING_CLUSTER_ID
```

The EMR result appears under **Spark runs** after import. Save the EMR application ID and its Spark Jobs and Executors views for course evidence. The standalone results remain available under their own benchmark environment.

## Verification

```sh
python -m unittest discover -s tests -v
```

Generated local state lives under `artifacts/project/`. Key outputs include the baseline model, frozen policy, three evaluation summaries, benchmark measurements, Spark event logs, and the demo SQLite database. Run new experiments with separate work paths to retain evidence for the reported run.

Dataset [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0. [Casanueva et al., 2020](https://aclanthology.org/2020.nlp4convai-1.5/).
