# Reproduce the original baseline

Install the [project requirements](../README.md#project-requirements) and run the [EDA](../README.md#run-the-eda). Run the commands from the repository root in the same shell with the Python 3.11 environment activated and JDK 17 configured.

## Fit and evaluate the baseline

These commands use the EDA split manifest to create a model and policy in `artifacts/project/`.

```sh
P="$PWD/artifacts/project"
python -m banking77.data.prepare_data
scripts/submit.sh audit --input "$P/data/split_audit.parquet" \
  --output "$P/audit" --run-info "$P/spark-runs/audit"
scripts/submit.sh fit --input "$P/data/fit.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --run-info "$P/spark-runs/fit"
for split in validation replay; do
  scripts/submit.sh score --input "$P/data/$split.parquet" --model "$P/models/baseline-v1" \
    --version baseline-v1 --output "$P/scored/$split" --run-info "$P/spark-runs/$split"
done
python -m banking77.evaluation.evaluate freeze
python -m banking77.evaluation.evaluate measure validation
python -m banking77.evaluation.evaluate measure replay
```

After freezing the policy, prepare the official test. This downloads the pinned test shard to `data/banking77/test.parquet` if needed and verifies its checksum.

```sh
python -m banking77.data.prepare_data --official-test
scripts/submit.sh score --input "$P/data/test.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --output "$P/scored/test" --run-info "$P/spark-runs/test"
python -m banking77.evaluation.evaluate measure test
```

Expect a Spark model in `models/baseline-v1/`, a frozen `policy.json`, predictions under `scored/`, evaluation JSON in `metrics/`, and Spark logs under `cluster/events/`, all inside `artifacts/project/`. The evaluator preserves an existing official-test result.

## Demo walkthrough

[Launch the dashboard](../README.md#launch-the-dashboard), then follow these steps.

1. Select **Run demo replay** and wait for the completed batch in **Review queue**. The queue shows the scoring status, and **Spark runs** has the underlying run log.
2. Select the ticket row and inspect its queue reason, message, and model alternatives. For the card-number compromise case, choose **Suggest correction**, select **Compromised card** and a reason, then use **Save and next**. Notes are optional and limited to 100 characters.
3. Switch to **Approver** with a different demo name and open the proposal in **Awaiting approval**. To approve, confirm that the ticket text matches the proposed intent. Use **Decline** to return the ticket to review, or **Adjust** to propose a revised intent for another approver. After approval, open **Corrections and models** to see the audit history and train a candidate.
4. Open **Queue evaluation** to compare the three policies at a common budget. **Spark runs** also shows measured file-layout results.

The app keeps the baseline as the scoring model. A candidate uses only approved synthetic corrections and the original fit split. Live deployment would require bank-managed identity, access control, and approved data handling.

## Run a Spark standalone cluster on one host

The baseline commands use `local[2]` by default. To use two separate worker processes on the same host, run this command in a separate terminal with the project environment activated and JDK 17 configured.

```sh
scripts/standalone.sh
```

The master UI is at `http://127.0.0.1:8080` and History Server is at `http://127.0.0.1:18080`. In the terminal you use to submit jobs, select the master explicitly. Start Streamlit from that terminal if its Prefect jobs should use the same cluster.

```sh
export SPARK_MASTER=spark://127.0.0.1:7077
```

## Run the Spark throughput benchmark

```sh
P="$PWD/artifacts/project"
scripts/submit.sh benchmark --input "$P/data/replay.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --work "$P/benchmark/standalone-v1" \
  --output "$P/metrics/benchmark-standalone" --run-info "$P/spark-runs/benchmark-standalone"
```

This measures three trials per cell for three replay sizes and two Parquet layouts. The timer covers reading, scoring, and writing after the model is loaded. Input bytes are compressed Parquet bytes. The retry matches keys and payloads against the completed output. Use fresh output and work paths for another benchmark.
