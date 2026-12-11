# Expanded Banking77 migration

The expanded experiment keeps the original review question, six priority intents, and 10% review budget. The [measured run record](expanded-results.json) contains the validation sweep, frozen candidate and policy, final test cohorts, Spark application IDs, and raw timing trials.

| Phase | Action | Validation |
| --- | --- | --- |
| 1. Identify the release · complete | Pin the course object. Parse the CSV and compare the original-source records with the official shards by exact text and integer label, preserving multiplicity. | Verified 294,852,902 bytes, 1,175,670 records, 77 canonical label/name pairs. Every course original matched its official split. Ten official training rows and four test rows are absent. |
| 2. Build analytical tables · complete | Run [the Spark ingest job](../banking77/spark/expanded_olap.py). Keep the original text and source. Write message facts, a 77-row intent lookup, and a source-by-intent summary. | Read back all three tables. The facts and summary both total 1,175,670 messages. All seven sources cover all intents, yielding 539 summary rows. See the [Spark report](expanded-spark-report.pdf). |
| 3. Freeze splits · complete | Group repeated requests and pin the official test groups. Target 80/10/10 across all messages. Save splits and verify the read-back before training. | Two independent builds reproduced the same manifest. Spark joined all 1,175,670 assignments to message facts. See the [split audit](expanded-split.md) and [release lock](expanded-split-lock.json). |
| 4. Fit and compare models · complete | Train Spark TF-IDF logistic regression with unigrams and with unigrams plus bigrams on 938,662 fit messages. Score both candidates and the original model on 118,525 validation messages. | Audit the manifest and validate a one-to-one match with 77 model scores per prediction. Exclude 170 expanded test rows in groups exposed to baseline fit. |
| 5. Compare queues · complete | Set the candidate and queue policy on validation. Measure both frozen configurations on 118,313 test messages. | Apply the common 10% budget and publish original, synthetic, and source-level results. Recompute uncertainty-only and random baselines for each model. |
| 6. Measure and publish · complete | Score the full expanded data on local Spark and on standalone Spark across EC2. Use three trials per Parquet layout in each environment. | Retries verified one prediction per event. Spark event logs confirmed that all three EC2 workers ran tasks and wrote output to S3. |

## Expanded model and queue results

Validation selected the bigram model with priority probability as the entire ranking score and zero random exploration. It met the pooled validation criteria. Both test configurations used 11,831 review slots and separate truth keyed by message ID. The evaluation reads probability vectors in bounded batches and retains compact scores before ranking the full cohort.

| Test cohort and measure | Original baseline | Expanded bigram candidate |
| --- | ---: | ---: |
| All 118,313, macro-F1 | 0.522 | 0.565 |
| All 118,313, top-3 recall | 70.09% | 66.68% |
| All 118,313, priority misses before review | 3,290 | 4,115 |
| All 118,313, priority misses caught | 2,013.07 mean | 4,105 |
| All 118,313, priority misses left per 1,000 | 10.79 | 0.08 |
| All 118,313, routine routed to priority | 7,348 | 22 |
| Original 3,687, macro-F1 | 0.824 | 0.722 |
| Original 3,687, priority misses left per 1,000 | 2.40 | 2.71 |
| Synthetic 114,626, priority misses left per 1,000 | 11.06 | 0.00 |

Changing the original model to the fixed priority-only queue brought its pooled misses left per 1,000 to **6.28**. Using the original queue settings with the expanded model yielded **0.17**. The remaining improvement from 0.17 to 0.08 came from changing the candidate's ranking. The original model remains active because the expanded candidate performed worse on the original cohort. The synthetic test cohort represents 28 supported intents, and the cohort review allocations come from one pooled queue. The previously published 3,080-row official test remains a separate experiment.

## Expanded local Spark benchmark

Spark 3.5.8 scored the full 1,175,670-row Parquet workload with the fixed original model on `local[4]` with a 5 GiB driver. Timed trials covered Parquet read, model scoring, and prediction write. The first trial started with two files, the second with sixteen, and the third with two. Spark application `local-1796347185594` verified that the retry reused all 1,175,670 predictions with unique event IDs.

| Input layout | Input bytes | Median seconds | Median rows per second |
| --- | ---: | ---: | ---: |
| Two Parquet files | 222,714,330 | 11.31 | 103,969 |
| Sixteen Parquet files | 224,514,697 | 5.97 | 197,092 |

## Multi-EC2 Spark benchmark

On December 6, 2026, standalone Spark 3.5.8 ran on four `t3.large` instances in `us-east-1`. The primary hosted the Spark master and driver. Each of the three workers ran one executor with two cores and a 3 GiB heap. Spark read and wrote Parquet in S3 through Hadoop S3A. Each trial scored all 1,175,670 messages with the frozen `baseline-v1` model.

| Input layout | Trials | Compressed input bytes | Median seconds | Range (seconds) | Median rows per second |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two Parquet files | 3 | 198,171,860 | 54.88 | 51.34–61.20 | 21,423 |
| Sixteen Parquet files | 3 | 199,245,840 | 58.66 | 54.80–59.15 | 20,041 |

The timer covered reading, scoring, and writing predictions. Layout creation, model loading, and output validation were outside the timer. Two files had the lower median, and the trial ranges overlapped. The local and EC2 benchmarks used different compute and storage setups.

Spark application `app-20261206212744-0002` recorded 445 successful tasks across the three workers. Each worker wrote records to S3. A retry reused the completed output and validated 1,175,670 unique event IDs. A separate replay matched all 1,493 predicted intents and stayed within floating-point precision for all 77 probabilities per ticket. [Raw trials and worker task counts](ec2-benchmark-results.json)

## Review workflow verification

- A local browser run opened a ticket from its row, saved a correction, advanced to the next ticket, opened the cross-batch approver inbox, approved the correction, and trained and displayed a candidate. Advancing after entering a reason takes one click with **Save and next**. The previous flow took three clicks to save and select the next ticket. The first pending proposal opens when switching to the approver inbox.
- A retry produced 20 unique predictions and preserved the previous failed attempt. All four decisions in a copy of the legacy database survived migration. The store linked the historical approval to its proposal and preserved the absence of a legacy queue snapshot. After changing the active policy in a copied database session, a newer batch still showed its original two review slots.
- Five local Streamlit smoke runs yielded median initial script times of 23 ms before and 29 ms after. The interaction improvement comes from fewer steps. The one-correction demo candidate matched baseline validation metrics, including priority misses left after review.

## Reproduce the checks

### Prepare the expanded data

First [complete the baseline through the official test](baseline-reproduction.md#fit-and-evaluate-the-baseline). Obtain the course CSV from the course S3 release or an authorized copy of the same file. The commands use `curl` to download the release and `shasum` to verify it before processing. The expanded script uses four local Spark threads and a 5 GiB driver heap. Allow extra memory for Python and several GB of disk for model and benchmark outputs.

```sh
mkdir -p data/banking77
CSV=data/banking77/banking77_expanded.csv
# Skip the download if you already have the authorized file at $CSV.
curl --fail --location --retry 2 -o "$CSV" \
  https://dsan6000-final.s3.amazonaws.com/banking77/banking77_expanded.csv
SHA=50f59ede7c419ccf81d5782c283b85d3ae3945d76335eb798f0530ff5b5c7732
printf '%s  %s\n' "$SHA" "$CSV" | shasum -a 256 -c - && \
  spark-submit --master 'local[2]' --conf spark.sql.shuffle.partitions=8 \
    banking77/spark/expanded_olap.py --input "$CSV" --output artifacts/expanded/course-v1 && \
  python -m banking77.data.expanded_split freeze
```

To inspect source coverage after the ingest, run the following check.

```sh
python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("artifacts/expanded/course-v1")
labels = pd.read_parquet(root / "intents")
cells = pd.read_parquet(root / "source_intent").merge(labels, on="label", validate="many_to_one")
assert sorted(labels.label) == list(range(77))
assert cells.messages.sum() == 1_175_670
print(cells.groupby("source").agg(messages=("messages", "sum"), intents=("label", "nunique")))
PY
```

### Train and evaluate the expanded models

Spark writes 1,175,670 message rows, 77 intent rows, and 539 source-by-intent rows. Python freezes the grouped split in `artifacts/expanded/split-v1/manifest.parquet`. Verify the split against the committed lock, then use a fresh trial path.

```sh
python -m banking77.data.expanded_split verify && \
  scripts/expanded_experiment.sh \
    artifacts/expanded/course-v1/messages artifacts/expanded/split-v1/manifest.parquet \
    artifacts/project artifacts/expanded/model-trial-v1
```

The script audits the split in Spark, writes scoring inputs and separate reference labels under `prepared/`, trains both models, and freezes the validation choice in `selection.json` before scoring the holdout. It writes `validation-results.json`, `test-results.json`, and `benchmark-results/` under the trial path.

### Standalone Spark on EC2

This benchmark requires an authorized AWS account, an S3 bucket, and one primary plus three workers that can reach one another over private addresses. Install the Spark 3.5.8 distribution, JDK 17, and matching Python versions on all four hosts. Configure the cluster's security groups for Spark communication between the hosts, including executor connections back to the client-mode driver. Attach IAM instance roles with access to read the staged model and input and write the benchmark outputs. The command below resolves Hadoop's S3A connector from a Maven repository unless the dependencies are already available.

On the primary, set `SPARK_HOME` to the Spark installation and `SPARK_DRIVER_IP` to the primary's private IP. Start the master and use its private URL on the primary and all workers.

```sh
export SPARK_MASTER_URL="spark://$SPARK_DRIVER_IP:7077"
"$SPARK_HOME/sbin/start-master.sh" --host "$SPARK_DRIVER_IP" --port 7077
```

On each worker, set the same `SPARK_MASTER_URL` and set `SPARK_HOME` to its Spark installation. Confirm all three workers have registered before submitting the benchmark.

```sh
SPARK_WORKER_CORES=2 SPARK_WORKER_MEMORY=3g "$SPARK_HOME/sbin/start-worker.sh" "$SPARK_MASTER_URL"
```

From the machine that built the data and model, use the authenticated AWS CLI to stage the inputs. Choose a fresh prefix in your authorized bucket.

```sh
S3_STAGE=s3://YOUR_AUTHORIZED_BUCKET/banking77/standalone/RUN_ID
aws s3 cp artifacts/expanded/model-trial-v1/prepared/benchmark/ \
  "$S3_STAGE/input/" --recursive --exclude "*.crc"
aws s3 cp artifacts/project/models/baseline-v1/ \
  "$S3_STAGE/model/" --recursive --exclude "*.crc"
```

On the primary, use a checkout of this repository. Set `S3_INPUT` and `S3_MODEL` to the staged prefixes with `s3a://` instead of `s3://`, and set `S3_RUN` to a fresh `s3a://` output prefix. Set `SPARK_EVENT_DIR` to an absolute directory on the primary and create it with `mkdir -p "$SPARK_EVENT_DIR"`. Set `S3_ENDPOINT` for the bucket region. The reported run used `s3.us-east-1.amazonaws.com`.

```sh
"$SPARK_HOME/bin/spark-submit" --master "$SPARK_MASTER_URL" --deploy-mode client \
  --driver-memory 3g --executor-memory 3g --executor-cores 2 --total-executor-cores 6 \
  --packages org.apache.hadoop:hadoop-aws:3.3.4 \
  --conf "spark.driver.host=$SPARK_DRIVER_IP" --conf "spark.driver.bindAddress=$SPARK_DRIVER_IP" \
  --conf spark.sql.shuffle.partitions=16 \
  --conf "spark.hadoop.fs.s3a.endpoint=$S3_ENDPOINT" \
  --conf spark.hadoop.fs.s3a.aws.credentials.provider=org.apache.hadoop.fs.s3a.auth.IAMInstanceCredentialsProvider \
  --conf spark.eventLog.enabled=true --conf "spark.eventLog.dir=file://$SPARK_EVENT_DIR" \
  banking77/spark/spark_job.py benchmark --input "$S3_INPUT" --model "$S3_MODEL" \
  --version baseline-v1 --multipliers 1 --expected-input-rows 1175670 --repeats 3 \
  --work "$S3_RUN/work" --output "$S3_RUN/measurements" --run-info "$S3_RUN/run-info"
```
