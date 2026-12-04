# Expanded Banking77 migration

The expanded experiment keeps the original review question, six priority intents, and 10% review budget. The [measured run record](expanded-results.json) contains the validation sweep, frozen candidate and policy, final test cohorts, Spark application IDs, and raw timing trials.

| Phase | Action | Validation |
| --- | --- | --- |
| 1. Identify the release · complete | Pin the course object. Parse the CSV and compare the original-source records with the official shards by exact text and integer label, preserving multiplicity. | Verified 294,852,902 bytes, 1,175,670 records, 77 canonical label/name pairs. Every course original matched its official split. Ten official training rows and four test rows are absent. |
| 2. Build analytical tables · complete | Run [the Spark ingest job](../banking77/spark/expanded_olap.py). Keep the original text and source. Write message facts, a 77-row intent lookup, and a source-by-intent summary. | Read back all three tables. The facts and summary both total 1,175,670 messages. All seven sources cover all intents, yielding 539 summary rows. See the [Spark report](expanded-spark-report.pdf). |
| 3. Freeze splits · complete | Group repeated requests and pin the official test groups. Target 80/10/10 across all messages. Save splits and verify the read-back before training. | Two independent builds reproduced the same manifest. Spark joined all 1,175,670 assignments to message facts. See the [split audit](expanded-split.md) and [release lock](expanded-split-lock.json). |
| 4. Fit and compare models · complete | Train Spark TF-IDF logistic regression with unigrams and with unigrams plus bigrams on 938,662 fit messages. Score both candidates and the original model on 118,525 validation messages. | Audit the manifest and validate a one-to-one match with 77 model scores per prediction. Exclude 170 expanded test rows in groups exposed to baseline fit. |
| 5. Compare queues · complete | Set the candidate and queue policy on validation. Measure both frozen configurations on 118,313 test messages. | Apply the common 10% budget and publish original, synthetic, and source-level results. Recompute uncertainty-only and random baselines for each model. |
| 6. Measure and publish · local complete | Score the full expanded Parquet on Spark over three alternating trials per layout. Publish the benchmark and both evaluation experiments in Streamlit. | The retry verified one prediction per event. EMR step assembly and local import were exercised with a stubbed AWS CLI. A live run requires authenticated access to an existing cluster. |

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

## Review workflow verification

- A local browser run opened a ticket from its row, saved a correction, advanced to the next ticket, opened the cross-batch approver inbox, approved the correction, and trained and displayed a candidate. Advancing after entering a reason takes one click with **Save and next**. The previous flow took three clicks to save and select the next ticket. The first pending proposal opens when switching to the approver inbox.
- A retry produced 20 unique predictions and preserved the previous failed attempt. All four decisions in a copy of the legacy database survived migration. The store linked the historical approval to its proposal and preserved the absence of a legacy queue snapshot. After changing the active policy in a copied database session, a newer batch still showed its original two review slots.
- Five local Streamlit smoke runs yielded median initial script times of 23 ms before and 29 ms after. The interaction improvement comes from fewer steps. The one-correction demo candidate matched baseline validation metrics, including priority misses left after review.

## Reproduce the checks

Follow the [README](../README.md) for setup and the Spark command. To inspect each source and its coverage after the run:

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

With the baseline built and Java 17 active, run the expanded experiment from the repository root. Use a fresh output directory. The script prepares label-free scoring inputs, freezes the validation choice before test scoring, and writes the full-size local benchmark.

```sh
scripts/expanded_experiment.sh \
  artifacts/expanded/course-v1/messages artifacts/expanded/split-v1/manifest.parquet \
  artifacts/project artifacts/expanded/model-trial-v1
```

To run the same full-size benchmark on an existing authenticated EMR cluster, set `BANKING77_S3_BUCKET` to the authorized bucket and run:

```sh
BANKING77_EXPANDED_PREPARED=artifacts/expanded/model-trial-v1/prepared \
  scripts/emr_benchmark.sh j-YOUR_EXISTING_CLUSTER_ID
```
