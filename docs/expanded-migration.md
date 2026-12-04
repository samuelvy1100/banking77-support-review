# Expanded Banking77 migration

The review question, six priority intents, and 10% review budget carry forward. Each phase below has a check to pass before its results appear in the README.

| Phase | Action | Validation |
| --- | --- | --- |
| 1. Identify the release · complete | Pin the course object. Parse the CSV and compare the original-source records with the official shards by exact text and integer label, preserving multiplicity. | Verified 294,852,902 bytes, 1,175,670 records, 77 canonical label/name pairs. Every course original matched its official split. Ten official training rows and four test rows are absent. |
| 2. Build analytical tables · complete | Run `expanded_olap.py`. Keep the original text and source. Write message facts, a 77-row intent lookup, and a source-by-intent summary. | Read back all three tables. The facts and summary both total 1,175,670 messages. All seven sources cover all intents, yielding 539 summary rows. See the [Spark report](expanded-spark-report.pdf). |
| 3. Freeze splits · complete | Group repeated requests and pin the official test groups. Target 80/10/10 across all messages. Save splits and verify the read-back before training. | Two independent builds reproduced the same manifest. Spark joined all 1,175,670 assignments to message facts. See the [split audit](expanded-split.md) and [release lock](expanded-split-lock.json). |
| 4. Fit and compare models | Verify the frozen split. Use a separate model version and artifact root. Update the count checks in `prepare_data.py` and `spark_job.py` to read that manifest. Fit TF-IDF and logistic regression on eligible fit rows. Compare both models on the same held-out rows after excluding groups exposed to baseline fitting. | Check one label-free prediction per event and 77 probabilities per prediction. Freeze the candidate and policy on validation. Report accuracy, macro-F1, top-3 recall, and priority misses by source. Retain the original 3,080-row test as a previously reported reference. |
| 5. Compare queues | Use validation for development replay. Reserve test replay for final measurement after freezing the model and policy. Rank only routine predictions. Keep the current score weights, 10% exploration share, and seeds 6000 through 6029. Aggregate cohort results under the same selected queue and publish original and synthetic results separately. | Reconcile truth to predictions one-to-one. Each policy gets the same review cap. Report reviews, available misses, mean and range caught, and misses per 100 reviews. Mark recall undefined when there are no misses. |
| 6. Measure and publish | Benchmark actual expanded Parquet inputs at two and sixteen files with three timed trials per layout on a fixed cluster. Record bytes, rows, median time, throughput, application ID, and a retry. Wire versioned metrics into Prefect and Streamlit. | Confirm retry output contains one prediction per event. Run the demo and tests. Label the dataset, model, and Spark environment in the app, report, and README. Publish cloud timing after an EMR run finishes. |

For expanded scoring, carry the reference label, intent name, and source in an audit table keyed by message ID. Pass only `event_id`, `message_id`, and `text` to the scorer. The current evaluator loads probabilities into pandas. Aggregate in Spark, or validate bounded batches against the existing evaluator, before scoring a million-row queue.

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
