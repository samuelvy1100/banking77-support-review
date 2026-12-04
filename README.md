# Banking77 support review

Which routine support requests should a reviewer check first? This DSAN 6000 project gives three queues the same budget of up to 10% of all messages. One picks at random, one picks the smallest gap between the top two predictions, and one also weighs the probability of six priority intents. We count how many misrouted priority requests each queue catches.

Spark trains and scores a 77-intent classifier. Prefect runs demo replay and candidate training. Streamlit shows the queue, review decisions, and evaluation results.

## Project status | December 3, 2026

**Expanded data.** Spark processed the full course CSV into Parquet and verified all 77 intents in each of seven sources. The grouped split contains 938,662 fit, 118,525 validation, and 118,483 test messages. The final comparison excluded 170 test messages with prior baseline exposure. On the remaining 118,313 messages, the expanded bigram candidate reduced pooled priority misses after review from 10.79 to 0.08 per 1,000 incoming messages. On the original-message cohort, misses after review rose from 2.40 to 2.71 per 1,000 and macro-F1 fell from 0.824 to 0.722. The demo uses the original baseline. [Expanded comparison and benchmark](docs/expanded-migration.md)

**Original baseline.** On the 3,080-message official test, the classifier sent 17 priority requests to routine support. With 308 review slots, security-aware review caught 12.07 on average, uncertainty-only caught 5, and random review caught 2.07. The averages use 30 seeds.

The course file contains 13,069 original messages and 1,162,601 synthetic messages. Its original portion has 10 fewer training rows and 4 fewer test rows than the published PolyAI release of 13,083. Streamlit shows both evaluation experiments. The expanded benchmark ran locally, and AWS EMR timings are pending authenticated cluster access.

[Spark report](docs/expanded-spark-report.pdf) · [Migration plan and checks](docs/expanded-migration.md) · [Original model results](docs/final-results.md)

## Reproduce the expanded-data run

From the repository root, use Python 3.11 and JDK 17. Set `JAVA_HOME` to the JDK installation.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-project.txt
mkdir -p data/banking77
CSV=data/banking77/banking77_expanded.csv
curl --fail --location --retry 2 -o "$CSV" \
  https://dsan6000-final.s3.amazonaws.com/banking77/banking77_expanded.csv
SHA=50f59ede7c419ccf81d5782c283b85d3ae3945d76335eb798f0530ff5b5c7732
echo "$SHA  $CSV" | shasum -a 256 -c - && \
spark-submit --master 'local[2]' --conf spark.sql.shuffle.partitions=8 \
  expanded_olap.py --input "$CSV" --output artifacts/expanded/course-v1
```

Use a fresh output path for a rerun. Open `run_info/part-*` inside that path to check the row count, label coverage, and Spark application ID. The `messages` table preserves one row per CSV record. Join `source_intent` to `intents` on `label` for counts and average message length by source and named intent.

The course download URI is `s3://dsan6000-final/banking77/banking77_expanded.csv`. On a Spark cluster configured with S3A, pass `s3a://dsan6000-final/banking77/banking77_expanded.csv` as input and a fresh writable cluster path as output.

## Reproduce the split

The split uses the pinned course CSV, both official PolyAI shards, and the original EDA manifest. In a fresh checkout, run the following after the Parquet build:

```sh
python eda.py
REV=1846984189f2bc0ac51c6fc3a600fa9e1714e0c6
curl --fail --location --retry 2 -o data/banking77/test.parquet \
  "https://huggingface.co/datasets/PolyAI/banking77/resolve/$REV/data/test-00000-of-00001.parquet"
python expanded_split.py freeze
```

For an existing split, start here. Verification checks the saved artifact against the [release lock](docs/expanded-split-lock.json). The Spark audit joins the manifest to the OLAP facts before any fitting or scoring.

```sh
python expanded_split.py verify
spark-submit --master 'local[2]' --conf spark.sql.shuffle.partitions=8 \
  audit_expanded_spark.py --messages artifacts/expanded/course-v1/messages \
  --manifest artifacts/expanded/split-v1/manifest.parquet
python -m unittest discover -s tests -v
```

## Run the review demo

In a fresh checkout, [build the original model and measurements](docs/baseline-reproduction.md) first. With the environment active and baseline artifacts in place, run:

```sh
python -m streamlit run streamlit_app.py
```

Select **Run demo replay** to score 20 demo tickets. Open a ticket by selecting its row, then use **Save and next** to continue. Switch to **Approver** with a separate demo name to open proposals across batches. **Corrections and models** shows the candidate comparison and searchable decision history. Run `python -m unittest discover -s tests -v` to check split integrity, queue selection, and review approvals.

Update the status table, measured results, and reproduction commands in the same change that completes each migration phase.

Original dataset: [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0. [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/).
