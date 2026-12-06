# Banking77 support review

Which banking support tickets should a reviewer check first when time is limited? This DSAN 6000 project tests how to catch more priority requests, such as a compromised card, that a classifier has sent to routine support. Every queue gets up to **10 reviews per 100 incoming tickets**. The demo lets reviewers inspect the suggested route, correct it, and see what happened to the correction.

## How it works

- **Data.** PolyAI Banking77 has 77 support intents. The expanded course dataset has **1,175,670 messages**, including 13,069 originals and 1,162,601 synthetic variants. Spark writes Parquet message and summary tables. The frozen split keeps detected groups of related requests together. [EDA notebook](notebooks/eda.ipynb) · [Split audit](docs/expanded-split.md)
- **Model and queue.** Spark trains a TF-IDF and multinomial logistic regression classifier. Each review queue draws from tickets predicted as routine. I compared random selection, uncertainty based on the gap between the top two predictions, and a security-aware score that also considers six priority intents. For the expanded experiment, I trained versions with and without word bigrams and chose the model and ranking rule on validation before testing on held-out messages.
- **Review workflow.** Prefect runs the 20-ticket demo and candidate training. In Streamlit, **Save and next** advances the queue in one click. Approvers see pending corrections across batches and decide on the exact proposal shown. SQLite keeps decision reasons, each new batch's original queue, and the approvals used to train a candidate.

## Results

### Original Banking77 test

The original model is a **multinomial logistic regression classifier** trained in Spark on 7,008 messages. It uses TF-IDF to weight individual words and predicts one of 77 support intents. On the 3,080-message test set, it reached **82.3% accuracy**. It routed 17 tickets with a priority label to routine support. We count those tickets as priority misses.

Each queue had 308 review slots. The security-aware queue filled 277 slots by ranking tickets on model uncertainty and priority-intent probability, then drew 31 more from the remaining routine predictions. Only those random picks varied across the 30 runs. The queue caught 12 of the 17 misses in 28 runs and 13 in two runs. That is **12.07 misses caught on average**, or about **71%**. Uncertainty-only review caught **5** priority misses, and random review averaged **2.07**. Uncertainty-only review caught more intent errors overall. [Original results](docs/final-results.md)

### Expanded model comparison

The expanded candidate used the same type of classifier, **multinomial logistic regression**, trained on 938,662 messages. It added TF-IDF features for pairs of consecutive words such as *card stolen*, alongside individual words. With the same priority-only ranking rule on expanded validation, the bigram model left **0.02** priority misses per 1,000 messages after review, compared with **54.22** for the model using individual words alone.

On the **118,313-message expanded holdout**, the selected bigram model and its priority-only queue left fewer misses overall than the original model and its security-aware queue under the same 10% budget. The demo keeps the original model because it performed better on original messages. [Expanded results](docs/expanded-migration.md#expanded-model-and-queue-results) · [Run records](docs/expanded-results.json)

| Expanded holdout measure | Original model | Bigram candidate |
| --- | ---: | ---: |
| Priority misses left per 1,000 messages, all tickets | 10.79 | 0.08 |
| Priority misses left per 1,000 messages, original tickets | 2.40 | 2.71 |
| Macro-F1, original tickets | 0.824 | 0.722 |

### Spark benchmark

Standalone Spark on AWS used one primary EC2 instance and three workers. Each of six trials read, scored, and wrote **1,175,670 rows** through S3. Median times were **54.88 seconds with two Parquet files** and **58.66 seconds with sixteen**. Spark logs show that all three workers processed tasks and wrote output. A retry verified one prediction per event, and all **1,493** replay predictions matched the local baseline. [EC2 benchmark](docs/expanded-migration.md#multi-ec2-spark-benchmark) · [Run records](docs/ec2-benchmark-results.json)

On one Mac, the same scoring workload took a median of **11.31 seconds with two files** and **5.97 seconds with sixteen** using local storage. [Local benchmark](docs/expanded-migration.md#expanded-local-spark-benchmark)

## Run the demo

Use Python 3.11 and JDK 17. Set `JAVA_HOME` to the JDK 17 directory and run these commands from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-project.txt -e .
```

If `artifacts/project/` contains the baseline model and policy, start Streamlit. In a fresh checkout, follow the baseline build guide first. [Baseline commands](docs/baseline-reproduction.md#rebuild-the-baseline-and-measurements)

```sh
python -m streamlit run banking77/review/streamlit_app.py
```

1. In **Review queue**, select **Run demo replay**. Open a scored ticket and record a decision or suggest a corrected intent.
2. Switch to **Approver** with a different demo name. Review the proposal in **Awaiting approval** and record your decision.
3. Open **Corrections and models** to find the decision history and train a candidate from approved corrections. Use **Queue evaluation** and **Spark runs** to inspect the measured results.

## Reproduce the expanded experiment

For a fresh run, build the original baseline through the official test, then prepare the course data. If you already have the Parquet tables and frozen split, start with verification below.

```sh
mkdir -p data/banking77
CSV=data/banking77/banking77_expanded.csv
curl --fail --location --retry 2 -o "$CSV" \
  https://dsan6000-final.s3.amazonaws.com/banking77/banking77_expanded.csv
SHA=50f59ede7c419ccf81d5782c283b85d3ae3945d76335eb798f0530ff5b5c7732
printf '%s  %s\n' "$SHA" "$CSV" | shasum -a 256 -c - && \
  spark-submit --master 'local[2]' --conf spark.sql.shuffle.partitions=8 \
    banking77/spark/expanded_olap.py --input "$CSV" --output artifacts/expanded/course-v1 && \
  python -m banking77.data.expanded_split freeze
```

Use a fresh output directory. The script audits the data, trains and compares the models, and measures the local Spark benchmark.

```sh
python -m banking77.data.expanded_split verify && \
  scripts/expanded_experiment.sh \
    artifacts/expanded/course-v1/messages artifacts/expanded/split-v1/manifest.parquet \
    artifacts/project artifacts/expanded/model-trial-v1
python -m unittest discover -s tests -v
```

## Repository layout

- `banking77/data/` holds data preparation, EDA, and split verification.
- `banking77/spark/` holds Parquet processing, model training, and scoring.
- `banking77/evaluation/` holds the queue policies and evaluation.
- `banking77/review/` holds Streamlit, Prefect, and the SQLite review store.
- `scripts/`, `tests/`, `notebooks/`, and `docs/` hold the commands, checks, analysis, and project reports. Generated files live in `data/` and `artifacts/`.

Original data is available under CC BY 4.0. [PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77) · [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/).
