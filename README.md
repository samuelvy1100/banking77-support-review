# Banking77 Support Review

A dashboard for banking support specialists who need to find priority tickets routed to routine support. A **priority miss** occurs when a ticket with one of six priority reference labels, such as compromised card or unrecognized withdrawal, receives a routine prediction.

## How it works

1. Python profiles Banking77, groups duplicate wording, and creates fit, validation, and replay splits. The official test stays separate. [EDA notebook](notebooks/eda.ipynb)
2. Spark fits a TF-IDF logistic regression model and scores each ticket across 77 intents. The queue ranks routine predictions by uncertainty and combined priority probability, with slots for up to 10% of all tickets. About 10% of those slots are reserved for random exploration.
3. Prefect runs Spark scoring for a 20-ticket demo batch. Streamlit shows the ticket, suggested route, alternatives, and queue reason. A reviewer can propose a correction for a separate approver. SQLite records the decisions.
4. The expanded experiment uses Spark to prepare and score 1.18 million course messages. The EC2 benchmark scores the same workload with a frozen model, three standalone Spark workers, and Parquet on S3.

## Results

- **Original test.** At 82.3% accuracy, the classifier missed 17 priority tickets. With 308 review slots, the security-aware queue caught 12.07 on average, versus 5 for uncertainty-only and 2.07 for random selection. [Baseline results](docs/final-results.md)
- **Expanded holdout.** The bigram candidate lowered pooled misses after review from 10.79 to 0.08 per 1,000 tickets. On original messages, the baseline left 2.40 misses per 1,000 and the candidate left 2.71. The dashboard uses the baseline. [Expanded results](docs/expanded-migration.md#expanded-model-and-queue-results)
- **EC2 benchmark.** Median S3 read, score, and write times were 54.88 seconds with two Parquet files and 58.66 seconds with sixteen. Each trial scored 1,175,670 messages. [Benchmark details](docs/expanded-migration.md#multi-ec2-spark-benchmark)

## Reproducibility

Run these commands from the repository root in Bash or Zsh. Use Python 3.11 and, for Spark, JDK 17 with `JAVA_HOME` set. Package installation and the first data download require network access or cached copies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

### EDA requirements

For EDA alone, install the pinned analysis and notebook dependencies in `pyproject.toml`.

```sh
python -m pip install -e '.[eda]'
```

### Project requirements

For the full workflow, install the EDA dependencies plus PySpark, Prefect, and Streamlit.

```sh
python -m pip install -e '.[project]'
```

### Run the EDA

```sh
python -m banking77.data.eda
```

The script downloads and verifies the training shard and writes the split manifest and plots to `artifacts/eda/`. [Execute the notebook](docs/eda-results.md#reproduce)

### Fit and evaluate the baseline

[Run the baseline commands](docs/baseline-reproduction.md#fit-and-evaluate-the-baseline) to prepare data, train and score with local Spark, freeze the review policy, and evaluate the official test. Models and metrics are saved under `artifacts/project/`.

### Launch the dashboard

```sh
python -m streamlit run banking77/review/streamlit_app.py
```

Open `http://127.0.0.1:8501` and select **Run demo replay**. [Review and approve a correction](docs/baseline-reproduction.md#demo-walkthrough)

### Run the expanded experiment and benchmarks

- [Expanded data and model comparison](docs/expanded-migration.md#reproduce-the-checks) covers the course CSV, checksum, frozen split, local training, and full-size scoring benchmark.
- [Standalone Spark on EC2](docs/expanded-migration.md#standalone-spark-on-ec2) covers cluster setup, IAM and S3 access, and the benchmark command.

Run tests with `python -m unittest discover -s tests -v`.

`banking77/` contains the pipeline and dashboard, `scripts/` runs Spark jobs, and `docs/`, `notebooks/`, and `tests/` hold evidence, analysis, and checks.

PolyAI Banking77 is licensed under CC BY 4.0. [Dataset card](https://huggingface.co/datasets/PolyAI/banking77) · [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/)
