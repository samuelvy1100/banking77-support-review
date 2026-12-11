# Banking77 Support Review

DSAN 6000 final project. This Streamlit prototype helps banking support specialists find priority requests, such as reports of a compromised card, that a ticket classifier sent to routine support.

## Method

Python checks the Banking77 data and groups similar wording before splitting the development set. Spark MLlib uses TF-IDF and multinomial logistic regression to predict 77 intents. The review queue ranks routine predictions by model uncertainty and the combined probability of six priority intents. It selects up to 10% of the full batch and reserves about 10% of those review slots for random exploration. Prefect runs the synthetic replay and Spark scoring. Reviewers propose changes in Streamlit, and SQLite records decisions and approvals.

## Results

- **Official test:** 82.3% accuracy on 3,080 messages, with 17 priority misses. At 308 review slots, the security-aware queue surfaced 12.07 misses on average, versus 5 for uncertainty-only and 2.07 for random review.
- **Expanded holdout:** The bigram candidate reduced pooled misses remaining after review from 10.79 to 0.08 per 1,000. On original messages, the rate rose from 2.40 to 2.71, so the dashboard retains the original model. [Expanded results](results/expanded-results.json)
- **AWS benchmark:** Three EC2 workers scored 1,175,670 messages per trial. Median S3 read, score, and write times were 54.88 seconds for two Parquet files and 58.66 seconds for sixteen. The trial ranges overlapped. [Recorded EC2 trials](results/ec2-benchmark-results.json)

The evaluation uses reference intent labels and a simulated review queue. It measures routing errors rather than real fraud outcomes.

## Manuscript and materials

Open `index.html` in a browser for a local preview or read the [manuscript PDF](docs/banking77-report.pdf). The [proposal](docs/banking77-final-project-proposal.pdf), [expanded Spark report](docs/expanded-spark-report.pdf), [final presentation](docs/final-project.pdf), and [EDA notebook](notebooks/eda.ipynb) document the project.

## Reproduce the baseline and dashboard

Run commands from the repository root in Bash or Zsh. Use **Python 3.11** and **JDK 17**. Set `JAVA_HOME` to your JDK directory and check `"$JAVA_HOME/bin/java" -version`. On macOS, `export JAVA_HOME="$(/usr/libexec/java_home -v 17)"` works for a registered JDK. The first dependency and Banking77 downloads require internet access. An AWS account is unnecessary for the baseline.

### 1. Install and prepare the data

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[project]'
python -m banking77.data.eda
python -m banking77.data.prepare_data
```

If you already have a Python 3.11 environment, activate it and start at the install command. The EDA downloads the pinned training shard and writes the split manifest under `artifacts/eda/`.

### 2. Train, freeze the queue policy, and evaluate

```sh
P="$PWD/artifacts/project"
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
python -m banking77.data.prepare_data --official-test
scripts/submit.sh score --input "$P/data/test.parquet" --model "$P/models/baseline-v1" \
  --version baseline-v1 --output "$P/scored/test" --run-info "$P/spark-runs/test"
python -m banking77.evaluation.evaluate measure test
```

Look for `policy.json`, `models/baseline-v1/`, and `metrics/test.json` under `artifacts/project/`. Use a fresh checkout to rerun training and official test evaluation. Existing model directories and official test metrics are protected from overwrite.

### 3. Run the review demo

```sh
python -m streamlit run banking77/review/streamlit_app.py
```

Open <http://127.0.0.1:8501>. Select **Run demo replay** and wait for 20 scored tickets and two review slots. Select the row reporting that someone has the customer's card number. Choose **Suggest correction**, select **Compromised card** and a reason, then save. Switch to **Approver** with a different demo name, confirm the proposed intent under **Awaiting approval**, and save the approval. **Corrections and models** can train a candidate. **Queue evaluation** shows the official test comparison.

Run the tests with `python -m unittest discover -s tests -v`.

## Reproduce the expanded experiment

Complete the baseline through the official test, then place an authorized course CSV at `data/banking77/banking77_expanded.csv`. The split command checks the release checksum. Use a fresh output path and allow several GB of disk space and a 5 GiB Spark driver heap.

```sh
spark-submit --master 'local[2]' --conf spark.sql.shuffle.partitions=8 \
  banking77/spark/expanded_olap.py --input data/banking77/banking77_expanded.csv \
  --output artifacts/expanded/course-v1
python -m banking77.data.expanded_split freeze
python -m banking77.data.expanded_split verify
scripts/expanded_experiment.sh \
  artifacts/expanded/course-v1/messages artifacts/expanded/split-v1/manifest.parquet \
  artifacts/project artifacts/expanded/model-trial-v1
```

The local run writes validation, test, and benchmark results to `artifacts/expanded/model-trial-v1/`. The EC2 timing records are provided separately in `results/`.

## Build the manuscript

Install Quarto and a TeX distribution with XeLaTeX and TeX Gyre Termes. Run `python3 report/prepare-pages.py` to rebuild the local HTML and PDF. With a GitHub `origin` configured, run `python3 report/prepare-pages.py --github` to add the repository link. For deployment, set GitHub Pages to **main → /(root)**. The manuscript source is `index.qmd`. Its Quarto configuration and assets are in `report/`. The Pages site serves the static manuscript. Run Streamlit separately for the dashboard.

The original Banking77 dataset is licensed under CC BY 4.0. [Dataset card](https://huggingface.co/datasets/PolyAI/banking77) · [Casanueva et al. (2020)](https://aclanthology.org/2020.nlp4convai-1.5/)
