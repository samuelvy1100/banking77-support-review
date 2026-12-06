# BANKING77 routing and Spark results

## Routing experiment

The classifier was fit on 7,008 messages using a Spark TF-IDF and multinomial logistic regression pipeline. A priority miss occurs when the reference intent is one of six predeclared priority intents and the predicted intent is routine. All policies used the same classifier, eligible pool, and review cap. The evaluation used the unexpanded splits.

| Split | Messages | Accuracy | Macro-F1 | Top-3 recall | Priority misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1,502 | 82.7% | 0.819 | 93.8% | 14 |
| Replay | 1,493 | 84.0% | 0.823 | 94.7% | 7 |
| Official test | 3,080 | 82.3% | 0.821 | 93.6% | 17 |

At a 10% review budget the security-aware queue caught more priority misses than either baseline on replay and the official test. It surfaced fewer total intent errors than uncertainty-only review on the official test, averaging 169.40 versus 189 across the same 308 reviews. The small number of priority misses makes the raw counts important.

| Split | Reviews | Available misses | Security-aware mean (range) | Uncertainty only | Random mean (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 150 | 14 | 8.03 (8–9) | 7 | 1.67 (0–3) |
| Replay | 149 | 7 | 4.00 (4–4) | 3 | 0.77 (0–3) |
| Official test | 308 | 17 | 12.07 (12–13) | 5 | 2.07 (0–5) |
| Official test, no normalized development overlaps | 305 | 17 | 12.03 (12–13) | 5 | 2.27 (0–5) |

Random policy means and ranges use 30 seeded selections. Security-aware exploration uses the same 30 seeds. Of 14 validation misses, 11 had a priority intent among the model's three alternatives. Of 3,080 official test rows, 26 matched normalized wording in development. The overlap sensitivity check retained the direction of the queue comparison.

## Spark systems benchmark

Spark 3.5.8 ran in standalone mode with one master and two worker processes on one Mac, with one core and 1 GiB heap per executor. The training application completed 65 Spark jobs. Its executors completed 51 and 15 tasks, respectively, with zero task failures. The audit verified all 10,003 development rows, all 77 intents in each split, and zero known duplicate groups crossing split boundaries.

Each layout and scale used three trials. Timings cover reading Parquet, applying the loaded model, and writing predictions. Repeated messages increase workload volume only.

| Replay | Rows | Two files, median seconds | Sixteen files, median seconds |
| --- | ---: | ---: | ---: |
| 1× | 1,493 | 0.214 | 0.177 |
| 10× | 14,930 | 0.242 | 0.242 |
| 100× | 149,300 | 0.788 | 0.848 |

At 100×, the two-file layout produced 0.82 MB of input and scored about 189,420 rows/s. The sixteen-file layout produced 1.96 MB and scored about 176,047 rows/s. The first timed 1× trial took 1.080 seconds, which shows why repeated measurements matter on short jobs. A retry reused the completed 1× output and verified one prediction per event. These measurements cover local disk and one physical host. The full expanded dataset was later benchmarked on standalone Spark across EC2 with S3. [Multi-EC2 benchmark](expanded-migration.md#multi-ec2-spark-benchmark)

## Demo workflow

The Prefect replay scored 20 synthetic tickets on Spark. A demo reviewer proposed **Compromised card** for a routine prediction, a separate demo approver accepted it, and the stored correction produced one candidate. The candidate trained on 7,009 messages and matched the incumbent on validation accuracy, macro-F1, and 14 priority misses. BANKING77 supplies intent labels. The measurements describe retrospective routing and simulated review, with no observed fraud or operational outcomes.
