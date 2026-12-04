# Expanded Banking77 split audit

The December 1 freeze assigns every course message to fit, validation, or test. The 80/10/10 target applies to all 1,175,670 rows. Each known group stays together.

| Split | Messages | Share | Original | Synthetic | Groups | Synthetic request cores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 938,662 | 79.84% | 7,029 | 931,633 | 7,120 | 178 |
| Validation | 118,525 | 10.08% | 2,183 | 116,342 | 2,188 | 25 |
| Test | 118,483 | 10.08% | 3,857 | 114,626 | 3,738 | 28 |

## Overlap checks

1. Verify SHA-256 for the course CSV, both official shards, and the original split manifest. Derive each message ID from its exact source and text. Normalize case, Unicode, punctuation, and whitespace using the original EDA rule. There were 122 repeated normalized texts across 244 records.
2. Strip the recurring greetings from the shortest synthetic source, `synthetic_v3`, and take the first request sentence. This yields 231 distinct request cores, three per intent. Scan all five synthetic sources for these whole-token sequences. Every synthetic record contains exactly one core. For example, greetings and follow-ups around “can you check where my physical card has got to” all belong together.
3. Connect exact normalized matches, shared cores, the original reviewed groups, and original messages containing a core. Also link an original request of at least five tokens when it occurs intact inside a core (7 pairs). Compare all distinct official wordings and cores by character 3-to-5-gram TF-IDF cosine similarity. Group all 192 pairs at or above 0.92 as a conservative overlap rule. This text index is used only to detect overlap.
4. Assign each connected component as a unit. Official test membership takes precedence, followed by historical fit and validation membership. Keep the original labels in the 11 mixed-label components. Unpinned groups are allocated largest first, balancing total rows and intent counts with seed 6000 for tie-breaking. Reserve one independent synthetic family per split for each of the six priority intents before assigning the other groups.

The audit found **zero** normalized texts, request cores, or connected components spanning splits. The CSV has no generation-parent IDs. The check covers detected wording relationships. Paraphrases with substantially different wording can still escape it.

## How to use the holdouts

- All 77 intents occur in each full split. Synthetic validation covers 25 intents and synthetic test covers 28. Report supported intent counts and original and synthetic metrics separately. Thousands of variants of one request offer limited evidence about new requests.
- Requiring all six priority intents in each synthetic split changes their share of synthetic messages: 3.8% in fit, 26.7% in validation, and 20.8% in test. Publish the raw eligible population, reviews, priority misses available, and misses caught for each queue at the common 10% cap. These cohorts have a designed class mix.
- All 3,076 course `orig_test` rows are in test. The earlier baseline fit touched related wording for 170 expanded test rows. Filter out `baseline_fit_group` for both models in a direct comparison. The remaining comparison has 118,313 test rows. The official test was previously reported.
- Fit classifier vocabulary, IDF, and model weights only on fit. Use validation for tuning, candidate selection, and development replay. Freeze the model and policy before the final test replay. Keep labels and grouping fields out of the scorer.

## Verification and evidence

Follow the [README](../README.md) to build or verify the split. Two independent runs produced the same Parquet checksum. The [release lock](expanded-split-lock.json) records input and output checksums, per-source counts, and split diagnostics. The [Spark audit](expanded-spark-audit.json) records a bidirectional check of message ID, source, label, and multiplicity against the OLAP facts. Held-out scoring accepts only `event_id`, `message_id`, and `text`.

Local output lives in `artifacts/expanded/split-v1/`. Use `manifest.parquet` for the frozen assignments, `support.csv` for counts by split, source, and label, and the two pair CSVs to inspect the wording links. The freeze publishes only after its checks pass and requires a fresh output path. To reproduce independently, run `python -m banking77.data.expanded_split freeze --output artifacts/expanded/split-rebuild` from the repository root.

To regenerate the one-page PDF, install `reportlab==4.4.9` in the reporting environment and run `python scripts/render_expanded_report.py` from the repository root. It reads the completed OLAP run, split lock, and Spark audit.
