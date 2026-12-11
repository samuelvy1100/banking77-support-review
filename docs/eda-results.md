# BANKING77 training EDA

## Findings

- The training split has 10,003 messages and 77 intents. Support ranges from 35 to 187 per intent. Median length is 47 characters and 10 regex tokens. The 95th percentile is 152 characters and 30 tokens.
- Normalization found 32 exact-match groups. Character 3 to 5 gram cosine similarity flagged 90 pairs at 0.92 or higher. After review, 83 were grouped. Three final groups contain conflicting reference labels. All original labels were retained.
- A stratified sample showed explicit loss or unfamiliar activity in some priority messages. Pending and missing transfers can be phrased similarly. Several long identity-verification examples read like support instructions. Keep the source text and inspect these slices during validation.
- The similarity screen catches close wording. Some paraphrases may still cross splits.

| Split | Rows | Intents | Priority rows | Minimum rows per intent |
| --- | ---: | ---: | ---: | ---: |
| Fit | 7,008 | 77 | 561 | 25 |
| Validation | 1,502 | 77 | 119 | 5 |
| Replay | 1,493 | 77 | 119 | 5 |

Zero duplicate groups cross splits. The six priority intents have 12 to 27 rows each in validation. Start with pooled priority-versus-routine confusion counts because individual intent pairs can be sparse. The official test split remains reserved for final evaluation.

## Reproduce

Install the pinned EDA dependencies in Python 3.11 and activate the environment. [EDA requirements](../README.md#eda-requirements)

```sh
python -m banking77.data.eda
```

The script verifies the pinned training shard checksum and uses seed 6000. It writes the split manifest, support tables, plots, and run metadata to `artifacts/eda/`. Message IDs use the pinned shard's source row numbers. To execute the [EDA notebook](../notebooks/eda.ipynb), register its kernel and render it to the artifacts directory.

```sh
python -m ipykernel install --sys-prefix --name banking77 --display-name 'Python (Banking77)'
python -m nbconvert --to html --execute notebooks/eda.ipynb --output-dir artifacts/eda
```
