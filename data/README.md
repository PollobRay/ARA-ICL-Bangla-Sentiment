# Data

## Source
`raw/all_positive_8500.txt` and `raw/all_negative_3307.txt` contain the manually annotated Bangla YouTube drama-review corpus (8,500 positive and 3,307 negative comments, one per line), released by:

- S. Sazzed, "Cross-lingual sentiment classification in low-resource Bengali language," *Proc. 6th Workshop on Noisy User-generated Text (W-NUT 2020)*, pp. 50–60, 2020.
- S. Sazzed and S. Jayarathna, "A sentiment classification in Bengali and machine translated English corpus," *Proc. IEEE IRI 2019*, pp. 107–114, 2019. (The dataset distribution asks users to cite this paper.)

The data remain subject to the original authors' terms. Please cite both papers if you use them.

## Processed files (`processed/`)
Produced by `scripts/01_preprocess.py`:

| File | Content |
|---|---|
| `train_clean.csv` | 8,560 rows: `id, text, label` (6,118 positive / 2,442 negative); the retrieval pool |
| `test_clean.csv` | 2,140 rows: `id, text, label` (1,529 positive / 611 negative); never indexed |
| `preprocessing_report.json` | Counts before and after cleaning |
| `label_distribution.csv` | Label counts per split |

The cleaning steps are: ftfy text repair, Unicode NFKC, URL removal, emoji removal, and whitespace collapsing. Rows that become empty are removed, and so are exact duplicate texts after cleaning (1,107 rows). The split is a stratified 80/20 split with seed 42. `id` is the row position within each split, and the retrieval and prediction files refer to these ids.
