# Data Availability

## What is included in this repository

- Raw model outputs: `results/predictions_*.csv` (25 main/masked cells, 40 Fase B cells, and 28 reviewer-control cells)
- Environment traces: `results/env_versions*.json` and `results/fase 05/env_versions*.json`
- Analysis scripts and derived tables: `analysis/`, plus auxiliary control tables in `figures/`
- The manuscript PDF

## What is not included

The preprocessed evaluation sets are **not redistributed**:

```text
preprocessed/amazon_1500.csv
preprocessed/yelp_1500.csv
preprocessed/amazon_masked_1500.csv
preprocessed/yelp_masked_1500.csv
preprocessed/movielens_1500.csv
preprocessed/meta_mapping/
```

The Amazon and Yelp files contain review text from third-party datasets. Their
licenses/terms restrict redistribution of review bodies, so they are excluded from
this public release.

## How to request the evaluation data

The evaluation sets are available from the corresponding author for academic
research and reproducibility checks, on reasonable request:

**Dwi Sunaryono** — `dwi@its.ac.id`

Department of Informatics, Faculty of Intelligent Electrical and Informatics
Technology, Institut Teknologi Sepuluh Nopember, Surabaya 60111, Indonesia.

Requests should state the intended academic use. The source datasets themselves
are publicly available from their providers:

- MovieLens 1M: https://grouplens.org/datasets/movielens/1m/
- Amazon Reviews 2023: https://amazon-reviews-2023.github.io/
- Yelp Open Dataset: https://business.yelp.com/data/resources/open-dataset/

## What can still be checked without the evaluation sets

All reported metrics, per-cell predictions, parser audits, paired tests, and
figures can be inspected from the released prediction and analysis files. Re-running
the preprocessing/inference notebooks from scratch requires the source datasets and,
for the exact 1,500-row samples, the preprocessed evaluation sets listed above.

## License note

The repository's MIT license (code) and CC BY 4.0 license (paper/documentation) do
**not** apply to the third-party review text described above. That text remains
subject to the original dataset terms.
