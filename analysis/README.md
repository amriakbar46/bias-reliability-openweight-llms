# analysis/ — script → output → paper-table map

Every number in the final PDF that is not produced by LLM inference is regenerated here.
Run from any directory; paths are resolved from `__file__`.

```bash
python3 analysis/01_parser_sensitivity.py     # ~4 s
python3 analysis/02_paired_tests.py           # ~11 s
python3 analysis/03_baserate.py               # ~4 s
python3 analysis/04_baselines.py              # ~90 s (SVD MovieLens; needs raw ratings)
python3 analysis/05_skill_score.py            # ~10 s
python3 analysis/06_svd_yelp.py               # ~255 s (streaming ~4.3 GB Yelp; needs raw Yelp)
python3 analysis/07_mcnemar.py                # exact McNemar on the paired {3,4} indicators
python3 analysis/08_holm_sensitivity.py       # Holm/BH across the four test families
python3 analysis/09_cluster_bootstrap.py      # user/item cluster bootstrap CIs
python3 analysis/10_rho_ci.py                 # bootstrap CIs for every reported rho
python3 analysis/11_faseb_metrics.py          # Fase B: 4 variants × 5 models × 2 domains
python3 analysis/12_faseb_mcnemar.py          # Fase B: McNemar vs b1_budget200
python3 analysis/13_bias_rebuild.py           # bias vs constant/median + E[y|yhat]
python3 analysis/14_bias_ci.py                # bootstrap 95% CIs for mean bias (Tables 6 & 9)
python3 analysis/audit_numbers.py             # checks manuscript numbers against released CSVs
```

Dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn` (no GPU).
Inputs: `results/predictions_*.csv` (included); `preprocessed/*_1500.csv` (not included —
request from the authors; see `DATA_AVAILABILITY.md`). `04_baselines.py` also needs
`dataset raw/movielens/ml-1m/ratings.dat`, and `06_svd_yelp.py` needs the raw Yelp JSON files.
The raw datasets and the preprocessed evaluation sets are **not** redistributed here.

## Parser modes

`parsers.py` implements five modes. The final paper uses the first three:

| Mode | Rule | Used for |
|---|---|---|
| `strict_p1` | `Rating: N` only | sensitivity / legacy masked |
| `p1_then_p2` | P1, else first standalone 1–5 | main text-rich experiment |
| `bracket_then_p1` | `Rating: [N]`, else P1; **no P2** | final masked experiment |
| `bracket` | bracket, then P1, then P2 | legacy lenient sensitivity only |
| `conservative` | bracket, then P1, then P2 if exactly one distinct 1–5 | conservative sensitivity |

The final masked rule deliberately drops the P2 fallback: verbose Mistral-7B disclaimers
enumerate considerations as numbered lists, and P2 would read a list number as a rating.
The main text-rich experiment keeps P1→P2 because its answers are brief and numeric.

## Script → output → paper table

| Script | Output | Used in |
|---|---|---|
| `parsers.py` | parser modes + `metrics()`, `boot_ci()`, `paired_rank_biserial()` | all scripts |
| `01_parser_sensitivity.py` | `parser_sensitivity.csv`, `parser_failure_reasons.csv`, `parser_recovered.csv`, `parser_validation_main.csv` | Table 5, Section IV-D |
| `02_paired_tests.py` | `paired_within.csv`, `paired_between_model.csv`, `cross_domain.csv` | Tables 8 and 10 |
| `03_baserate.py` | `baserate_baselines.csv`, `calibration.csv`, `confusion_long.csv` | Table 6, calibration figures |
| `14_bias_ci.py` | `bias_ci.csv` | Tables 6 and 9 (95% bias CIs) |
| `04_baselines.py` | `supervised_baselines.csv` (TF-IDF, metadata ridge, SVD MovieLens, random expectation) | Table 7 |
| `05_skill_score.py` | `skill_scores.csv` | skill-score discussion |
| `06_svd_yelp.py` | `svd_yelp.csv` | Table 7 (SVD Yelp column) |
| `07_mcnemar.py` | `mcnemar_share34.csv` | Section IV-D / parser discussion |
| `08_holm_sensitivity.py` | `holm_sensitivity.csv` | Section V-C (Holm/BH) |
| `09_cluster_bootstrap.py` | `cluster_bootstrap.csv` | cluster-bootstrap limitation |
| `10_rho_ci.py` | `rho_ci.csv` | rho confidence intervals |
| `11_faseb_metrics.py` | `faseb_metrics.csv`, `faseb_failure_reasons.csv` | Table 11 |
| `12_faseb_mcnemar.py` | `faseb_mcnemar.csv` | Table 11 / Section V-C |
| `13_bias_rebuild.py` | `bias_rebuild.csv`, `calibration_y_given_yhat.csv`, `bias_percategory.csv` | Section V-B / bias discussion |
| `inventory.csv` | 25 main/masked prediction files: n, index range, parse count | QA |
| `audit_numbers.py` | stdout: manuscript tokens that do not match a released CSV | QA |

## Methodological notes

- **`random_uniform_expected`**: the uniform `{1..5}` predictor is reported as its exact
  expectation over the evaluation rows, not as one draw — free of seed and sampling noise.
  Consequently `exact = 1/5` and `share34 = 2/5` by construction, while MAE/RMSE depend on
  the rating distribution.
- **SVD**: `k=32`, trained on the rating matrix **without** the 1,500 evaluation pairs
  (MovieLens) or 1,618 rows (Yelp, including duplicates). `svds` uses an internal random
  start vector, so the last digit can differ between runs (≤1e-15).
- **`paired_within.csv`** contains three parser rows per model×domain:
  `bracket_then_p1` (final paper), `strict_p1` (legacy sensitivity), and
  `p1_then_p2_legacy`. Table 10 uses `bracket_then_p1`.
- **`audit_numbers.py`** is deliberately conservative: it flags tokens that do not match
  exactly, so CI bounds, scientific notation, and derived ratios also appear in the residual.
  Residuals are classified manually in `revision_log.md` (not included here).
