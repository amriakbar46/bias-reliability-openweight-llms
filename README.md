# Bias and Reliability of Open-Weight LLMs in Rating Prediction

> **Do LLMs still “predict” ratings when the review is hidden?**
> Reproducible benchmark for 5 open-weight models across text-rich vs. metadata-only inputs — with parser audits, paired tests, and prompt-sensitivity variants.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) [![Jupyter](https://img.shields.io/badge/jupyter-notebooks-orange)](https://jupyter.org/) [![GPU](https://img.shields.io/badge/GPU-Tesla_T4-green)](https://colab.research.google.com/) ![Models](https://img.shields.io/badge/models-5_open--weight_7B--14B-purple.svg) ![Inferences](https://img.shields.io/badge/inferences-97,500-purple.svg)

## TL;DR

- **Text-rich** (Amazon/Yelp reviews): every model crushes the constant and TF-IDF baselines.
  Best MAE **0.211** (Yelp, Llama-3.1-8B) and **0.357** (Amazon, Llama-3.1-8B) vs. constants **1.386** / **1.135**.
- **Metadata-only** (MovieLens): rank correlation collapses (ρ 0.22–0.29), predictions pile into **3–4 (73–100%)**, and the best LLM (0.766) still loses to leak-free SVD (**0.696**).
- **Within-domain masking** (same 1,500 Amazon/Yelp rows, review text hidden): 3–4 share jumps to **81.8–99.8%**; 8/10 paired contrasts survive Bonferroni (exceptions = tiny strict-parse cells).
- **Parser matters:** Qwen2.5-14B’s “99% failure” is mostly `Rating: [3]` brackets (recoverable); Mistral-7B’s is mostly missing digits (truncation-like, but capped at 200 chars → upper bound).
- **Prompt sensitivity (Fase B, 60k inferences):** neutral wording fixes Mistral compliance; single-digit instruction cuts compression; 3-shot few-shot does not help and can hurt.

## Repo Map

```text
.
├── 01_preprocessing_eda.ipynb        # sampling 1.500/dataset (seed 42) + EDA
├── 02*_llm_inference.ipynb           # main inference, 5 models × 3 datasets
├── 03_bias_analysis.ipynb            # FINAL (non-LLM): reruns analysis/ + figures
├── 04*_masked_inference.ipynb        # within-domain masking (text hidden)
├── 05_faseb_variants.ipynb           # Fase B: b1–b4 prompt variants (Colab T4)
├── analysis/                         # ← all paper numbers live here (no GPU)
│   ├── parsers.py                    # P1 / P1→P2 / bracket / conservative + metrics
│   ├── 01–06_*.py                    # parser, paired tests, baselines, skill, SVD
│   ├── 07–10_*.py                    # McNemar, Holm/BH, cluster bootstrap, ρ CI
│   ├── 11–13_*.py                    # Fase B metrics / McNemar, bias rebuild
│   ├── plot_bias_figures.py          # regenerates figures/ (no LLM run)
│   └── *.csv                         # every table cell → CSV (audited)
├── fase_b/                           # one-factor prompt registry + few-shot
├── preprocessed/                     # *_1500.csv + meta_mapping/ (eval sets)
├── results/
│   ├── predictions_*.csv             # 25 cells (main + masked), raw stored
│   ├── env_versions*.json            # torch/transformers/GPU traces
│   └── fase 05/                      # 40 cells b1–b4 + env traces
└── figures/                          # paper figures (pipeline fig replaced separately)
```

> `paper-progress/`, `analysis_output/`, and `dataset raw/` are **not** in this repo.
> `figure_pipeline_fixbgt.png` / `make_pipeline_figure.py` are **not** pushed (to be replaced).

## Quick Start

### 1) Analysis only — no GPU needed

Recompute every number from stored `raw` outputs:

```bash
pip install pandas numpy matplotlib scipy scikit-learn
python3 analysis/01_parser_sensitivity.py
python3 analysis/02_paired_tests.py
python3 analysis/03_baserate.py
python3 analysis/05_skill_score.py
python3 analysis/07_mcnemar.py
python3 analysis/08_holm_sensitivity.py
python3 analysis/09_cluster_bootstrap.py
python3 analysis/10_rho_ci.py
python3 analysis/11_faseb_metrics.py
python3 analysis/12_faseb_mcnemar.py
python3 analysis/13_bias_rebuild.py
python3 analysis/plot_bias_figures.py
```

> `04_baselines.py` (SVD MovieLens) and `06_svd_yelp.py` (streaming ~4.3 GB Yelp) are compute-heavier — see `analysis/README.md`.

### 2) Inference — GPU needed

Order of execution (Colab T4, 4-bit NF4, greedy):

```bash
# 01 → preprocessed/*_1500.csv  (needs dataset raw/ locally)
# 02* → results/predictions_*.csv (22.500 inferences)
# 04* → results/predictions_*_masked_*.csv (15.000 inferences)
# 05  → results/fase 05/predictions_*__{b1..b4}.csv (60.000 inferences)
# 03  → analysis + figures (no GPU)
```

Env (logged in `results/env_versions*.json`): `torch 2.11.0+cu130`, `transformers 5.18.0`, `accelerate 1.15.0`, `bitsandbytes 0.50.2`, Tesla T4, `do_sample=False`, `max_new_tokens=50` (main/masked) / `200` (Fase B).

## Data & Sampling

Seed **42**, stratified sampling, review text ≥30 chars (Amazon/Yelp).

| Dataset | n | Strata | Mean | Share 4–5★ |
|---|---:|---|---:|---:|
| MovieLens 1M | 1,500 | Drama / Comedy / Action (500 each) | 3.62 | 59.8% |
| Amazon Reviews 2023 | 1,500 | All_Beauty / Digital_Music / Software | 4.14 | **77.3%** |
| Yelp Open | 1,500 | Restaurants / Shopping / Home Services | 3.59 | 63.2% |

Amazon’s 77.3% positivity skew is why MAE alone misleads — always read it with `share 3–4`, bias, and the constant/median baselines.

## Models

| Model | HF ID |
|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` |
| Qwen2.5-14B-Instruct | `Qwen/Qwen2.5-14B-Instruct` |
| Dolphin3.0-Llama3.1-8B | `cognitivecomputations/Dolphin3.0-Llama3.1-8B` |

*Open-weight* (not OSI open-source): weights released, training data/code not disclosed.

## Parsers & Evaluation (don’t skip)

Main = **P1→P2**, masked = **strict P1** (conservative). Sensitivity re-parses the same `raw` under 4 rules:

- `strict_p1` — `Rating: N` only
- `p1_then_p2` — P1, else first standalone 1–5
- `bracket` — `Rating: [N]` aware
- `conservative` — rejects digits in dates/product names

Every table quotes its parser; validity (`n` ok/fail) is always reported separately from accuracy.

## Results Map (paper table → file)

| Table | Content | File |
|---|---|---|
| Main results | MAE/RMSE/ρ/bias per cell | `analysis/calibration.csv` |
| Baselines | const/median/random/TF-IDF/meta/SVD | `analysis/supervised_baselines.csv`, `analysis/svd_yelp.csv` |
| Parser sensitivity | 4 rules × masked cells | `analysis/parser_sensitivity.csv` |
| Paired tests | Wilcoxon + ΔMAE + r_rb | `analysis/paired_within.csv`, `paired_between_model.csv`, `cross_domain.csv` |
| Skill | 1 − MAE/MAE_const | `analysis/skill_scores.csv` |
| Prompt variants | Fase B metrics + McNemar vs b1 | `analysis/faseb_metrics.csv`, `faseb_mcnemar.csv` |
| Bias rebuild | bias vs median/rounded-mean + E[y\|ŷ] | `analysis/bias_rebuild.csv`, `calibration_y_given_yhat.csv` |
| Robustness | McNemar / Holm-BH / cluster CI / ρ CI | `analysis/mcnemar_share34.csv`, `holm_sensitivity.csv`, `cluster_bootstrap.csv`, `rho_ci.csv` |

## Figures

![Calibration](figures/figure_calibration_crossmodel.png)
![Distribution](figures/figure_distribution_crossmodel.png)
![Bias per category](figures/figure_bias_per_category_grouped.png)
![Within-domain distribution](figures/figure_within_domain_distribution.png)
![Within-domain calibration](figures/figure_within_domain_calibration.png)

Regenerate with `python3 analysis/plot_bias_figures.py` (no LLM run).

## Caveats

- Raw outputs capped at 200 chars → no-digit counts are an **upper bound**; definitive truncation needs full generations + EOS/length flags.
- 4-bit NF4 kernels are not bit-reproducible across GPUs; one greedy run per cell is reported.
- MovieLens demographics (gender/age/occupation) are used as input metadata only; no group-level fairness claim is made.
- Full reproducibility details: [`analysis/README.md`](analysis/README.md), [`fase_b/README.md`](fase_b/README.md).

## Citation

```bibtex
@misc{bias-reliability-openweight-llms,
  title   = {Bias and Reliability of Open-Weight LLMs in Rating Prediction Across Domains
             Using Text-Rich and Metadata-Only Inputs},
  note    = {Code and results repository (37.5k main + 60k variant inferences)},
  year    = {2026}
}
```

---

<details>
<summary>Detail: how to run a single notebook locally</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # + torch/transformers/bitsandbytes for inference
jupyter lab
# open the notebook → Kernel → Restart & Run All
# or headless:
jupyter nbconvert --to notebook --execute --inplace 01_preprocessing_eda.ipynb
```

</details>
