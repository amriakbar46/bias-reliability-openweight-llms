# Bias and Reliability of Open-Weight LLMs in Rating Prediction

> **Do LLMs still “predict” ratings when the review is hidden?**
> Reproducible benchmark for 5 open-weight models across text-rich vs. metadata-only inputs — with parser audits, paired tests, and prompt-sensitivity variants.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/) [![Jupyter](https://img.shields.io/badge/jupyter-notebooks-orange)](https://jupyter.org/) [![GPU](https://img.shields.io/badge/GPU-Tesla_T4-green)](https://colab.research.google.com/) ![Models](https://img.shields.io/badge/models-5_open--weight_7B--14B-purple.svg) ![Inferences](https://img.shields.io/badge/inferences-97,500-purple.svg) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24663661.svg)](https://doi.org/10.5281/zenodo.24663661)

📄 **Paper (PDF):** [`Bias_and_Reliability_of_Open_Weight_LLMs_in_Rating_Prediction_Across_Domains_Using_Text_Rich_and_Metadata_Only_Inputs.pdf`](Bias_and_Reliability_of_Open_Weight_LLMs_in_Rating_Prediction_Across_Domains_Using_Text_Rich_and_Metadata_Only_Inputs.pdf)

**Zenodo DOI (v1.0.0):** [10.5281/zenodo.24663661](https://doi.org/10.5281/zenodo.24663661) · **All versions:** [10.5281/zenodo.24663660](https://doi.org/10.5281/zenodo.24663660)

## TL;DR

- **Text-rich** (Amazon/Yelp reviews): every model beats the constant and TF-IDF baselines.
  Best MAE **0.211** (Yelp, Llama-3.1-8B) and **0.357** (Amazon, Llama-3.1-8B) vs. constants **1.386** / **1.135**.
- **Metadata-only** (MovieLens): rank correlation collapses (ρ 0.22–0.29), predictions pile into **3–4 (73–100%)**, and the best LLM (0.766) still loses to leak-free SVD (**0.696**).
- **Within-domain masking** (same 1,500 Amazon/Yelp rows, review text hidden): the 3–4 share jumps to **81.8–99.8%**. Under the final **bracket-then-P1** parser, **9/10** paired contrasts survive Bonferroni at α = 0.005; the exception is Mistral-7B on Yelp (n = 16). Under strict P1, 8/10 survive.
- **Parser matters:** the main text-rich experiment uses **P1→P2**; the masked condition uses **bracket-then-P1** (BR→P1, with **no P2 fallback**). P2 is unsafe on masked Mistral outputs because numbered-list digits can be mistaken for ratings. Qwen2.5-14B’s apparent “99% failure” is mostly brackets (`Rating: [3]`); Mistral-7B’s failure is genuine.
- **Prompt sensitivity (Fase B, 60k inferences):** neutral wording improves Mistral compliance; a one-digit constraint reduces compression (e.g., Mistral Amazon 3–4 share falls from 93.0% at b1 to 34.5% at b3); 3-shot few-shot does not help and can hurt.

## Repository Map

```text
.
├── 01_preprocessing_eda.ipynb        # sampling 1,500/dataset (seed 42) + EDA
├── 02*_llm_inference.ipynb           # main inference, 5 models × 3 datasets
├── 03_bias_analysis.ipynb            # FINAL (non-LLM): reruns analysis/ + figures
├── 04*_masked_inference.ipynb        # within-domain masking (review text hidden)
├── 05_faseb_variants.ipynb           # Fase B: b1–b4 prompt variants (Colab T4)
├── review_controls.ipynb             # extra reviewer controls (GPU for sections 2 & 4)
├── within_domain_figures_v2-2.ipynb  # regenerates within-domain figures (Colab)
├── analysis/                         # ← paper numbers live here (CPU only)
│   ├── parsers.py                    # strict / P1→P2 / bracket-then-P1 / bracket / conservative
│   ├── 01–14_*.py                    # parser, paired tests, baselines, McNemar, Holm/BH, Fase B, bias
│   ├── audit_numbers.py              # checks manuscript numbers against released CSVs
│   ├── plot_bias_figures.py          # regenerates figures/ (no LLM run)
│   ├── inventory.csv                 # 25 main/masked prediction files: n, index range, parse count
│   ├── README.md                     # script → CSV → paper-table map
│   └── *.csv                         # every table cell → CSV (audited)
├── fase_b/                           # one-factor prompt registry + frozen few-shot examples
├── results/
│   ├── predictions_*.csv             # 25 cells (15 main + 10 masked), raw stored
│   ├── env_versions*.json            # torch/transformers/GPU traces
│   └── fase 05/                      # 40 b1–b4 cells + environment traces
├── figures/                          # result figures + auxiliary control CSVs; Figure 1 is in the PDF only
├── Bias_and_Reliability_...pdf       # latest manuscript PDF
├── DATA_AVAILABILITY.md              # what is not redistributed and how to request it
├── CITATION.cff
├── LICENSE                            # MIT (code)
├── LICENSE-CC-BY-4.0                  # CC BY 4.0 (paper/documentation)
├── requirements.txt
└── .gitignore
```

> `paper-progress/`, `analysis_output/`, `dataset raw/`, and `preprocessed/` are **not** in this repo.
> The pipeline figure (`figure_pipeline_fixbgt.png`) is embedded in the PDF but its source file is not included here.
> Evaluation sets and review text are available from the authors on reasonable request; see `DATA_AVAILABILITY.md`.

## Quick Start

### 1) Analysis only — no GPU needed

Recompute every number from the stored `raw` outputs:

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
python3 analysis/14_bias_ci.py
python3 analysis/plot_bias_figures.py
```

> `04_baselines.py` (SVD MovieLens) and `06_svd_yelp.py` (streaming ~4.3 GB Yelp) are compute-heavier and need the raw datasets — see `analysis/README.md`.

### 2) Inference — GPU needed

Order of execution (Colab T4, 4-bit NF4, greedy):

```bash
# 01 → preprocessed/*_1500.csv  (not included; request from authors)
# 02* → results/predictions_*.csv (22,500 inferences)
# 04* → results/predictions_*_masked_*.csv (15,000 inferences)
# 05  → results/fase 05/predictions_*__{b1..b4}.csv (60,000 inferences)
# 03  → analysis + figures (no GPU)
```

Environment (logged in `results/env_versions*.json`): `torch 2.11.0+cu130`, `transformers 5.18.0`, `accelerate 1.15.0`, `bitsandbytes 0.50.2`, Tesla T4, `do_sample=False`, `max_new_tokens=50` (main/masked) / `200` (Fase B).

## Data & Sampling

Seed **42**, stratified sampling, review text ≥30 chars (Amazon/Yelp).

| Dataset | n | Strata | Mean | Share 4–5★ |
|---|---:|---|---:|---:|
| MovieLens 1M | 1,500 | Drama / Comedy / Action (500 each) | 3.62 | 59.8% |
| Amazon Reviews 2023 | 1,500 | All_Beauty / Digital_Music / Software | 4.14 | **77.3%** |
| Yelp Open | 1,500 | Restaurants / Shopping / Home Services | 3.59 | 63.2% |

Amazon’s 77.3% positivity skew is why MAE alone misleads — always read it with `share 3–4`, bias, and the constant/median baselines.

> **Data availability note.** The preprocessed evaluation sets (`preprocessed/*_1500.csv`, including review text) are **not redistributed** in this repository because the Amazon Reviews 2023 and Yelp Open Dataset terms restrict redistribution of review bodies. They are available from the corresponding author on reasonable request for academic research. See [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md).

## Models

| Model | HF ID |
|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` |
| Qwen2.5-14B-Instruct | `Qwen/Qwen2.5-14B-Instruct` |
| Dolphin3.0-Llama3.1-8B | `cognitivecomputations/Dolphin3.0-Llama3.1-8B` |

*Open-weight* (not OSI open-source): weights released, training data/code not disclosed.

## Parser Rules (don’t skip)

The final paper uses different rules by condition:

| Condition | Rule | Why |
|---|---|---|
| Main, text-rich (Amazon/Yelp) | **P1→P2** | Answers are brief; a standalone digit is safe |
| Masked (Amazon-masked/Yelp-masked) | **bracket-then-P1** (BR→P1, **no P2**) | Prevents numbered-list digits in Mistral disclaimers from being read as ratings |
| Sensitivity | `strict_p1`, `p1_then_p2`, `bracket_then_p1`, `bracket` (legacy lenient), `conservative` | Shows which conclusions depend on parsing |

The implemented modes in `analysis/parsers.py` are:

- `strict_p1` — `Rating: N` only
- `p1_then_p2` — P1, else first standalone 1–5
- `bracket_then_p1` — `Rating: [N]`, else P1; **no P2** (final masked rule)
- `bracket` — `Rating: [N]`, else P1, else P2 (legacy lenient; kept for sensitivity only)
- `conservative` — bracket, then P1, then P2 only if exactly one distinct 1–5

Every table quotes its parser; validity (`n` ok/fail) is always reported separately from accuracy. Non-parsable outputs are excluded, never imputed.

## Results Map (final paper table → file)

| Final paper table | Content | File |
|---|---|---|
| Table 5 | Parser sensitivity of masked cells | `analysis/parser_sensitivity.csv` |
| Table 6 | Main results: MAE/RMSE/ρ/bias per cell | `analysis/calibration.csv`, `analysis/bias_ci.csv` |
| Table 7 | Baselines: mean/median/random/ridge/SVD | `analysis/supervised_baselines.csv`, `analysis/baserate_baselines.csv`, `analysis/svd_yelp.csv` |
| Table 8 | Cross-domain + between-model tests | `analysis/cross_domain.csv`, `analysis/paired_between_model.csv` |
| Table 9 | Masked-condition metrics (bracket-then-P1) | `analysis/parser_sensitivity.csv` (`parser=bracket_then_p1`), `analysis/bias_ci.csv` |
| Table 10 | Paired Wilcoxon, text-rich vs. masked | `analysis/paired_within.csv` (`parser=bracket_then_p1`) |
| Table 11 | Fase B prompt variants + McNemar | `analysis/faseb_metrics.csv`, `analysis/faseb_mcnemar.csv` |
| Robustness | McNemar / Holm-BH / cluster CI / ρ CI | `analysis/mcnemar_share34.csv`, `holm_sensitivity.csv`, `cluster_bootstrap.csv`, `rho_ci.csv` |

## Figures

![Calibration](figures/figure_calibration_crossmodel.png)
![Distribution](figures/figure_distribution_crossmodel.png)
![Bias per category](figures/figure_bias_per_category_grouped.png)
![Within-domain distribution](figures/figure_within_domain_distribution.png)
![Within-domain calibration](figures/figure_within_domain_calibration.png)

Regenerate with `python3 analysis/plot_bias_figures.py` (no LLM run). The pipeline figure (Figure 1) is embedded in the PDF; its source file is not in this repository.

`figures/` also stores auxiliary CSV outputs from `review_controls.ipynb` and
`within_domain_figures_v2-2.ipynb` (factorial controls, coverage-risk, parser audits,
Mistral fractional-sensitivity tables). They are supporting analyses, not the source of
the final Tables 5–11. In particular, `variants_bracket_p1.csv` is not Table 11:
variant b3 emits bare digits, so a bracket-only parser records n = 0 there; use
`analysis/faseb_metrics.csv` (b3 parsed with P1→P2) for the paper numbers.

## Reproducibility Status

- **Included:** 25 main/masked prediction files, 40 Fase B prediction cells, 28 reviewer-control prediction files, 35 auxiliary control CSVs, environment traces, all analysis CSVs, and the scripts that regenerate them.
- **Not included:** raw datasets (`dataset raw/`), the `preprocessed/` evaluation sets, and the pipeline-figure source.
- **CPU-only:** parser audits, paired tests, baselines that read saved predictions, McNemar, Holm/BH, cluster bootstrap, ρ CIs, Fase B metrics.
- **GPU-only:** re-running LLM inference from scratch (Colab T4, 4-bit NF4).
- **Known limits:** stored outputs are capped at 200 characters, so “no digit” counts are an upper bound; 4-bit NF4 kernels are not bit-reproducible across GPUs, so one greedy run per cell is reported.

## Caveats

- MovieLens demographics (gender/age/occupation) are used as input metadata only; no group-level fairness claim is made.
- `review_controls.ipynb` and `within_domain_figures_v2-2.ipynb` are auxiliary revision notebooks; they are not required to reproduce the final tables.
- Full reproducibility details: [`analysis/README.md`](analysis/README.md), [`fase_b/README.md`](fase_b/README.md).

## License

- **Code:** MIT — see [`LICENSE`](LICENSE).
- **Paper and documentation:** CC BY 4.0 — see [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0).
- **Third-party data:** the `preprocessed/` review text is not redistributed; see [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md).

## Citation

```bibtex
@software{bias-reliability-openweight-llms,
  author    = {Fithri, Kafiyatul and Akbar, Yoan Amri and Sunaryono, Dwi and Amaliah, Bilqis},
  title     = {Bias and Reliability of Open-Weight LLMs in Rating Prediction Across Domains
               Using Text-Rich and Metadata-Only Inputs},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24663661},
  url       = {https://doi.org/10.5281/zenodo.24663661}
}
```

For all versions, use the concept DOI: [10.5281/zenodo.24663660](https://doi.org/10.5281/zenodo.24663660).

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
