# Phase B (Fase B) — Prompt-Variant Protocol (masked; no new inference before GPU)

Addresses M6/Q5 (prompt confound) and M1/Q1 (truncation budget). The conventions are
inherited exactly from `04d_masked_inference.ipynb`, so the old and new runs can be paired
index-by-index (identical rows, seed, order, and columns).

## One-factor design (4 runs)

| Run | Change vs. the other conditions | Isolation | Size |
|---|---|---|---|
| `b1_budget200` | exact B′ text; `max_new_tokens` 50→200 | budget/truncation effect (M1/Q1) | 15,000 |
| `b2_neutral` | B′ text without the phrase "based on **metadata**" | condition priming (M6) | 15,000 |
| `b3_constrained` | final instruction → "Reply with exactly one digit… nothing else" | format/truncation failure | 15,000 |
| `b4_fewshot` | 3 examples (metadata → Rating: N) outside the 1,500 eval rows | in-context lift | 15,000 |

Locked protocol decisions:

1. **All Phase B runs use `max_new_tokens=200`**, so variants are compared against
   `b1_budget200` (not against the old 50-token run); wording effects are therefore not
   confounded with truncation.
2. **b4 few-shot is leak-free**: examples are streamed from `dataset raw/`, and any
   `(user_id, product/business)` pair present in the 1,500 evaluation rows is excluded.
   The examples are frozen in `fewshot_examples.json` (seed 42, ratings 1/3/5, no review
   text — masked format), with a printed sha256 for the reproducibility paragraph.
   Locked hash: `33eed8c4cb5aca42`; each example stores `audit_ids` (user_id + product/
   business_id) verified to lie OUTSIDE the 1,500 evaluation rows, so leak-freedom can be
   audited independently.
3. **Official parsing remains `analysis/parsers.py`** over the stored `raw` outputs
   (4 rules); regexes inside the inference script are only a quick sanity check.
4. Greedy (`do_sample=False`) + `add_generation_prompt=True` — same as the old runs;
   the NF4 non-bit-reproducibility caveat still applies.

## Execution order (Colab T4)

```bash
# 0) LOCAL, once — already completed and frozen into the notebook
#    (python3 fase_b/make_fewshot_examples.py --datasets amazon yelp)
```

Budget: 4 × 15,000 = **60,000 inferences** (5 models × 2 datasets × 1,500).

All GPU execution goes through **one file**: `05_faseb_variants.ipynb` — at the **project
root**, not in the `fase_b/` folder (the `05` prefix continues the main notebook sequence
01…04d; Colab T4 runtime). The variant registry and few-shot examples are embedded in the
notebook, so there is no need to upload the `fase_b/` folder; only the masked data
(`preprocessed/`, not included — request from the authors) and the model cache in Drive
are needed. Set `VARIANT` from the
`VARIANTS_TO_RUN` list in cell 3 (b1 → b2 → b3 → b4); no data-type edit is needed per
variant. Run **Run All once** — the four variants run sequentially. If Colab disconnects,
Run All again: variants already at 1,500/1,500 are skipped automatically and the remaining
rows resume from the last parts (idempotent, no overwritten files). `05_faseb_inference.py`
was removed — the notebook is the only execution path (no risk of two divergent code
copies). A 5-sample/dataset/model smoke test runs automatically before the full run.
ETA: use the old 50-token masked run as a baseline and scale by roughly 2–4× for 200 tokens.
`b3_constrained` is usually much faster (single-digit output).

## Output

- `results/predictions_<ds>_masked_<tag>__<variant>.csv` — schema plus `pattern_used`,
  `variant`, `max_new_tokens`
- `results/parts_faseb/<variant>/<tag>/<ds>_part_*.csv` — resume shards every 25 rows
  (idempotent); these shards are **not** included in the repo — only the 40 final
  prediction files + 20 environment traces are
- `results/env_versions_faseb_<tag>__<variant>.json` — torch/transformers/etc. versions per run

## Post-run (analysis)

1. Re-run the metric/CI pipeline on the `__<variant>` files: timeline segments 02–10 in
   `analysis/` work on the same column schema; the official comparator is `b1_budget200`.
2. New claims worth adding to the manuscript: (a) whether the masked-vs-constant gap
   persists under neutral wording; (b) what percentage of parse failures disappear under
   b3; (c) whether few-shot lowers metadata-only MAE without dragging bias along.
3. Update `main.tex` M6 (Limitation 5) + letter §2/§7 once the numbers are in.
