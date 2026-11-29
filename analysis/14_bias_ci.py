"""Step 14 - bootstrap 95% CIs for mean bias in every main/masked cell.

Table 6 (main) and Table 9 (masked) report a 95% bootstrap interval around mean
bias (prediction - truth). The point estimates already live in
`parser_sensitivity.csv` / `calibration.csv`; this script stores the intervals
so the table columns can be checked directly from a CSV.

Policy:
  main text-rich + MovieLens : p1_then_p2
  masked                     : bracket_then_p1 (final paper rule)
"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, boot_ci  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.dirname(__file__)

MODELS = {
    "Qwen2.5-7B": "qwen25_7b_instruct",
    "Llama-3.1-8B": "llama_31_8b_instruct",
    "Mistral-7B": "mistral_7b_instruct_v03",
    "Qwen2.5-14B": "qwen25_14b_instruct",
    "Dolphin3.0-8B": "dolphin30_llama31_8b",
}

CELLS = [
    ("movielens", "metadata", "p1_then_p2"),
    ("amazon", "text_rich", "p1_then_p2"),
    ("yelp", "text_rich", "p1_then_p2"),
    ("amazon_masked", "masked", "bracket_then_p1"),
    ("yelp_masked", "masked", "bracket_then_p1"),
]

rows = []
for label, slug in MODELS.items():
    for dataset, condition, mode in CELLS:
        path = os.path.join(RES, f"predictions_{dataset}_{slug}.csv")
        d = pd.read_csv(path)
        pred = d.raw.map(lambda t: parse(t, mode))
        ok = pred.notna()
        err = (pred[ok] - d.true_rating[ok]).to_numpy(dtype=float)
        lo, hi = boot_ci(err, n_boot=5000, seed=42)
        rows.append(dict(model=label, dataset=dataset, condition=condition,
                         parser=mode, n=int(len(err)), bias=float(err.mean()),
                         ci_lo=lo, ci_hi=hi))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "bias_ci.csv"), index=False)
print(out.round(4).to_string(index=False))
