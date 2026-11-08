"""Step 10 - bootstrap CIs for Spearman rho in the 15 metadata-bearing cells (5.1, A4).

Adds uncertainty to the published point estimates: MovieLens metadata-only cells
(5), masked Amazon/Yelp cells (10). Ranking is tie-corrected via the average-rank
matrix trick (vectorized over resamples), matching scipy's Spearman formula on
integer data. B = 4,000 resamples (same scale as the published delta-MAE CIs).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse  # noqa: E402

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
B = 4000
ALPHA = 0.05

CELLS = [
    ("amazon", "text_rich", "p1_then_p2"),
    ("yelp", "text_rich", "p1_then_p2"),
    ("movielens", "metadata", "p1_then_p2"),
    ("amazon_masked", "masked", "strict_p1"),
    ("yelp_masked", "masked", "strict_p1"),
]


def load(dom, slug, mode):
    d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
    d["pred"] = d.raw.map(lambda t: parse(t, mode))
    d = d.dropna(subset=["pred"])
    return d.true_rating.to_numpy(float), d.pred.to_numpy(float)


def avg_rank_matrix(x):
    """Average ranks of a (B, n) integer matrix with values in {1..5} (ties -> mean rank)."""
    assert x.min() >= 1 and x.max() <= 5, "rank trick assumes integer values 1..5"
    r = np.empty(x.shape, dtype=float)
    for v in range(1, 6):
        le = (x <= v).sum(1)
        lt = (x < v).sum(1)
        eq = le - lt
        rr, cc = np.nonzero(x == v)
        r[rr, cc] = lt[rr] + (eq[rr] + 1) / 2.0
    return r


rows = []
for label, slug in MODELS.items():
    for dom, cond, mode in CELLS:
        t, p = load(dom, slug, mode)
        point = float(stats.spearmanr(t, p).statistic)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(t), size=(B, len(t)))
        r1 = avg_rank_matrix(t[idx])
        r2 = avg_rank_matrix(p[idx])
        r1 -= r1.mean(1, keepdims=True)
        r2 -= r2.mean(1, keepdims=True)
        num = (r1 * r2).sum(1)
        den = np.sqrt((r1 * r1).sum(1) * (r2 * r2).sum(1))
        rho_b = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        n_deg = int(np.isnan(rho_b).sum())
        lo, hi = np.nanquantile(rho_b, [ALPHA / 2, 1 - ALPHA / 2])
        rows.append(dict(model=label, dataset=dom, condition=cond, parser=mode,
                         n=len(t), rho=point, ci_lo=float(lo), ci_hi=float(hi),
                         n_degenerate=n_deg))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "rho_ci.csv"), index=False)

pd.set_option("display.width", 220)
print("=== Spearman rho with bootstrap percentile CIs (B = 4,000, seed 42) ===")
print(df[["model", "dataset", "condition", "n", "rho", "ci_lo", "ci_hi", "n_degenerate"]]
      .round(4).to_string(index=False))
