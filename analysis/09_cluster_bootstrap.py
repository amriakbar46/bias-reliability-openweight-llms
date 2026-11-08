"""Step 9 - user-clustered vs item-level bootstrap CIs for MAE and bias (5.3, A3).

Reviewer concern: the 1,500 rows per dataset were sampled at the review level, so
repeated users (and repeated items) come from shared units; plain pairs-bootstrap
CIs may be too narrow. We resample clusters - user_id (primary, as suggested) and
the natural item key (product_id / business_id / movie_id) - and compare CI widths
against the item-level pairs bootstrap. Metrics: MAE (abs err) and bias (pred-t).
B = 4,000 resamples (matching the published delta-MAE CI scale), alpha = .05.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, boot_ci  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
PRE = os.path.join(ROOT, "preprocessed")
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

DATASETS = {
    "amazon": ("amazon_1500.csv", "product_id", "text_rich", "p1_then_p2"),
    "yelp": ("yelp_1500.csv", "business_id", "text_rich", "p1_then_p2"),
    "amazon_masked": ("amazon_masked_1500.csv", "product_id", "masked", "strict_p1"),
    "yelp_masked": ("yelp_masked_1500.csv", "business_id", "masked", "strict_p1"),
    "movielens": ("movielens_1500.csv", "movie_id", "metadata", "p1_then_p2"),
}

# masked bases must be the identical underlying rows as the text bases
for dom in ["amazon", "yelp"]:
    a = pd.read_csv(os.path.join(PRE, DATASETS[dom][0]))
    b = pd.read_csv(os.path.join(PRE, DATASETS[dom + "_masked"][0]))
    for col in ["user_id", DATASETS[dom][1], "rating"]:
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy()), \
            f"masked identity mismatch {dom}.{col}"
print("masked/base identity check passed (amazon, yelp)")


def cluster_ci(x, codes, sizes, seed=42):
    """Percentile CI of the mean under cluster resampling (exact via sums trick)."""
    g = len(sizes)
    sums = np.bincount(codes, weights=x, minlength=g)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(B, g))
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    return float(lo), float(hi)


def multi_frac(sizes):
    """Share of rows belonging to a cluster with >= 2 rows."""
    sizes = np.asarray(sizes)
    return float(sizes[sizes >= 2].sum() / sizes.sum())


rows = []
for label, slug in MODELS.items():
    for dom, (fname, item_col, cond, mode) in DATASETS.items():
        base = pd.read_csv(os.path.join(PRE, fname))
        d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
        d = d.sort_values("index")
        assert np.array_equal(d.true_rating.to_numpy(float), base.rating.to_numpy(float)), \
            f"positional join failed for {dom}/{label}"
        d["_pred"] = d.raw.map(lambda t: parse(t, mode))
        d = d.dropna(subset=["_pred"])
        pos = d.index.to_numpy(int)  # pandas index == row position in base, sorted by 'index'
        t = d.true_rating.to_numpy(float)
        err = d._pred.to_numpy(float) - t

        u_codes = pd.factorize(base.iloc[pos].user_id.to_numpy())[0]
        i_codes = pd.factorize(base.iloc[pos][item_col].to_numpy())[0]
        u_sizes = np.bincount(u_codes)
        i_sizes = np.bincount(i_codes)

        for metric, vals in (("mae", np.abs(err)), ("bias", err)):
            est = float(vals.mean())
            lo, hi = boot_ci(vals, n_boot=B, seed=42)
            lu, hiu = cluster_ci(vals, u_codes, u_sizes)
            li, hii = cluster_ci(vals, i_codes, i_sizes)
            rows.append(dict(
                model=label, dataset=dom, condition=cond, parser=mode, metric=metric,
                n=len(vals), n_clusters_user=len(u_sizes), n_clusters_item=len(i_sizes),
                multi_frac_user=multi_frac(u_sizes), multi_frac_item=multi_frac(i_sizes),
                est=est, ci_item_lo=lo, ci_item_hi=hi,
                ci_user_lo=lu, ci_user_hi=hiu,
                ci_itemkey_lo=li, ci_itemkey_hi=hii))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "cluster_bootstrap.csv"), index=False)

pd.set_option("display.width", 240)
for metric in ["mae", "bias"]:
    sel = df[df.metric == metric].copy()
    print(f"\n=== {metric}: item-level pairs CI vs user-clustered CI vs item-key clustered CI ===")
    print(sel[["model", "dataset", "condition", "n", "n_clusters_user",
               "multi_frac_user", "est",
               "ci_item_lo", "ci_item_hi", "ci_user_lo", "ci_user_hi",
               "ci_itemkey_lo", "ci_itemkey_hi"]]
          .round(4).to_string(index=False))
