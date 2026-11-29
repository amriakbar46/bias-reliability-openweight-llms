"""Step 8 - Holm and BH sensitivity across the four test families (report 5.4, plan A2).

Question: does any published "significant" claim flip under Holm (FWER, stronger
than Bonferroni under dependence) or BH (FDR)? Families mirror the paper:
  F1 within-domain text vs masked, 10 tests, Wilcoxon, bracket_then_p1 (Table 10)
  F2 between-model per dataset, 30 tests, Wilcoxon (15 reported as significant)
  F3 cross-domain pooled, 5 tests, MWU
  F4 within-model between-dataset, 15 tests, MWU unpaired (recomputed here -
     matches the anchor in Section V-C: weakest contrast Llama Amazon vs Yelp,
     p ~ 1.3e-11)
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


def holm_adj(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    adj = np.empty(m)
    cur = 0.0
    for rank, i in enumerate(np.argsort(p)):  # step-down
        cur = max(cur, min(1.0, (m - rank) * p[i]))
        adj[i] = cur
    return adj


def bh_adj(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    adj = np.empty(m)
    cur = 1.0
    for rank in range(m - 1, -1, -1):  # step-up on ascending order
        i = np.argsort(p)[rank]
        val = m / (rank + 1) * p[i]
        cur = min(cur, max(val, 0.0))
        adj[i] = min(1.0, cur)
    return adj


def family_rows():
    w = pd.read_csv(os.path.join(OUT, "paired_within.csv"))
    w = w[w.parser == "bracket_then_p1"]
    for r in w.itertuples():
        yield "F1_within_10", f"{r.model} | {r.domain} text vs masked (Wilcoxon)", r.w_p
    bt = pd.read_csv(os.path.join(OUT, "paired_between_model.csv"))
    for r in bt.itertuples():
        yield "F2_between_model_30", f"{r.domain} | {r.model_a} vs {r.model_b} (Wilcoxon)", r.w_p
    cd = pd.read_csv(os.path.join(OUT, "cross_domain.csv"))
    for r in cd.itertuples():
        yield "F3_cross_pooled_5", f"{r.model} | text-rich pooled vs MovieLens (MWU)", r.mwu_p
    for label, slug in MODELS.items():
        err = {}
        for dom in ["amazon", "yelp", "movielens"]:
            d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
            d["pred"] = d.raw.map(lambda t: parse(t, "p1_then_p2"))
            d = d.dropna(subset=["pred"])
            err[dom] = (d.pred - d.true_rating).abs().to_numpy()
        for da, db in [("amazon", "yelp"), ("amazon", "movielens"), ("yelp", "movielens")]:
            u = stats.mannwhitneyu(err[da], err[db], alternative="two-sided")
            yield "F4_between_dataset_15", f"{label} | {da} vs {db} (MWU unpaired)", float(u.pvalue)


rows = list(family_rows())
df = pd.DataFrame(rows, columns=["family", "contrast", "p"])
for fam in df.family.unique():  # pandas-3-safe per-family adjustment
    mask = df.family == fam
    df.loc[mask, "p_holm"] = holm_adj(df.loc[mask, "p"].to_numpy())
    df.loc[mask, "p_bh"] = bh_adj(df.loc[mask, "p"].to_numpy())
df["bonf_alpha"] = df.family.map({
    "F1_within_10": 0.05 / 10,
    "F2_between_model_30": 0.05 / 30,
    "F3_cross_pooled_5": 0.05 / 5,
    "F4_between_dataset_15": 0.05 / 15,
})
df["sig_bonf"] = df.p < df.bonf_alpha
df["sig_holm"] = df.p_holm < 0.05
df["sig_bh"] = df.p_bh < 0.05
df.to_csv(os.path.join(OUT, "holm_sensitivity.csv"), index=False)

anchor = df[(df.family == "F4_between_dataset_15")
            & (df.contrast.str.startswith("Llama"))
            & (df.contrast.str.contains("amazon vs yelp"))]
print(f"anchor check: Llama amazon-vs-yelp p = {anchor.p.iloc[0]:.3e} "
      f"(paper says 1.3e-11)")

pd.set_option("display.width", 240)
print("\n=== rejection counts per family ===")
summary = df.groupby("family").agg(
    m=("p", "size"), bonf=("sig_bonf", "sum"),
    holm=("sig_holm", "sum"), bh=("sig_bh", "sum"))
print(summary.to_string())

flips = df[(df.sig_bonf != df.sig_holm) | (df.sig_bonf != df.sig_bh)]
print(f"\n=== contrasts whose verdict flips between methods: {len(flips)} ===")
if len(flips):
    print(flips[["family", "contrast", "p", "p_holm", "p_bh",
                 "sig_bonf", "sig_holm", "sig_bh"]].to_string(index=False))
