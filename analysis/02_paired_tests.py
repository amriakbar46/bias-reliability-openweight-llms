"""Step 2 - paired tests replacing/augmenting the independent Mann-Whitney U (report M2/S2/S3)."""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, boot_ci, paired_rank_biserial  # noqa: E402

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


def load(dom, slug, mode):
    d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
    d["pred"] = d.raw.map(lambda t: parse(t, mode))
    return d[["index", "true_rating", "pred"]].copy()


def paired_row(a, b, label_a, label_b, mode):
    """a, b: DataFrames with index/true_rating/pred on the same items."""
    m = a.merge(b, on="index", suffixes=("_a", "_b"))
    m = m.dropna(subset=["pred_a", "pred_b"])
    ea = (m.pred_a - m.true_rating_a).abs().to_numpy()
    eb = (m.pred_b - m.true_rating_b).abs().to_numpy()
    diff = eb - ea  # positive = b worse
    if len(m) < 10:
        return dict(n=len(m), mae_a=np.nan, mae_b=np.nan, d_mae=np.nan,
                    d_lo=np.nan, d_hi=np.nan, w_p=np.nan, r_rb=np.nan,
                    mwu_p=np.nan)
    w = stats.wilcoxon(ea, eb, zero_method="wilcox", alternative="two-sided")
    lo, hi = boot_ci(diff)
    mwu = stats.mannwhitneyu(ea, eb, alternative="two-sided")
    return dict(n=len(m), mae_a=float(ea.mean()), mae_b=float(eb.mean()),
                d_mae=float(diff.mean()), d_lo=lo, d_hi=hi,
                w_p=float(w.pvalue), r_rb=paired_rank_biserial(diff),
                mwu_p=float(mwu.pvalue))


# ---------- within-domain: text-rich vs masked, identical items ----------
# Final paper rule: text-rich = P1->P2, masked = bracket-then-P1 (no P2 fallback).
# The two legacy rows are kept so the parser-sensitivity story remains auditable.
rows = []
for label, slug in MODELS.items():
    for dom in ["amazon", "yelp"]:
        for parser, mode_text, mode_masked in [
            ("bracket_then_p1", "p1_then_p2", "bracket_then_p1"),
            ("strict_p1", "strict_p1", "strict_p1"),
            ("p1_then_p2_legacy", "p1_then_p2", "p1_then_p2"),
        ]:
            a = load(dom, slug, mode_text)
            b = load(dom + "_masked", slug, mode_masked)
            rows.append(dict(model=label, domain=dom, parser=parser,
                             **paired_row(a, b, "text-rich", "masked", mode_masked)))
within = pd.DataFrame(rows)
within.to_csv(os.path.join(OUT, "paired_within.csv"), index=False)

# ---------- between-model: same items, same condition ----------
rows = []
for dom in ["amazon", "yelp", "movielens"]:
    for mode in ["p1_then_p2"]:
        for i, (la, sa) in enumerate(MODELS.items()):
            for lb, sb in list(MODELS.items())[i + 1:]:
                a = load(dom, sa, mode)
                b = load(dom, sb, mode)
                rows.append(dict(domain=dom, model_a=la, model_b=lb, parser=mode,
                                 **paired_row(a, b, la, lb, mode)))
between = pd.DataFrame(rows)
between.to_csv(os.path.join(OUT, "paired_between_model.csv"), index=False)

# ---------- cross-domain: independent groups (MWU still defensible) ----------
rows = []
for label, slug in MODELS.items():
    for mode in ["p1_then_p2"]:
        am = load("amazon", slug, mode)
        ye = load("yelp", slug, mode)
        ml = load("movielens", slug, mode)
        tr = pd.concat([am, ye], ignore_index=True).dropna(subset=["pred"])
        mt = ml.dropna(subset=["pred"])
        ea = (tr.pred - tr.true_rating).abs().to_numpy()
        eb = (mt.pred - mt.true_rating).abs().to_numpy()
        u = stats.mannwhitneyu(ea, eb, alternative="two-sided")
        diff = ea.mean() - eb.mean()
        rows.append(dict(model=label, parser=mode, n_text=len(ea), n_meta=len(eb),
                         mae_text=float(ea.mean()), mae_meta=float(eb.mean()),
                         d_mae=float(diff), mwu_p=float(u.pvalue)))
cross = pd.DataFrame(rows)
cross.to_csv(os.path.join(OUT, "cross_domain.csv"), index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 100)
print("=== within-domain: paired Wilcoxon (bracket_then_p1, final rule) vs MWU ===")
w = within[within.parser == "bracket_then_p1"]
print(w[["model", "domain", "n", "mae_a", "mae_b", "d_mae", "d_lo", "d_hi",
         "w_p", "r_rb", "mwu_p"]].round(4).to_string(index=False))
print("\n=== within-domain under strict P1 (as published) ===")
ws = within[within.parser == "strict_p1"]
print(ws[["model", "domain", "n", "mae_a", "mae_b", "w_p", "r_rb"]].round(4).to_string(index=False))
print("\n=== between-model paired: contrasts that become significant at 0.0017 ===")
sig = between[(between.w_p < 0.05 / 30) & between.d_mae.notna()]
print(f"{len(sig)} of {len(between)} survive Bonferroni 0.05/30 = 0.0017")
print(sig.sort_values("w_p")[["domain", "model_a", "model_b", "n", "d_mae", "w_p", "r_rb"]]
      .round(5).to_string(index=False))
print("\n=== cross-domain (independent) ===")
print(cross.round(4).to_string(index=False))
