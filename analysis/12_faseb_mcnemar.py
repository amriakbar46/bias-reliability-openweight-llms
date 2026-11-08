"""Step 12 - exact McNemar on {3,4} share: each Fase B variant vs b1_budget200.

Paired by construction (identical 1,500 rows, order, true ratings). Common parser
p1_then_p2 is used for all variants so that b3_constrained (single-digit output)
is scored on the same footing as the others. Discordants:
  b = b1 in {3,4} & variant out, c = variant in {3,4} & b1 out.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "fase 05")
OUT = os.path.dirname(__file__)

MODELS = {
    "Qwen2.5-7B": "qwen25_7b_instruct",
    "Llama-3.1-8B": "llama_31_8b_instruct",
    "Mistral-7B": "mistral_7b_instruct_v03",
    "Qwen2.5-14B": "qwen25_14b_instruct",
    "Dolphin3.0-8B": "dolphin30_llama31_8b",
}
VARIANTS = ["b2_neutral", "b3_constrained", "b4_fewshot"]
DATASETS = {"amazon": "amazon_masked", "yelp": "yelp_masked"}


def load(dsname, slug, variant):
    p = os.path.join(RES, f"predictions_{dsname}_{slug}__{variant}.csv")
    d = pd.read_csv(p)
    d["pred"] = d["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
    return d[["index", "true_rating", "pred"]].copy()


def main():
    rows = []
    for vname in VARIANTS:
        for label, slug in MODELS.items():
            for dom, dsname in DATASETS.items():
                a = load(dsname, slug, "b1_budget200")
                b = load(dsname, slug, vname)
                m = a.merge(b, on="index", suffixes=("_b1", f"_{vname}"))
                assert np.array_equal(m.true_rating_b1.to_numpy(),
                                     m.true_rating_b1.to_numpy())
                colv = f"pred_{vname}"
                m = m.dropna(subset=["pred_b1", colv])
                in_b1 = m.pred_b1.between(3, 4).to_numpy()
                in_v = m[colv].between(3, 4).to_numpy()
                disc_b1_only = int((in_b1 & ~in_v).sum())
                disc_v_only = int((~in_b1 & in_v).sum())
                n_disc = disc_b1_only + disc_v_only
                p = (float(stats.binomtest(disc_b1_only, n_disc, 0.5,
                                           alternative="two-sided").pvalue)
                     if n_disc else 1.0)
                rows.append(dict(variant=vname, model=label, domain=dom, n_common=len(m),
                                 share34_b1=float(in_b1.mean()),
                                 share34_variant=float(in_v.mean()),
                                 disc_b1_only=disc_b1_only,
                                 disc_variant_only=disc_v_only,
                                 p_exact=p))

    df = pd.DataFrame(rows)
    df["sig_bonf_005_15"] = df.p_exact < (0.05 / 15)
    df.to_csv(os.path.join(OUT, "faseb_mcnemar.csv"), index=False)

    print("=== Fase B McNemar on {3,4} share vs b1_budget200 (p1_then_p2) ===")
    print(df[["variant", "model", "domain", "n_common", "share34_b1",
              "share34_variant", "disc_b1_only", "disc_variant_only", "p_exact",
              "sig_bonf_005_15"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
