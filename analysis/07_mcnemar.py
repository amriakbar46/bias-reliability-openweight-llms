"""Step 7 - exact McNemar on the {3,4} share shift (report S3, plan item A1).

Answer added to review question S3: is the mid-scale compression ({3,4} share)
statistically distinguishable between the text-rich and masked conditions, or only
descriptively larger? McNemar over identical items, exact binomial on the discordants:
  b = text in {3,4} & masked out, c = masked in {3,4} & text out.
Final parser pairing = text-rich p1_then_p2, masked bracket_then_p1 (mirrors Table 10);
strict_p1 and p1_then_p2 are kept as sensitivity.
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
FAM_ALPHA = 0.05 / 10  # within-domain family


def load(dom, slug, mode):
    d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
    d["pred"] = d.raw.map(lambda t: parse(t, mode))
    return d[["index", "true_rating", "pred"]].copy()


rows = []
for parser, mode_text, mode_masked in [
    ("bracket_then_p1", "p1_then_p2", "bracket_then_p1"),
    ("strict_p1", "strict_p1", "strict_p1"),
    ("p1_then_p2_legacy", "p1_then_p2", "p1_then_p2"),
]:
    for label, slug in MODELS.items():
        for dom in ["amazon", "yelp"]:
            a = load(dom, slug, mode_text)  # text-rich
            b = load(dom + "_masked", slug, mode_masked)  # masked
            m = a.merge(b, on="index", suffixes=("_t", "_m"))
            assert np.array_equal(m.true_rating_t.to_numpy(),
                                  m.true_rating_m.to_numpy()), f"row mismatch {dom} {label}"
            m = m.dropna(subset=["pred_t", "pred_m"])
            in_t = m.pred_t.between(3, 4).to_numpy()
            in_m = m.pred_m.between(3, 4).to_numpy()
            disc_text_only = int((in_t & ~in_m).sum())   # text in {3,4}, masked elsewhere
            disc_masked_only = int((~in_t & in_m).sum())  # masked in {3,4}, text elsewhere
            if disc_text_only + disc_masked_only:
                p = float(stats.binomtest(disc_text_only, disc_text_only + disc_masked_only,
                                          0.5, alternative="two-sided").pvalue)
            else:
                p = 1.0
            rows.append(dict(parser=parser, model=label, domain=dom, n=len(m),
                             in34_text=float(in_t.mean()), in34_masked=float(in_m.mean()),
                             disc_text_only=disc_text_only,
                             disc_masked_only=disc_masked_only, p_exact=p))

df = pd.DataFrame(rows)
df["sig_bonf"] = df.p_exact < FAM_ALPHA
df.to_csv(os.path.join(OUT, "mcnemar_share34.csv"), index=False)

pd.set_option("display.width", 220)
for parser in ["bracket_then_p1", "strict_p1", "p1_then_p2_legacy"]:
    sel = df[df.parser == parser]
    print(f"\n=== McNemar exact, {parser} (family alpha = 0.05/10 = {FAM_ALPHA}) ===")
    print(sel[["model", "domain", "n", "in34_text", "in34_masked", "disc_text_only",
               "disc_masked_only", "p_exact", "sig_bonf"]]
          .round(4).to_string(index=False))
