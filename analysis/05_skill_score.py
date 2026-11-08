"""Step 5 - normalized skill score with bootstrap CI, comparable across designs (report M5/S6)."""
import os
import sys
import numpy as np
import pandas as pd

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
CELLS = [(m, d) for m in MODELS for d in ["amazon", "yelp", "movielens"]]
CELLS += [(m, d + "_masked") for m in MODELS for d in ["amazon", "yelp"]]


def skill_ci(true, pred, n_boot=4000, seed=42):
    ok = ~np.isnan(pred)
    t, p = true[ok], pred[ok]
    const = np.full(len(t), round(true.mean()))
    base = np.abs(t - const).mean()
    skill = 1 - np.abs(p - t).mean() / base
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(n_boot, len(t)))
    boots = []
    for b in idx:
        tb, pb = t[b], p[b]
        cb = np.abs(tb - round(true.mean())).mean()
        boots.append(1 - np.abs(pb - tb).mean() / cb)
    return float(skill), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


rows = []
for label, slug in MODELS.items():
    for dom in ["amazon", "yelp", "movielens", "amazon_masked", "yelp_masked"]:
        d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
        pred = d.raw.map(lambda t: parse(t, "p1_then_p2")).to_numpy(dtype=float)
        true = d.true_rating.to_numpy(dtype=float)
        s, lo, hi = skill_ci(true, pred)
        rows.append(dict(model=label, cell=dom, n=int((~np.isnan(pred)).sum()),
                         skill=s, skill_lo=lo, skill_hi=hi))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "skill_scores.csv"), index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
