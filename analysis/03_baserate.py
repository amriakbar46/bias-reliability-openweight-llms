"""Step 3 - base-rate / constant-predictor confound in bias and compression (report M3/S4)."""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, metrics  # noqa: E402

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
PRE_FILE = {"amazon": "amazon_1500.csv", "yelp": "yelp_1500.csv",
            "movielens": "movielens_1500.csv"}
CAT = {"amazon": "category", "yelp": "category", "movielens": "genre"}


def loo_group_mean(values, groups):
    """Leave-one-out group mean: for each row, mean of its group excluding itself."""
    s = pd.Series(values, dtype=float)
    g = pd.Series(groups).astype(str)
    tot = s.groupby(g).transform("sum")
    cnt = s.groupby(g).transform("count")
    return ((tot - s) / (cnt - 1)).to_numpy()


base_rows, cal_rows, conf_rows = [], [], []

for dom, fname in PRE_FILE.items():
    p = pd.read_csv(os.path.join(PRE, fname))
    y = p["rating"].to_numpy(dtype=float)
    cat = p[CAT[dom]].astype(str).to_numpy()

    consts = {
        "rounded_mean_paper": np.full(len(y), round(y.mean())),  # paper's "mean baseline"
        "global_mean": np.full(len(y), y.mean()),
        "global_median": np.full(len(y), np.median(y)),
        "loo_category_mean": loo_group_mean(y, cat),
        "loo_category_median": np.array([
            np.median(np.delete(y[cat == c], np.where(cat == c)[0] == i) if (cat == c).sum() > 1
                      else y[cat == c])
            for i, c in enumerate(cat)]),
    }
    for name, pred in consts.items():
        m = metrics(y, pred)
        base_rows.append(dict(dataset=dom, baseline=name, **m))

    for label, slug in MODELS.items():
        d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
        pred = d.raw.map(lambda t: parse(t, "p1_then_p2"))
        m = metrics(d.true_rating, pred)
        ok = pred.notna().to_numpy()
        slope, intercept = np.polyfit(d.true_rating[ok], pred[ok], 1)
        cal_rows.append(dict(model=label, dataset=dom, **m,
                             slope=float(slope), intercept=float(intercept),
                             mean_pred=float(np.nanmean(pred[ok])),
                             mean_true=float(d.true_rating[ok].mean()),
                             baseline_mean_mae=float(
                                 np.mean(np.abs(d.true_rating[ok] - y.mean()))),
                             skill_vs_mean=float(
                                 1 - m["mae"] / np.mean(np.abs(d.true_rating[ok] - y.mean())))))
        # 5x5 confusion, long format
        t = d.true_rating[ok].astype(int).to_numpy()
        pr = pred[ok].astype(int).to_numpy()
        for tv in range(1, 6):
            for pv in range(1, 6):
                conf_rows.append(dict(model=label, dataset=dom, true=tv, pred=pv,
                                      n=int(((t == tv) & (pr == pv)).sum()),
                                      share_of_true=float(((t == tv) & (pr == pv)).sum() /
                                                          max((t == tv).sum(), 1))))

base = pd.DataFrame(base_rows)
cal = pd.DataFrame(cal_rows)
conf = pd.DataFrame(conf_rows)
base.to_csv(os.path.join(OUT, "baserate_baselines.csv"), index=False)
cal.to_csv(os.path.join(OUT, "calibration.csv"), index=False)
conf.to_csv(os.path.join(OUT, "confusion_long.csv"), index=False)

pd.set_option("display.width", 220)
print("=== constant baselines (MAE) ===")
print(base.pivot_table(index="dataset", columns="baseline", values="mae").round(3).to_string())
print("\n=== per-cell bias vs base rate and shrinkage ===")
print(cal[["model", "dataset", "mae", "bias", "mean_pred", "mean_true", "slope",
           "baseline_mean_mae", "skill_vs_mean"]].round(3).to_string(index=False))
print("\n=== share of predictions in 3-4 ===")
print(cal.pivot_table(index="model", columns="dataset", values="share34").round(3).to_string())
