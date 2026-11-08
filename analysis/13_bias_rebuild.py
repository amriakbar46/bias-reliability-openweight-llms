"""Step 13 - rebuild bias analysis relative to optimal constants (report M3/R3, no LLM run)."""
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


def main():
    bias_rows = []
    cat_rows = []
    cal_rows = []

    for dom, fname in PRE_FILE.items():
        p = pd.read_csv(os.path.join(PRE, fname))
        y = p["rating"].to_numpy(dtype=float)
        cat = p[CAT[dom]].astype(str).to_numpy()
        gmedian = float(np.median(y))
        gmean_rounded = float(round(y.mean()))

        for label, slug in MODELS.items():
            d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{slug}.csv"))
            pred = d["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
            ok = pred.notna()
            t = d.loc[ok, "true_rating"].astype(float).to_numpy()
            pr = pred[ok].astype(float).to_numpy()
            cats = cat[ok.to_numpy()]
            m = metrics(t, pr)

            bias_rows.append(dict(
                model=label, dataset=dom, n=int(len(t)),
                mae=m["mae"], bias=m["bias"],
                mean_pred=float(np.mean(pr)), mean_true=float(np.mean(t)),
                global_median=gmedian, global_mean_rounded=gmean_rounded,
                bias_vs_median=float(np.mean(pr) - gmedian),
                bias_vs_rounded_mean=float(np.mean(pr) - gmean_rounded),
                skill_vs_median=float(1 - m["mae"] / np.mean(np.abs(t - gmedian))),
                skill_vs_rounded_mean=float(1 - m["mae"] / np.mean(np.abs(t - gmean_rounded))),
                share34=m["share34"],
            ))

            for c in sorted(set(cats)):
                mask = cats == c
                if mask.sum() == 0:
                    continue
                tc = t[mask]; prc = pr[mask]
                cat_median = float(np.median(tc))
                cat_rows.append(dict(
                    model=label, dataset=dom, category=c, n=int(mask.sum()),
                    mean_true=float(np.mean(tc)), mean_pred=float(np.mean(prc)),
                    bias=float(np.mean(prc - tc)),
                    bias_vs_cat_median=float(np.mean(prc) - cat_median),
                ))

            for r in range(1, 6):
                mask = pr == r
                if mask.sum() == 0:
                    continue
                cal_rows.append(dict(
                    model=label, dataset=dom, pred_rating=int(r), n=int(mask.sum()),
                    mean_true=float(np.mean(t[mask])),
                    mean_pred=float(np.mean(pr[mask])),
                ))

        # baseline constants per dataset
        bias_rows.append(dict(
            model="CONSTANT (median)", dataset=dom, n=len(y),
            mae=float(np.mean(np.abs(y - gmedian))), bias=float(gmedian - y.mean()),
            mean_pred=gmedian, mean_true=float(y.mean()),
            global_median=gmedian, global_mean_rounded=gmean_rounded,
            bias_vs_median=0.0, bias_vs_rounded_mean=float(gmedian - gmean_rounded),
            skill_vs_median=0.0,
            skill_vs_rounded_mean=float(1 - np.mean(np.abs(y - gmedian)) / np.mean(np.abs(y - gmean_rounded))),
            share34=float(np.mean((gmedian >= 3) & (gmedian <= 4))),
        ))

        bias_rows.append(dict(
            model="CONSTANT (rounded mean)", dataset=dom, n=len(y),
            mae=float(np.mean(np.abs(y - gmean_rounded))), bias=float(gmean_rounded - y.mean()),
            mean_pred=gmean_rounded, mean_true=float(y.mean()),
            global_median=gmedian, global_mean_rounded=gmean_rounded,
            bias_vs_median=float(gmean_rounded - gmedian),
            bias_vs_rounded_mean=0.0,
            skill_vs_median=float(1 - np.mean(np.abs(y - gmean_rounded)) / np.mean(np.abs(y - gmedian))),
            skill_vs_rounded_mean=0.0,
            share34=float(np.mean((gmean_rounded >= 3) & (gmean_rounded <= 4))),
        ))

        # per-category baseline (median) for reference
        for c in sorted(set(cat)):
            mask = cat == c
            if mask.sum() == 0:
                continue
            yc = y[mask]
            cat_rows.append(dict(
                model="CONSTANT (cat median)", dataset=dom, category=c, n=int(mask.sum()),
                mean_true=float(np.mean(yc)), mean_pred=float(np.median(yc)),
                bias=float(np.median(yc) - np.mean(yc)),
                bias_vs_cat_median=0.0,
            ))

    pd.DataFrame(bias_rows).to_csv(os.path.join(OUT, "bias_rebuild.csv"), index=False)
    pd.DataFrame(cat_rows).to_csv(os.path.join(OUT, "bias_percategory.csv"), index=False)
    pd.DataFrame(cal_rows).to_csv(os.path.join(OUT, "calibration_y_given_yhat.csv"), index=False)

    print("done; rows:", len(bias_rows), len(cat_rows), len(cal_rows))


if __name__ == "__main__":
    main()
