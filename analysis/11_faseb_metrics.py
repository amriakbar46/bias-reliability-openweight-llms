"""Step 11 - official metrics for the Fase B prompt-variant runs (report M6/Q5).

Reads results/fase 05/predictions_*__<variant>.csv (40 files) and re-parses the
stored raw output under the four rules in parsers.py. One row per
(variant, model, dataset, parser). Also writes per-cell failure-reason counts.
"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, metrics, failure_reason  # noqa: E402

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
VARIANTS = ["b1_budget200", "b2_neutral", "b3_constrained", "b4_fewshot"]
PARSERS = ["strict_p1", "p1_then_p2", "bracket", "conservative"]
DATASETS = {"amazon": "amazon_masked", "yelp": "yelp_masked"}


def main():
    metric_rows = []
    reason_rows = []
    for vname in VARIANTS:
        for label, slug in MODELS.items():
            for dom, dsname in DATASETS.items():
                path = os.path.join(RES, f"predictions_{dsname}_{slug}__{vname}.csv")
                df = pd.read_csv(path)
                true = df["true_rating"].tolist()
                raws = df["raw"].astype(str).tolist()
                n_total = len(df)
                cap200 = int((df["raw"].astype(str).str.len() == 200).sum())
                # failure-reason counts (strict P1 failures only)
                reasons = {"no_digit": 0, "bracket_only": 0, "other_digit": 0, "empty": 0}
                for r in raws:
                    if parse(r, "strict_p1") is None:
                        reasons[failure_reason(r)] = reasons.get(failure_reason(r), 0) + 1
                reason_rows.append(dict(variant=vname, model=label, domain=dom,
                                       n_total=n_total, cap200=cap200, **reasons))
                for pname in PARSERS:
                    preds = [parse(r, pname) for r in raws]
                    m = metrics(true, preds)
                    metric_rows.append(dict(variant=vname, model=label, domain=dom,
                                           parser=pname, n_total=n_total, cap200=cap200, **m))

    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(os.path.join(OUT, "faseb_metrics.csv"), index=False)

    rdf = pd.DataFrame(reason_rows)
    rdf.to_csv(os.path.join(OUT, "faseb_failure_reasons.csv"), index=False)

    # console summary: bracket parse (primary comparable rule) per variant
    print("=== Fase B — bracket parse (n / MAE / share34) ===")
    sub = mdf[mdf.parser == "bracket"][["variant", "model", "domain", "n", "mae", "share34"]]
    print(sub.round(3).to_string(index=False))
    print("\n=== no-digit counts (strict P1 failures) ===")
    print(rdf[["variant", "model", "domain", "no_digit", "cap200"]].to_string(index=False))


if __name__ == "__main__":
    main()
