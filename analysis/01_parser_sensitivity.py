"""Step 1 - parser sensitivity of the masking experiment (closes report item M1/S1)."""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse, failure_reason, metrics  # noqa: E402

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
MODES = ["strict_p1", "p1_then_p2", "bracket_then_p1", "bracket", "conservative"]

rows, reasons, valid = [], [], []

for label, slug in MODELS.items():
    for dom in ["amazon", "yelp"]:
        f = os.path.join(RES, f"predictions_{dom}_masked_{slug}.csv")
        d = pd.read_csv(f)
        base = dict(model=label, domain=dom, n_total=len(d),
                    n_stored_ok=int(d.parse_ok.sum()))
        for m in MODES:
            pred = d.raw.map(lambda t: parse(t, m))
            mt = metrics(d.true_rating, pred)
            rows.append({**base, "parser": m, **mt,
                         "n_fail": int(mt["n"] and len(d) - mt["n"])})
        # failure reasons under strict P1
        rc = d.raw.map(failure_reason).value_counts().to_dict()
        reasons.append({**base, **{f"fail_{k}": int(v) for k, v in rc.items()}})
        # recovered by each relaxed parser
        strict = d.raw.map(lambda t: parse(t, "strict_p1"))
        for m in ["p1_then_p2", "bracket_then_p1", "bracket", "conservative"]:
            pred = d.raw.map(lambda t: parse(t, m))
            valid.append({**base, "parser": m,
                          "recovered": int(((strict.isna()) & (pred.notna())).sum())})

sens = pd.DataFrame(rows)
sens.to_csv(os.path.join(OUT, "parser_sensitivity.csv"), index=False)
pd.DataFrame(reasons).fillna(0).to_csv(os.path.join(OUT, "parser_failure_reasons.csv"), index=False)
pd.DataFrame(valid).to_csv(os.path.join(OUT, "parser_recovered.csv"), index=False)

# --- validation: does p1_then_p2 reproduce the stored main-experiment predictions? ---
chk = []
for label, slug in MODELS.items():
    for dom in ["amazon", "yelp", "movielens"]:
        f = os.path.join(RES, f"predictions_{dom}_{slug}.csv")
        d = pd.read_csv(f)
        pred = d.raw.map(lambda t: parse(t, "p1_then_p2"))
        both = pred.notna() & d.pred_rating.notna()
        mismatch = int((pred[both] != d.pred_rating[both]).sum())
        chk.append(dict(model=label, domain=dom, stored_ok=int(d.parse_ok.sum()),
                        reparsed_ok=int(pred.notna().sum()),
                        mismatch_on_both=mismatch))
pd.DataFrame(chk).to_csv(os.path.join(OUT, "parser_validation_main.csv"), index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 100)
print("=== parser sensitivity (masked) ===")
print(sens[["model", "domain", "parser", "n", "mae", "rho", "bias", "share34"]]
      .pivot_table(index=["model", "domain"], columns="parser",
                   values=["n", "mae"]).round(3).to_string())
print("\n=== failure reasons (strict P1) ===")
print(pd.DataFrame(reasons).fillna(0).to_string(index=False))
print("\n=== recovered by relaxed parser ===")
print(pd.DataFrame(valid).pivot_table(index=["model", "domain"], columns="parser",
                                      values="recovered").to_string())
print("\n=== validation on main experiment (should be 0 mismatches) ===")
print(pd.DataFrame(chk).to_string(index=False))
