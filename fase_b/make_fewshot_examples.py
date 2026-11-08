"""Bekukan 3 contoh few-shot per dataset (rating 1/3/5) dari LUAR 1.500 eval rows.

Sumber: streaming `dataset raw/` (JSONL/JSON-line), pasangan (user_id, product_id/business_id)
yang ada di preprocessed/*_1500.csv DIKECUALIKAN (leak-free). Output: fase_b/fewshot_examples.json
deterministik (seed 42), berisi fields persis seperti prompt masked + rating; TANPA teks review.

Jalan: python3 fase_b/make_fewshot_examples.py --datasets amazon yelp
       (Yelp membaca yelp_academic_dataset_review.json ±5 GB — streaming, ±1–2 menit)
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP = os.path.join(ROOT, "preprocessed")
RAW = os.path.join(ROOT, "dataset raw")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fewshot_examples.json")
SEED = 42
CLASSES = (1, 3, 5)          # contoh yang representatif: satu per rating
BUFFER_PER_CLASS = 2_000     # reservoir buffer per kelas rating
REVIEW_LEN_MIN = 30          # cermin filter preprocessing (Amazon/Yelp)


def eval_pairs(dataset: str, key: str) -> set:
    import pandas as pd
    df = pd.read_csv(os.path.join(PREP, f"{dataset}_1500.csv"))
    return set(zip(df["user_id"].astype(str), df[key].astype(str)))


def amazon_candidates(pairs) -> list:
    import pandas as pd
    asin2title = pd.read_csv(os.path.join(PREP, "meta_mapping", "asin2title.csv"))
    names = dict(zip(asin2title["product_id"].astype(str), asin2title["product_name"].astype(str)))
    rows = {c: [] for c in CLASSES}
    rng = random.Random(SEED)
    files = sorted(glob.glob(os.path.join(RAW, "amazon", "*.jsonl")))
    assert files, f"raw amazon jsonl tidak ditemukan: {files}"
    for path in files:
        buffer_full = False
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rating = rec.get("rating") or rec.get("overall")
                if not rating or int(rating) not in CLASSES:
                    continue
                pid = rec.get("asin") or rec.get("product_id")
                if not pid:
                    continue
                txt = rec.get("reviewText") or rec.get("text") or ""
                if len(txt) < REVIEW_LEN_MIN:
                    continue
                uid, pid = str(rec["user_id"]), str(pid)
                if (uid, pid) in pairs:
                    continue  # ada di 1.500 eval → exclude
                name = names.get(pid)
                if not name or not name.strip():
                    continue
                buf = rows[int(rating)]
                if len(buf) < BUFFER_PER_CLASS:
                    buf.append({"fields": {"Product": name, "Category": str(rec.get("category") or "")},
                                "rating": int(rating),
                                "ids": {"user_id": uid, "product_id": pid}})
                if all(len(rows[c]) >= BUFFER_PER_CLASS for c in CLASSES):
                    buffer_full = True
                    break  # streaming early-exit: buffer penuh → deterministik, sama dgn scan penuh
        if buffer_full:
            break  # buffer penuh → stop antar-file
    return _pick(rows, rng)


def yelp_candidates(pairs) -> list:
    import pandas as pd
    b2m = pd.read_csv(os.path.join(PREP, "meta_mapping", "business2meta.csv"))
    meta = {str(r.business_id): r for r in b2m.itertuples(index=False) if isinstance(r.business_id, str)}
    # kategori = first-listed dari file bisnis (mirror konvensi 'first-listed' di naskah)
    cat_of = {}
    biz_path = os.path.join(RAW, "yelp", "Yelp-JSON", "Yelp JSON", "yelp_dataset",
                            "yelp_academic_dataset_business.json")
    if not os.path.exists(biz_path):
        alt = os.path.join(RAW, "yelp", "Yelp-JSON", "Yelp JSON", "yelp_academic_dataset_business.json")
        biz_path = alt if os.path.exists(alt) else biz_path
    if os.path.exists(biz_path):
        with open(biz_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cats = rec.get("categories") or ""
                cat_of[str(rec["business_id"])] = cats.split(";")[0].strip() if cats else ""
    rows = {c: [] for c in CLASSES}
    rng = random.Random(SEED)
    review_path = os.path.join(RAW, "yelp", "Yelp-JSON", "Yelp JSON", "yelp_dataset",
                               "yelp_academic_dataset_review.json")
    assert os.path.exists(review_path), f"tidak ada: {review_path}"
    with open(review_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            # file JSON-line besar: (streaming) baris-per-baris, tanpa muat ke RAM
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rating = int(rec.get("stars", 0))
            if rating not in CLASSES:
                continue
            txt = rec.get("text") or ""
            if len(txt) < REVIEW_LEN_MIN:
                continue
            uid, bid = str(rec["user_id"]), str(rec["business_id"])
            if (uid, bid) in pairs:
                continue
            m = meta.get(bid)
            if m is None or not m.business_name.strip():
                continue
            buf = rows[rating]
            if len(buf) < BUFFER_PER_CLASS:
                buf.append({"fields": {"Business": m.business_name, "Category": cat_of.get(bid, ""), "City": m.city or ""},
                            "rating": rating,
                            "ids": {"user_id": uid, "business_id": bid}})
            if all(len(rows[c]) >= BUFFER_PER_CLASS for c in CLASSES):
                break  # early-exit streaming (deterministik)
    return _pick(rows, rng)


def _pick(rows: dict, rng: random.Random) -> list:
    out = []
    for c in CLASSES:
        buf = rows[c]
        if not buf:
            raise RuntimeError(f"tidak ada kandidat rating={c} di luar eval — cek filter")
        out.append(rng.choice(buf))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["amazon", "yelp"], choices=["amazon", "yelp"])
    args = ap.parse_args()

    out = {}
    for ds in args.datasets:
        key = "product_id" if ds == "amazon" else "business_id"
        pairs = eval_pairs(ds, key)
        pick = amazon_candidates(pairs) if ds == "amazon" else yelp_candidates(pairs)
        out[ds] = pick
        print(f"✅ {ds}: {len(pick)} contoh dibekukan "
              + ", ".join(str(e["rating"]) for e in pick))

    payload = {"seed": SEED, "buffer_per_class": BUFFER_PER_CLASS, "review_len_min": REVIEW_LEN_MIN,
               "source": "dataset raw/ streaming, pairs excluded via preprocessed/*_1500.csv",
               "examples": out}
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    payload["sha256_examples"] = hashlib.sha256(blob).hexdigest()[:16]
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"💾 {OUT_PATH} (sha256_examples={payload['sha256_examples'][:16]})")


if __name__ == "__main__":
    sys.exit(main())
