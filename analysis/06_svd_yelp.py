#!/usr/bin/env python3
"""Step 6 - leak-free SVD baseline for Yelp (closes the 'not feasible' limitation).

Mirrors the MovieLens recipe in 04_baselines.py: global mean + user/item bias,
then a k=32 truncated SVD on the residual matrix with the 1,500 evaluation
pairs removed from training. Streams the 5 GB review JSON straight out of the
nested zip/tar so no intermediate copy is needed.

Usage: python3 06_svd_yelp.py [--limit N]   (N = rows to read, for a smoke test)
"""
import argparse
import json
import os
import sys
import tarfile
import time
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

sys.path.insert(0, os.path.dirname(__file__))
from parsers import metrics  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ZIP = os.path.join(ROOT, "dataset raw", "yelp", "Yelp-JSON.zip")
SAMPLE = os.path.join(ROOT, "preprocessed", "yelp_1500.csv")
OUT = os.path.dirname(__file__)


def stream_reviews():
    """Yield parsed review dicts from the review JSON inside zip -> tar."""
    zf = zipfile.ZipFile(ZIP)
    tar_member = next(i for i in zf.infolist() if i.filename.endswith("yelp_dataset.tar"))
    with zf.open(tar_member) as raw:
        with tarfile.open(fileobj=raw, mode="r|gz") as tf:
            for member in tf:
                if member.name.endswith("yelp_academic_dataset_review.json"):
                    fh = tf.extractfile(member)
                    while True:
                        line = fh.readline()
                        if not line:
                            break
                        yield json.loads(line)
                    return
    raise RuntimeError("review JSON not found inside archive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    users, biz = {}, {}
    ui, bi, stars = [], [], []
    for n, rec in enumerate(stream_reviews(), 1):
        u = users.setdefault(rec["user_id"], len(users))
        b = biz.setdefault(rec["business_id"], len(biz))
        ui.append(u)
        bi.append(b)
        stars.append(rec["stars"])
        if n % 1_000_000 == 0:
            print(f"  read {n/1e6:.1f}M rows, {len(users)} users, {len(biz)} businesses, "
                  f"{time.time()-t0:.0f}s", flush=True)
        if args.limit and n >= args.limit:
            break

    ui = np.asarray(ui, dtype=np.int32)
    bi = np.asarray(bi, dtype=np.int32)
    y = np.asarray(stars, dtype=np.float32)
    print(f"read {len(y):,} reviews: {len(users):,} users x {len(biz):,} businesses "
          f"({time.time()-t0:.0f}s)")

    sample = pd.read_csv(SAMPLE)

    hu = sample["user_id"].map(users)
    hb = sample["business_id"].map(biz)
    held_ids = set(zip(hu.dropna().astype(int), hb.dropna().astype(int)))
    keep = np.fromiter(((u, b) not in held_ids for u, b in zip(ui, bi)), bool, len(ui))
    print(f"removed {len(ui)-keep.sum()} evaluation rows; training rows {keep.sum():,}")

    ui, bi, y = ui[keep], bi[keep], y[keep]
    mu = float(y.mean())
    bu = np.bincount(ui, weights=y - mu, minlength=len(users)) / np.maximum(np.bincount(ui, minlength=len(users)), 1)
    bi_ = np.bincount(bi, weights=y - mu, minlength=len(biz)) / np.maximum(np.bincount(bi, minlength=len(biz)), 1)
    resid = y - mu - bu[ui] - bi_[bi]

    R = sparse.coo_matrix((resid, (ui, bi)), shape=(len(users), len(biz))).tocsr()
    print(f"residual matrix {R.shape} nnz={R.nnz:,}; running svds(k=32) ...", flush=True)
    Z, s, Vt = svds(R, k=32)
    Z = Z * s
    print(f"svds done ({time.time()-t0:.0f}s)")

    pred = np.full(len(sample), np.nan)
    for j, row in enumerate(sample.itertuples()):
        u = users.get(row.user_id)
        b = biz.get(row.business_id)
        if u is None or b is None:
            continue
        pred[j] = mu + bu[u] + bi_[b] + float(Z[u] @ Vt[:, b])

    m = metrics(sample["rating"], pred)
    print("Yelp SVD (leak-free, k=32):", {k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in m.items()})

    pd.DataFrame([dict(dataset="yelp", baseline="svd_holdout_k32", **m)]).to_csv(
        os.path.join(OUT, "svd_yelp.csv"), index=False)
    print("wrote svd_yelp.csv")


if __name__ == "__main__":
    main()
