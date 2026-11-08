"""Step 4 - supervised baselines: text (TF-IDF+Ridge), metadata (one-hot+Ridge), and a
leak-free SVD for MovieLens (report M4/S5)."""
import os
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, os.path.dirname(__file__))
from parsers import metrics  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRE = os.path.join(ROOT, "preprocessed")
RAW = os.path.join(ROOT, "dataset raw", "movielens", "ml-1m")
OUT = os.path.dirname(__file__)

ALPHAS = np.logspace(-2, 3, 12)


def oof_text(df, text_col):
    X_txt = df[text_col].fillna("").astype(str).to_numpy()
    y = df["rating"].to_numpy(dtype=float)
    pred = np.full(len(y), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=42).split(X_txt):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000,
                              sublinear_tf=True, strip_accents="unicode")
        Xtr = vec.fit_transform(X_txt[tr])
        Xte = vec.transform(X_txt[te])
        m = RidgeCV(alphas=ALPHAS).fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
    return metrics(y, pred)


def oof_metadata(df):
    feats = df[["genre", "gender", "age", "occupation"]].astype(str)
    y = df["rating"].to_numpy(dtype=float)
    pred = np.full(len(y), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=42).split(feats):
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        Xtr = enc.fit_transform(feats.iloc[tr])
        Xte = enc.transform(feats.iloc[te])
        m = RidgeCV(alphas=ALPHAS).fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
    return metrics(y, pred)


def svd_holdout(sample, k=32):
    r = pd.read_csv(os.path.join(RAW, "ratings.dat"), sep="::", engine="python",
                    names=["user", "movie", "rating", "ts"], usecols=[0, 1, 2])
    held = sample[["user_id", "movie_id"]].rename(
        columns={"user_id": "user", "movie_id": "movie"})
    held["_h"] = 1
    tr = r.merge(held, on=["user", "movie"], how="left")
    tr = tr[tr["_h"].isna()].drop(columns="_h")
    mu = tr["rating"].mean()
    bu = tr.groupby("user")["rating"].mean() - mu
    bi = tr.groupby("movie")["rating"].mean() - mu
    resid = tr["rating"] - mu - tr["user"].map(bu) - tr["movie"].map(bi)
    uidx = {u: i for i, u in enumerate(sorted(tr["user"].unique()))}
    iidx = {m: i for i, m in enumerate(sorted(tr["movie"].unique()))}
    R = sparse.coo_matrix((resid.to_numpy(),
                           (tr["user"].map(uidx).to_numpy(),
                            tr["movie"].map(iidx).to_numpy())),
                          shape=(len(uidx), len(iidx))).tocsr()
    Z, s, Vt = svds(R, k=k)
    Z = Z * s
    pred = np.full(len(sample), np.nan)
    for j, row in enumerate(sample.itertuples()):
        if row.user_id not in uidx or row.movie_id not in iidx:
            continue
        pred[j] = (mu + bu.get(row.user_id, 0.0) + bi.get(row.movie_id, 0.0)
                   + float(Z[uidx[row.user_id]] @ Vt[:, iidx[row.movie_id]]))
    return metrics(sample["rating"], pred)


def random_analytic(df):
    """Uniform {1..5} predictor, reported as its exact expectation over the evaluation
    rows (no seed, no sampling noise). For a uniform predictor the exact-match and 3--4
    shares are 1/5 and 2/5 by construction; MAE/RMSE depend on the rating distribution."""
    r = df["rating"].to_numpy(dtype=float)
    U = np.arange(1, 6, dtype=float)
    D = np.abs(r[:, None] - U[None, :])
    return dict(n=int(len(r)),
                mae=float(D.mean()),
                rmse=float(np.sqrt((D ** 2).mean())),
                rho=np.nan, r=np.nan,
                bias=float(r.mean() - U.mean()),
                exact=0.2,
                share34=0.4)


rows = []
for dom, f in [("amazon", "amazon_1500.csv"), ("yelp", "yelp_1500.csv")]:
    d = pd.read_csv(os.path.join(PRE, f))
    m = oof_text(d, "review_text")
    rows.append(dict(dataset=dom, baseline="tfidf_ridge_text", **m))
    const = np.full(len(d), round(d["rating"].mean()))
    rows.append(dict(dataset=dom, baseline="constant_rounded_mean", **metrics(d["rating"], const)))
    rows.append(dict(dataset=dom, baseline="random_uniform_expected", **random_analytic(d)))

d = pd.read_csv(os.path.join(PRE, "movielens_1500.csv"))
rows.append(dict(dataset="movielens", baseline="ridge_metadata", **oof_metadata(d)))
rows.append(dict(dataset="movielens", baseline="svd_holdout_k32", **svd_holdout(d)))
rows.append(dict(dataset="movielens", baseline="constant_rounded_mean",
                 **metrics(d["rating"], np.full(len(d), round(d["rating"].mean())))))
rows.append(dict(dataset="movielens", baseline="random_uniform_expected", **random_analytic(d)))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "supervised_baselines.csv"), index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
