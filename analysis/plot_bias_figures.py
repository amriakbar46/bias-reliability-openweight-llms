"""Regenerate Figures 2, 3, 6 from stored predictions (no LLM run).

Outputs (overwritten in progress7/figures):
  figure_calibration_crossmodel.png
  figure_distribution_crossmodel.png
  figure_bias_per_category_grouped.png
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper-progress", "progress7", "figures")
MODELS = ["Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B", "Qwen2.5-14B", "Dolphin3.0-8B"]
SLUG = {"Qwen2.5-7B": "qwen25_7b_instruct", "Llama-3.1-8B": "llama_31_8b_instruct",
        "Mistral-7B": "mistral_7b_instruct_v03", "Qwen2.5-14B": "qwen25_14b_instruct",
        "Dolphin3.0-8B": "dolphin30_llama31_8b"}
DATASETS = ["amazon", "yelp", "movielens"]
COLORS = {"Qwen2.5-7B": "#1f77b4", "Llama-3.1-8B": "#ff7f0e", "Mistral-7B": "#2ca02c",
          "Qwen2.5-14B": "#d62728", "Dolphin3.0-8B": "#9467bd"}


def load(dom, model):
    d = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{SLUG[model]}.csv"))
    d["pred"] = d["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
    d = d[d["pred"].notna()]
    return d


# Figure 2: calibration E[yhat | y]
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, dom in zip(axes, DATASETS):
    for m in MODELS:
        d = load(dom, m)
        g = d.groupby("true_rating")["pred"].mean()
        ax.plot(g.index, g.values, marker="o", label=m, color=COLORS[m])
    ax.plot([1, 5], [1, 5], "k--", alpha=0.4)
    ax.set_title(dom.capitalize())
    ax.set_xlabel("True rating")
    ax.set_ylabel("Mean predicted rating")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("Calibration: mean predicted rating vs. true rating (text-rich)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figure_calibration_crossmodel.png"), dpi=200)
plt.close(fig)

# Figure 6: distributions
fig, axes = plt.subplots(5, 3, figsize=(12, 14), sharex=True)
for i, m in enumerate(MODELS):
    for j, dom in enumerate(DATASETS):
        ax = axes[i, j]
        d = load(dom, m)
        true_share = d["true_rating"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        pred_share = d["pred"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        x = np.arange(1, 6)
        ax.bar(x - 0.2, true_share.values, width=0.4, label="true", color="#999999")
        ax.bar(x + 0.2, pred_share.values, width=0.4, label="pred", color=COLORS[m])
        ax.set_title(f"{m} / {dom}", fontsize=9)
        ax.set_xticks(x)
        if i == 4:
            ax.set_xlabel("Rating")
        if j == 0:
            ax.set_ylabel("Share")
        ax.grid(alpha=0.2, axis="y")
fig.suptitle("True vs predicted rating distributions")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figure_distribution_crossmodel.png"), dpi=200)
plt.close(fig)

# Figure 3: bias per category
bias = pd.read_csv(os.path.join(ROOT, "analysis", "bias_percategory.csv"))
bias = bias[bias.model != "CONSTANT (cat median)"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, dom in zip(axes, DATASETS):
    sub = bias[bias.dataset == dom]
    cats = sorted(sub.category.unique())
    x = np.arange(len(cats))
    width = 0.15
    for k, m in enumerate(MODELS):
        vals = [sub[(sub.model == m) & (sub.category == c)]["bias"].mean() for c in cats]
        ax.bar(x + k * width, vals, width, label=m, color=COLORS[m])
    ax.set_title(dom.capitalize())
    ax.set_xticks(x + 2 * width)
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Mean bias (pred - true)")
    ax.grid(alpha=0.2, axis="y")
axes[0].legend(fontsize=7)
fig.suptitle("Mean bias per category")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figure_bias_per_category_grouped.png"), dpi=200)
plt.close(fig)

print("regenerated: calibration, distribution, bias_per_category")

# Figure 5: within-domain distribution (true vs text-rich vs masked)
fig, axes = plt.subplots(5, 2, figsize=(10, 14), sharex=True)
for i, m in enumerate(MODELS):
    for j, dom in enumerate(["amazon", "yelp"]):
        ax = axes[i, j]
        tr = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{SLUG[m]}.csv"))
        mk = pd.read_csv(os.path.join(RES, f"predictions_{dom}_masked_{SLUG[m]}.csv"))
        tr["pred"] = tr["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
        mk["pred"] = mk["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
        true_share = tr["true_rating"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        text_share = tr["pred"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        mask_share = mk["pred"].value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        x = np.arange(1, 6)
        ax.bar(x - 0.25, true_share.values, width=0.25, label="true", color="#999999")
        ax.bar(x, text_share.values, width=0.25, label="text-rich", color="#1f77b4")
        ax.bar(x + 0.25, mask_share.values, width=0.25, label="masked", color="#d62728")
        ax.set_title(f"{m} / {dom}", fontsize=9)
        ax.set_xticks(x)
        if i == 4:
            ax.set_xlabel("Rating")
        if j == 0:
            ax.set_ylabel("Share")
        ax.grid(alpha=0.2, axis="y")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Within-domain: true vs text-rich vs masked distributions")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figure_within_domain_distribution.png"), dpi=200)
plt.close(fig)

# Figure 6: within-domain calibration (text-rich vs masked)
fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharey=True)
for j, m in enumerate(MODELS):
    for i, dom in enumerate(["amazon", "yelp"]):
        ax = axes[i, j]
        tr = pd.read_csv(os.path.join(RES, f"predictions_{dom}_{SLUG[m]}.csv"))
        mk = pd.read_csv(os.path.join(RES, f"predictions_{dom}_masked_{SLUG[m]}.csv"))
        tr["pred"] = tr["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
        mk["pred"] = mk["raw"].map(lambda t: parse(str(t), "p1_then_p2"))
        g_tr = tr.groupby("true_rating")["pred"].mean()
        g_mk = mk.groupby("true_rating")["pred"].mean()
        ax.plot(g_tr.index, g_tr.values, marker="o", color="#1f77b4", label="text-rich")
        ax.plot(g_mk.index, g_mk.values, marker="s", color="#d62728", label="masked")
        ax.plot([1, 5], [1, 5], "k--", alpha=0.3)
        ax.set_title(f"{m}\n{dom}", fontsize=8)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("Mean pred")
        if i == 1:
            ax.set_xlabel("True")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Within-domain calibration: text-rich vs masked")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figure_within_domain_calibration.png"), dpi=200)
plt.close(fig)

print("regenerated all figures")
