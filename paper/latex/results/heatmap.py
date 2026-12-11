import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

PAIR_RE = re.compile(r"^\s*(T\d+)\s+vs\.\s+(T\d+)\s*$")


def load_lda_topic_dfs(csv_path: str) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    parsed = df["Topic Pair"].astype(str).str.extract(PAIR_RE)
    df["t1"] = parsed[0]
    df["t2"] = parsed[1]
    df = df.dropna(subset=["t1", "t2"]).copy()

    return {
        str(lang): sub.reset_index(drop=True)
        for lang, sub in df.groupby("Language", dropna=True)
    }


def build_topic_matrix(
    df: pd.DataFrame,
    metric: str,
    diag_value: float = 0.0,
    topic_order: list[str] | None = None,
) -> pd.DataFrame:
    topics = sorted(set(df["t1"]).union(df["t2"]), key=lambda t: int(t[1:]))
    mat = pd.DataFrame(diag_value, index=topics, columns=topics, dtype=float)

    for _, row in df.iterrows():
        t1, t2, val = row["t1"], row["t2"], float(row[metric])
        mat.loc[t1, t2] = val
        mat.loc[t2, t1] = val

    if topic_order is not None:
        mat = mat.loc[topic_order, topic_order]
    return mat


def cluster_topic_order(mat: pd.DataFrame, is_distance: bool) -> list[str]:
    vals = mat.to_numpy(dtype=float).copy()
    if not is_distance:
        vals = np.clip(1.0 - vals, 0.0, 2.0)
    vals = 0.5 * (vals + vals.T)
    np.fill_diagonal(vals, 0.0)
    vals = np.clip(vals, 0.0, None)

    condensed = squareform(vals, checks=False)
    order_idx = leaves_list(linkage(condensed, method="average"))
    return [mat.index[i] for i in order_idx]


def plot_language_topic_heatmaps(
    dfs: dict[str, pd.DataFrame],
    metric: str = "JSD",
    out_path: str = "results/lda_topic_jsd_heatmaps.pdf",
    cluster_by_first: bool = True,
):
    metric_cfg = {
        "JSD": {"diag": 0.0, "dist": True, "cmap": "viridis_r", "vmin": 0.0, "vmax": None},
        "Doc CCA": {"diag": 1.0, "dist": False, "cmap": "viridis", "vmin": 0.0, "vmax": 1.0},
        "Word CCA": {"diag": 1.0, "dist": False, "cmap": "viridis", "vmin": 0.0, "vmax": 1.0},
        "Word Pearson r": {"diag": 1.0, "dist": False, "cmap": "RdBu_r", "vmin": -1.0, "vmax": 1.0},
    }
    cfg = metric_cfg.get(metric, {"diag": 0.0, "dist": True, "cmap": "viridis", "vmin": None, "vmax": None})

    first_lang, first_df = next(iter(dfs.items()))
    base_mat = build_topic_matrix(first_df, metric, diag_value=cfg["diag"])
    topic_order = cluster_topic_order(base_mat, is_distance=cfg["dist"]) if cluster_by_first else list(base_mat.index)

    mats = {
        lang: build_topic_matrix(sub, metric, diag_value=cfg["diag"], topic_order=topic_order)
        for lang, sub in dfs.items()
    }

    vmin = cfg["vmin"] if cfg["vmin"] is not None else min(m.to_numpy().min() for m in mats.values())
    vmax = cfg["vmax"] if cfg["vmax"] is not None else max(m.to_numpy().max() for m in mats.values())

    n_langs = len(mats)
    fig, axes = plt.subplots(n_langs, 1, figsize=(7.2, 3.6 * n_langs), sharex=True, constrained_layout=True)
    if n_langs == 1:
        axes = [axes]

    im = None
    for ax, (lang, mat) in zip(axes, mats.items()):
        im = ax.imshow(mat.to_numpy(), vmin=vmin, vmax=vmax, cmap=cfg["cmap"], aspect="equal")
        ax.set_title(f"{lang} ({metric})", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(topic_order)))
        ax.set_xticklabels(topic_order, rotation=90, fontsize=7)
        ax.set_yticks(range(len(topic_order)))
        ax.set_yticklabels(topic_order, fontsize=7)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.015)
        cbar.set_label(metric, fontsize=10)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    lang_dfs = load_lda_topic_dfs("all_languages_topic_jsd_cca.csv")
    subset = {k: lang_dfs[k] for k in list(lang_dfs.keys())[:3]}  # adjust as needed

    plot_language_topic_heatmaps(subset, metric="JSD", out_path="lda_jsd_heatmaps.pdf")
    plot_language_topic_heatmaps(subset, metric="Doc CCA", out_path="lda_doc_cca_heatmaps.pdf")
