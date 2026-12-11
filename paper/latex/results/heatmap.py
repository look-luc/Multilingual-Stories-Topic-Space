import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def build_matrix(df: pd.DataFrame, metric: str, lang_order: list[str] | None = None) -> pd.DataFrame:
    langs = sorted(set(df["lang1"]).union(df["lang2"]))
    mat = pd.DataFrame(np.eye(len(langs)), index=langs, columns=langs)
    for _, row in df.iterrows():
        l1, l2, val = row["lang1"], row["lang2"], float(row[metric])
        mat.loc[l1, l2] = val
        mat.loc[l2, l1] = val
    if lang_order is not None:
        mat = mat.loc[lang_order, lang_order]
    return mat


def plot_model_heatmaps(
    dfs: dict[str, pd.DataFrame],
    metric: str = "mean_cos_sim",
    out_path: str = "results/cos_sim_heatmaps.pdf",
    min_count: int | None = None,
):
    # Order languages by hierarchical clustering on the first model (e.g., DeBERTa)
    first_mat = build_matrix(next(iter(dfs.values())), metric)
    dist = np.clip(1.0 - first_mat.values, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    order_idx = leaves_list(linkage(squareform(dist), method="average"))
    lang_order = [first_mat.index[i] for i in order_idx]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 13.5), sharex=True, constrained_layout=True)

    # Use shared color bounds across models so XLM-R collapse vs. DeBERTa spread is obvious
    mats = {name: build_matrix(df, metric, lang_order) for name, df in dfs.items()}
    vmin = min(m.values.min() for m in mats.values())
    vmax = 1.0

    for ax, (model_name, mat) in zip(axes, mats.items()):
        im = ax.imshow(mat.values, vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal")
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(lang_order)))
        ax.set_xticklabels(lang_order, rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(lang_order)))
        ax.set_yticklabels(lang_order, fontsize=6.5)

    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.015)
    cbar.set_label(metric.replace("_", " ").title(), fontsize=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def prep_combined_csv(
    csv_path: str,
    model_col: str = "model",
    lang1_col: str = "lang1",
    lang2_col: str = "lang2",
    metric_cols: tuple[str, ...] = ("mean_cos_sim", "centroid_cos_sim"),
    lang_count_col: str | None = None,  # e.g. "n_docs" if counts are per-language
) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(csv_path)

    rename_map = {lang1_col: "lang1", lang2_col: "lang2"}
    if model_col != "model":
        rename_map[model_col] = "model"
    df = df.rename(columns=rename_map)

    # Deduplicate / symmetrize if both (A, B) and (B, A) appear with slightly different values
    # (Optional: keep only canonical pairs if your CSV is already one-sided)
    keep_cols = ["model", "lang1", "lang2"] + [c for c in metric_cols if c in df.columns]
    for extra in ("n1", "n2"):
        if extra in df.columns:
            keep_cols.append(extra)

    if lang_count_col and lang_count_col in df.columns and {"n1", "n2"} - set(df.columns):
        counts = df.groupby(["model", "lang1"])[lang_count_col].first()
        # Fallback if counts are stored in a separate per-language table
        df["n1"] = df.apply(lambda r: counts.get((r["model"], r["lang1"]), pd.NA), axis=1)
        df["n2"] = df.apply(lambda r: counts.get((r["model"], r["lang2"]), pd.NA), axis=1)
        keep_cols.extend(["n1", "n2"])

    df = df[keep_cols].copy()

    # Normalize model names if needed, then split into per-model DataFrames
    dfs = {
        str(model_name): sub.drop(columns=["model"]).reset_index(drop=True)
        for model_name, sub in df.groupby("model", dropna=True)
    }
    return dfs

if "__main__" == __name__:
    dfs = prep_combined_csv(
        "cross_lingual_cosine_similarity.csv",
        model_col="model",          # change if yours is e.g. "encoder"
        lang1_col="lang1",
        lang2_col="lang2",
        metric_cols=("mean_cosine_similarity", "centroid_cosine_similarity"),
    )
    print("Available models:", list(dfs.keys()))

    # Optional: align keys to your preferred display order & labels
    dfs_lower = {k.strip().lower(): v for k, v in dfs.items()}
    display_order = {
        "deberta": "DeBERTa",
        "qwen": "Qwen",
        "xlm-roberta": "XLM-RoBERTa",
    }
    ordered_dfs = {
        label: dfs_lower[key]
        for key, label in display_order.items()
        if key in dfs_lower
    }
    print("Ordered models:", list(ordered_dfs.keys()))

    plot_model_heatmaps(
        ordered_dfs,
        metric="mean_cosine_similarity",
        out_path="cos_sim_heatmaps.pdf",
    )
