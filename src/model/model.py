from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from transformers import (
    AutoModel,
    AutoTokenizer,
)


def evaluate_cross_lingual_similarity(embeddings_lang1, embeddings_lang2):
    """
    Computes the cosine similarity matrix between two language embedding spaces.
    Safely handles both 2D arrays (document collections) and 1D arrays (centroids or single vectors).
    """
    X = np.atleast_2d(embeddings_lang1)
    Y = np.atleast_2d(embeddings_lang2)

    similarity_matrix = cosine_similarity(X, Y)
    return similarity_matrix


def compute_pairwise_language_similarities(lang_embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Computes both full-matrix mean cosine similarity and centroid cosine similarity
    for every pair of languages in `lang_embeddings`.
    """
    rows = []
    valid_langs = [lang for lang, emb in lang_embeddings.items() if emb is not None and len(emb) > 0]

    for lang1, lang2 in combinations(valid_langs, 2):
        emb1 = np.atleast_2d(lang_embeddings[lang1])
        emb2 = np.atleast_2d(lang_embeddings[lang2])

        sim_matrix = cosine_similarity(emb1, emb2)
        mean_sim = float(np.mean(sim_matrix))

        centroid1 = np.mean(emb1, axis=0, keepdims=True)
        centroid2 = np.mean(emb2, axis=0, keepdims=True)
        centroid_sim = float(cosine_similarity(centroid1, centroid2)[0, 0])

        rows.append({
            "lang1": lang1,
            "lang2": lang2,
            "n_lang1": len(emb1),
            "n_lang2": len(emb2),
            "mean_cosine_similarity": mean_sim,
            "centroid_cosine_similarity": centroid_sim,
        })

    return pd.DataFrame(rows)


class _BaseEncoder:
    def __init__(self, model_name: str, trust_remote_code: bool = False, attn_implementation: str | None = None) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        model_kwargs = {"trust_remote_code": trust_remote_code}
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModel.from_pretrained(model_name, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()

    def get_embeddings(self, data, batch_size: int = 32):
        if not data:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)

        embeddings = []
        with torch.inference_mode():
            for start_idx in range(0, len(data), batch_size):
                batch = data[start_idx : start_idx + batch_size]
                tokens = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                tokens = {k: v.to(self.device) for k, v in tokens.items()}
                outputs = self.model(**tokens, output_hidden_states=True)
                attention_mask = tokens.get("attention_mask")
                last_hidden = outputs.hidden_states[-1]
                if attention_mask is not None:
                    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                    sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
                    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                    pooled_embedding = sum_embeddings / sum_mask
                else:
                    pooled_embedding = torch.mean(last_hidden, dim=1)
                embeddings.append(pooled_embedding.detach().cpu().float().numpy())
        return np.concatenate(embeddings, axis=0)


class DeBerta(_BaseEncoder):
    def __init__(self) -> None:
        super().__init__("microsoft/mdeberta-v3-base")

    def visualize_embeddings(self, data, lang: str, output_name: str = "deberta_embedding_space", embedding_matrix=None):
        if embedding_matrix is None:
            embedding_matrix = self.get_embeddings(data)
        if len(embedding_matrix) < 2:
            print(f"[{lang}] Skipping DeBERTa Silhouette Score (need >= 2 samples).", flush=True)
            return
        n_clusters = min(3, len(embedding_matrix))
        if n_clusters < 2:
            return
        pseudo_cluster = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        pseudo_labels = pseudo_cluster.fit_predict(embedding_matrix)
        score = silhouette_score(embedding_matrix, pseudo_labels, metric="euclidean")
        print(f"[{lang}] DeBERTa Silhouette Score: {score:.4f}", flush=True)

    def lda_category(self, data, lda_model, corpus, embeddings=None):
        if embeddings is None:
            embeddings = self.get_embeddings(data)

        topic_docs = {}
        for idx, doc_bow in enumerate(corpus):
            topics = lda_model.get_document_topics(doc_bow)
            if not topics:
                continue
            dominant_topic = max(topics, key=lambda x: x[1])[0]
            topic_docs.setdefault(dominant_topic, []).append(embeddings[idx])

        topic_centroids = {
            topic: np.mean(vecs, axis=0)
            for topic, vecs in topic_docs.items() if vecs
        }

        if not topic_centroids:
            return [-1 for _ in range(len(embeddings))]

        topic_ids = list(topic_centroids.keys())
        centroid_matrix = np.vstack([topic_ids and topic_centroids[t] for t in topic_ids])
        sims = cosine_similarity(embeddings, centroid_matrix)
        best_indices = np.argmax(sims, axis=1)
        return [topic_ids[i] for i in best_indices]


class Qwen(_BaseEncoder):
    def __init__(self) -> None:
        super().__init__("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)

    def visualize_embeddings(self, data, lang: str, output_name: str = "qwen_embedding_space", embedding_matrix=None):
        if embedding_matrix is None:
            embedding_matrix = self.get_embeddings(data)
        if len(embedding_matrix) < 2:
            print(f"[{lang}] Skipping Qwen Silhouette Score (need >= 2 samples).", flush=True)
            return
        n_clusters = min(3, len(embedding_matrix))
        if n_clusters < 2:
            return
        pseudo_cluster = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        pseudo_labels = pseudo_cluster.fit_predict(embedding_matrix)
        score = silhouette_score(embedding_matrix, pseudo_labels, metric="euclidean")
        print(f"[{lang}] Qwen Silhouette Score: {score:.4f}", flush=True)

    def lda_category(self, data, lda_model, corpus, embeddings=None):
        if embeddings is None:
            embeddings = self.get_embeddings(data)

        topic_docs = {}
        for idx, doc_bow in enumerate(corpus):
            topics = lda_model.get_document_topics(doc_bow)
            if not topics:
                continue
            dominant_topic = max(topics, key=lambda x: x[1])[0]
            topic_docs.setdefault(dominant_topic, []).append(embeddings[idx])

        topic_centroids = {
            topic: np.mean(vecs, axis=0)
            for topic, vecs in topic_docs.items() if vecs
        }

        if not topic_centroids:
            return [-1 for _ in range(len(embeddings))]

        topic_ids = list(topic_centroids.keys())
        centroid_matrix = np.vstack([topic_centroids[t] for t in topic_ids])
        sims = cosine_similarity(embeddings, centroid_matrix)
        best_indices = np.argmax(sims, axis=1)
        return [topic_ids[i] for i in best_indices]


class XLM_RoBerta(_BaseEncoder):
    def __init__(self) -> None:
        super().__init__("FacebookAI/xlm-roberta-base", attn_implementation="sdpa")

    def visualize_embeddings(self, data, lang: str, output_name: str = "xlmr_embedding_space", embedding_matrix=None):
        if embedding_matrix is None:
            embedding_matrix = self.get_embeddings(data)
        if len(embedding_matrix) < 2:
            print(f"[{lang}] Skipping XLM-RoBERTa Silhouette Score (need >= 2 samples).", flush=True)
            return
        n_clusters = min(3, len(embedding_matrix))
        if n_clusters < 2:
            return
        pseudo_cluster = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        pseudo_labels = pseudo_cluster.fit_predict(embedding_matrix)
        score = silhouette_score(embedding_matrix, pseudo_labels, metric="euclidean")
        print(f"[{lang}] XLM-RoBERTa Silhouette Score: {score:.4f}", flush=True)

    def lda_category(self, data, lda_model, corpus, embeddings=None):
        if embeddings is None:
            embeddings = self.get_embeddings(data)

        topic_docs = {}
        for idx, doc_bow in enumerate(corpus):
            topics = lda_model.get_document_topics(doc_bow)
            if not topics:
                continue
            dominant_topic = max(topics, key=lambda x: x[1])[0]
            topic_docs.setdefault(dominant_topic, []).append(embeddings[idx])

        topic_centroids = {
            topic: np.mean(vecs, axis=0)
            for topic, vecs in topic_docs.items() if vecs
        }

        if not topic_centroids:
            return [-1 for _ in range(len(embeddings))]

        topic_ids = list(topic_centroids.keys())
        centroid_matrix = np.vstack([topic_centroids[t] for t in topic_ids])
        sims = cosine_similarity(embeddings, centroid_matrix)
        best_indices = np.argmax(sims, axis=1)
        return [topic_ids[i] for i in best_indices]


def visualize_multilingual_models_single_plot(
    langs_data: dict,
    models_dict: dict,
    output_name: str = "multilingual_models_embedding_space",
    precomputed_embeddings: dict[str, dict[str, np.ndarray]] | None = None,
    pca_dims: int = 50,
):
    """
    Visualizes multilingual embeddings for each model in separate subplots
    using UMAP for dimensionality reduction and externalizing the legend.
    """
    fig, axes = plt.subplots(1, len(models_dict), figsize=(7 * len(models_dict), 6), squeeze=False)
    axes = axes.flatten()

    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "X", "P"]

    for model_idx, (model_name, model_instance) in enumerate(models_dict.items()):
        ax = axes[model_idx]
        print(f"Preparing UMAP projection for {model_name}...", flush=True)

        model_embeddings = []
        lang_tracking = []
        for lang_name, texts in langs_data.items():
            if not texts:
                continue
            if precomputed_embeddings and model_name in precomputed_embeddings and lang_name in precomputed_embeddings[model_name]:
                emb = precomputed_embeddings[model_name][lang_name]
            else:
                emb = model_instance.get_embeddings(texts)
            if len(emb) == 0:
                continue
            model_embeddings.append(emb)
            lang_tracking.append((lang_name, len(emb)))

        if not model_embeddings:
            continue

        model_matrix = np.concatenate(model_embeddings, axis=0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(model_matrix)

        max_pca = min(pca_dims, X_scaled.shape[0], X_scaled.shape[1])
        if max_pca >= 2:
            X_for_umap = PCA(n_components=max_pca, random_state=42).fit_transform(X_scaled)
        else:
            X_for_umap = X_scaled

        n_neighbors = min(15, max(2, len(X_for_umap) - 1))
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="cosine",
            random_state=42,
            init="random",
        )
        X_reduced = reducer.fit_transform(X_for_umap)

        start_idx = 0
        for lang_idx, (lang_name, count) in enumerate(lang_tracking):
            end_idx = start_idx + count
            lang_coords = X_reduced[start_idx:end_idx]
            start_idx = end_idx

            marker = markers[lang_idx % len(markers)]
            ax.scatter(
                lang_coords[:, 0],
                lang_coords[:, 1],
                alpha=0.6,
                s=15,
                marker=marker,
                label=lang_name,
            )

        ax.set_title(f"{model_name}", fontsize=12)
        ax.set_xlabel("UMAP Dimension 1")
        ax.set_ylabel("UMAP Dimension 2")
        ax.grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.subplots_adjust(bottom=0.2)
    plt.suptitle("Cross-Lingual Embedding Space Comparison Across Models (UMAP)", fontsize=14)

    plt.subplots_adjust(right=0.82, wspace=0.3)
    plt.savefig(f"./{output_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved combined multilingual UMAP scatterplot to {output_name}.png", flush=True)
