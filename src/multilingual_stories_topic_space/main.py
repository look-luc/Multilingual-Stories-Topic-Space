import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import CCA

from data.get_data import get_all_data
from model.LDA import LDA, evaluate_all_topic_combinations
from model.model import (
    DeBerta,
    Qwen,
    XLM_RoBerta,
    compute_pairwise_language_similarities,
    visualize_multilingual_models_single_plot,
)


def evaluate_embedding_space_cca(embeddings_model1, embeddings_model2, n_components=2):
    """
    Performs CCA between two different LLM embedding configurations
    for the exact same dataset array.
    """
    n_samples = min(len(embeddings_model1), len(embeddings_model2))
    max_comp = min(n_components, n_samples - 1, embeddings_model1.shape[1], embeddings_model2.shape[1])
    if max_comp < 1:
        return []

    cca = CCA(n_components=max_comp)
    X_c, Y_c = cca.fit_transform(embeddings_model1[:n_samples], embeddings_model2[:n_samples])

    correlations = []
    for i in range(max_comp):
        corr_matrix = np.corrcoef(X_c[:, i], Y_c[:, i])
        correlations.append(corr_matrix[0, 1])

    return correlations


def parse_silhouette_scores(log_file_path):
    pattern = re.compile(r"\[(.*?)\]\s+(.*?)\s+Silhouette\s+Score:\s+([\d\.]+)")
    data = []

    with open(log_file_path, "r", encoding="utf-8") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                lang, model, score = match.groups()
                data.append({
                    "Language": lang,
                    "Model": model,
                    "Silhouette Score": float(score),
                })

    if not data:
        print("No silhouette scores found in the specified log file.", flush=True)
        return None

    df = pd.DataFrame(data)
    pivot_df = df.pivot(index="Language", columns="Model", values="Silhouette Score").reset_index()

    print("\n### Silhouette Scores Table\n", flush=True)
    print(pivot_df.to_latex(index=False), flush=True)

    output_csv = "silhouette_scores_table.csv"
    pivot_df.to_csv(output_csv, index=False)
    print(f"\nSaved table to {output_csv}", flush=True)

    return pivot_df


def setup(data_amount: str = "all"):
    if data_amount.lower() == "all":
        return get_all_data()
    raise ValueError("Unsupported data_amount; expected 'all'.")


def _compute_all_embeddings(data_dict: dict, models: dict) -> dict[str, dict[str, np.ndarray]]:
    cache: dict[str, dict[str, np.ndarray]] = {name: {} for name in models}
    for model_name, model_instance in models.items():
        print(f"\nComputing embeddings for {model_name}...", flush=True)
        for lang, texts in data_dict.items():
            if not texts:
                continue
            cache[model_name][lang] = model_instance.get_embeddings(texts)
    return cache


def main(lda: bool = False, parse_out: bool = False, full_pass: bool = False):
    if lda:
        print("Initializing models...", flush=True)
        deberta = DeBerta()
        qwen = Qwen()
        roberta = XLM_RoBerta()

        models = {
            "DeBERTa": deberta,
            "Qwen": qwen,
            "XLM-RoBERTa": roberta,
        }

        print("Fetching data...", flush=True)
        data_dict = setup("all")
        emb_cache = _compute_all_embeddings(data_dict, models)

        deberta_assignment = []
        qwen_assignment = []
        roberta_assignment = []
        all_topic_dfs = []
        latex_blocks = []
        embed_cca_rows = []

        print("Training language-specific LDA models and categorizing stories...", flush=True)
        for lang, texts in data_dict.items():
            if not texts:
                continue
            print(f"\n--- LDA Topics & Categorization for {lang} ---", flush=True)
            try:
                lda_instance = LDA(docs=texts, num_topics=25)

                d_emb = emb_cache["DeBERTa"].get(lang)
                q_emb = emb_cache["Qwen"].get(lang)
                r_emb = emb_cache["XLM-RoBERTa"].get(lang)

                deberta_assignments = deberta.lda_category(
                    data=texts,
                    lda_model=lda_instance.lda_model,
                    corpus=lda_instance.corpus,
                    embeddings=d_emb,
                )
                deberta_assignment.extend(deberta_assignments)

                qwen_assignments = qwen.lda_category(
                    data=texts,
                    lda_model=lda_instance.lda_model,
                    corpus=lda_instance.corpus,
                    embeddings=q_emb,
                )
                qwen_assignment.extend(qwen_assignments)

                roberta_assignments = roberta.lda_category(
                    data=texts,
                    lda_model=lda_instance.lda_model,
                    corpus=lda_instance.corpus,
                    embeddings=r_emb,
                )
                roberta_assignment.extend(roberta_assignments)

                if len(lda_instance.lda_model.id2word) > 0:
                    pw_df, pw_latex, _, _ = evaluate_all_topic_combinations(lda_instance)
                    pw_df.insert(0, "Language", lang)
                    all_topic_dfs.append(pw_df)
                    latex_blocks.append(f"% Language: {lang}\n{pw_latex}")
                    print(f"\n[{lang}] Pairwise Topic Metrics:\n{pw_df.to_string(index=False)}", flush=True)
                    print(f"\n[{lang}] LaTeX Table:\n{pw_latex}", flush=True)

                lang_embeds = {"DeBERTa": d_emb, "Qwen": q_emb, "XLM-RoBERTa": r_emb}
                valid_embeds = [(m, e) for m, e in lang_embeds.items() if e is not None and len(e) > 1]
                for (m1, e1), (m2, e2) in ((valid_embeds[i], valid_embeds[j]) for i in range(len(valid_embeds)) for j in range(i + 1, len(valid_embeds))):
                    corrs = evaluate_embedding_space_cca(e1, e2, n_components=3)
                    print(f"[{lang}] {m1} vs {m2} CCA Correlations: {corrs}", flush=True)
                    embed_cca_rows.append({
                        "Language": lang,
                        "Model Pair": f"{m1} vs. {m2}",
                        "CC1": corrs[0] if len(corrs) > 0 else np.nan,
                        "CC2": corrs[1] if len(corrs) > 1 else np.nan,
                        "CC3": corrs[2] if len(corrs) > 2 else np.nan,
                    })

            except Exception as e:
                print(f"  Could not train/categorize LDA for {lang}: {e}", flush=True)

        if all_topic_dfs:
            combined_topics_df = pd.concat(all_topic_dfs, ignore_index=True)
            combined_topics_df.to_csv("all_languages_topic_jsd_cca.csv", index=False)

        if embed_cca_rows:
            cca_df = pd.DataFrame(embed_cca_rows)
            cca_latex = cca_df.to_latex(
                index=False,
                float_format="%.4f",
                na_rep="--",
                caption="Canonical Correlation Analysis (CCA) Across Embedding Spaces",
                label="tab:embedding_space_cca",
                column_format="llccc",
                escape=True,
            )
            latex_blocks.append(f"% Embedding Space CCA\n{cca_latex}")

        if latex_blocks:
            with open("lda_topic_tables.tex", "w", encoding="utf-8") as f:
                f.write("\n\n".join(latex_blocks))
            print("\nSaved LaTeX tables to lda_topic_tables.tex", flush=True)

        topic_counts_deberta = Counter(deberta_assignment)
        topic_counts_roberta = Counter(roberta_assignment)
        topic_counts_qwen = Counter(qwen_assignment)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

        counts_dict = {
            "DeBERTa": topic_counts_deberta,
            "XLM-RoBERTa": topic_counts_roberta,
            "Qwen": topic_counts_qwen,
        }

        for ax, (model_name, t_counts) in zip(axes, counts_dict.items()):
            topics = sorted(t_counts.keys())
            frequencies = [t_counts[t] for t in topics]

            ax.bar(topics, frequencies, color="skyblue")
            ax.set_title(f"{model_name} Topic Distribution")
            ax.set_xlabel("Topic ID")
            ax.set_ylabel("Number of Stories")
            ax.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig("lda_topic_dist.png")
        plt.close()
        print("finished topic distribution bar graph at: lda_topic_dist.png", flush=True)

    if full_pass:
        print("Initializing models...", flush=True)
        deberta = DeBerta()
        qwen = Qwen()
        roberta = XLM_RoBerta()

        models = {
            "DeBERTa": deberta,
            "Qwen": qwen,
            "XLM-RoBERTa": roberta,
        }

        print("Fetching data...", flush=True)
        data_dict = setup("all")
        emb_cache = _compute_all_embeddings(data_dict, models)

        print("Running individual model silhouette evaluations...", flush=True)
        for lang, texts in data_dict.items():
            if not texts:
                continue
            deberta.visualize_embeddings(
                texts, lang, f"deberta_{lang.lower()}_space", embedding_matrix=emb_cache["DeBERTa"].get(lang)
            )
            qwen.visualize_embeddings(
                texts, lang, f"qwen_{lang.lower()}_space", embedding_matrix=emb_cache["Qwen"].get(lang)
            )
            roberta.visualize_embeddings(
                texts, lang, f"xlmr_{lang.lower()}_space", embedding_matrix=emb_cache["XLM-RoBERTa"].get(lang)
            )

        print("\nGenerating combined model comparative UMAP scatterplots...", flush=True)
        visualize_multilingual_models_single_plot(
            data_dict,
            models,
            precomputed_embeddings=emb_cache,
        )

        print("\nEvaluating Cross-Lingual Cosine Similarities Across Models...", flush=True)
        all_sim_dfs = []
        for model_name in models:
            lang_embeddings = emb_cache[model_name]
            sim_df = compute_pairwise_language_similarities(lang_embeddings)
            if not sim_df.empty:
                sim_df.insert(0, "model", model_name)
                all_sim_dfs.append(sim_df)
                print(f"\n--- Cosine Similarity ({model_name}) ---", flush=True)
                for _, row in sim_df.iterrows():
                    print(
                        f"  {row['lang1']} vs {row['lang2']} | "
                        f"Mean Sim: {row['mean_cosine_similarity']:.4f} | "
                        f"Centroid Sim: {row['centroid_cosine_similarity']:.4f}",
                        flush=True,
                    )

        if all_sim_dfs:
            combined_sim_df = pd.concat(all_sim_dfs, ignore_index=True)
            combined_sim_df.to_csv("cross_lingual_cosine_similarity.csv", index=False)
            print("\nSaved cosine similarities to cross_lingual_cosine_similarity.csv", flush=True)

    if parse_out:
        parse_silhouette_scores("./results/silhouettescores.txt")

    print("Done!", flush=True)
