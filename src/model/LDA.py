from itertools import combinations

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr
from sklearn.cross_decomposition import CCA


class LDA:

    def __init__(
        self, docs, num_topics=10, passes=20, iterations=400, random_state=42
    ) -> None:
        self.processed_docs = [doc.lower().split() for doc in docs if doc]

        if not self.processed_docs:
            raise ValueError("No documents provided for LDA training.")

        self.num_topics = num_topics
        self.dictionary = Dictionary(self.processed_docs)
        self.dictionary.filter_extremes(no_below=2, no_above=0.9)

        self.corpus = [self.dictionary.doc2bow(doc) for doc in self.processed_docs]

        self.lda_model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=num_topics,
            passes=passes,
            iterations=iterations,
            alpha="auto",
            eta="auto",
            random_state=random_state,
        )

    def get_topic_word_matrix(self) -> np.ndarray:
        """Returns dense probability matrix of shape (num_topics, vocab_size)."""
        return self.lda_model.get_topics()

    def get_doc_topic_matrix(self, minimum_probability: float = 0.0) -> np.ndarray:
        """Returns dense document-topic matrix of shape (num_docs, num_topics)."""
        doc_topics = np.zeros(
            (len(self.corpus), self.num_topics), dtype=np.float64
        )
        for doc_idx, bow in enumerate(self.corpus):
            for topic_id, prob in self.lda_model.get_document_topics(
                bow, minimum_probability=minimum_probability
            ):
                doc_topics[doc_idx, topic_id] = prob
        return doc_topics


def _cca_1d_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Computes first canonical correlation between two 1D observation vectors."""
    if np.std(vec_a) == 0 or np.std(vec_b) == 0:
        return 0.0
    cca = CCA(n_components=1)
    u, v = cca.fit_transform(vec_a.reshape(-1, 1), vec_b.reshape(-1, 1))
    if np.std(u[:, 0]) == 0 or np.std(v[:, 0]) == 0:
        return 0.0
    return float(np.corrcoef(u[:, 0], v[:, 0])[0, 1])


def evaluate_all_topic_combinations(
    lda_wrapper: LDA, subspace_pairs: list[tuple[list[int], list[int]]]|None = None
):
    """Computes JSD and CCA across all pairwise topic combinations and optional

    subspace pairs, returning DataFrames and ready-to-compile LaTeX tables.
    """
    topic_word_dists = lda_wrapper.get_topic_word_matrix()
    doc_topic_dists = lda_wrapper.get_doc_topic_matrix()
    num_topics = topic_word_dists.shape[0]

    pairwise_rows = []
    for i, j in combinations(range(num_topics), 2):
        p_word = topic_word_dists[i]
        q_word = topic_word_dists[j]

        # Jensen-Shannon Divergence (squared JS distance from SciPy)
        jsd = float(jensenshannon(p_word, q_word) ** 2)

        # Pairwise word-distribution Pearson correlation & 1D CCA
        word_pearson, _ = pearsonr(p_word, q_word)
        word_cca = _cca_1d_vectors(p_word, q_word)

        # Document-level 1D CCA across all documents
        doc_cca = _cca_1d_vectors(doc_topic_dists[:, i], doc_topic_dists[:, j])

        pairwise_rows.append({
            "Topic Pair": f"T{i} vs. T{j}",
            "JSD": jsd,
            "Word Pearson r": float(word_pearson),
            "Word CCA": word_cca,
            "Doc CCA": doc_cca,
        })

    pairwise_df = pd.DataFrame(pairwise_rows)

    pairwise_latex = pairwise_df.to_latex(
        index=False,
        float_format="%.4f",
        caption=(
            "Pairwise Jensen-Shannon Divergence (JSD) and Canonical Correlation"
            " Analysis (CCA) Across LDA Topics"
        ),
        label="tab:lda_pairwise_metrics",
        column_format="lcccc",
        escape=True,
    )

    # Optional multi-topic subspace CCA (e.g., comparing groups of topics over vocabulary)
    subspace_df = None
    subspace_latex = None
    if subspace_pairs:
        subspace_rows = []
        for idx, (group_a, group_b) in enumerate(subspace_pairs):
            if not group_a or not group_b:
                raise ValueError(
                    f"Subspace pair at index {idx} must have non-empty topic"
                    " lists."
                )
            max_t = max(max(group_a), max(group_b))
            if max_t >= num_topics:
                raise IndexError(
                    f"Topic index {max_t} out of bounds for model with"
                    f" {num_topics} topics."
                )

            # Transpose to (vocab_size, num_topics_in_group) so vocabulary rows are samples
            X = topic_word_dists[group_a].T
            Y = topic_word_dists[group_b].T

            n_comp = min(len(group_a), len(group_b), 1)
            cca = CCA(n_components=n_comp)
            x_c, y_c = cca.fit_transform(X, Y)
            if np.std(x_c[:, 0]) == 0 or np.std(y_c[:, 0]) == 0:
                sub_corr = 0.0
            else:
                sub_corr = float(np.corrcoef(x_c[:, 0], y_c[:, 0])[0, 1])

            subspace_rows.append({
                "Subspace A": str(group_a),
                "Subspace B": str(group_b),
                "Canonical Corr.": sub_corr,
            })

        subspace_df = pd.DataFrame(subspace_rows)
        subspace_latex = subspace_df.to_latex(
            index=False,
            float_format="%.4f",
            caption=(
                "Multi-Topic Subspace Canonical Correlation Analysis Over"
                " Vocabulary Distributions"
            ),
            label="tab:lda_subspace_cca",
            column_format="llc",
            escape=True,
        )

    return pairwise_df, pairwise_latex, subspace_df, subspace_latex
