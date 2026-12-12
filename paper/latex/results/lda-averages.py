import pandas as pd

df = pd.read_csv("all_languages_topic_jsd_cca.csv")

metrics = ["JSD", "Word Pearson r", "Word CCA", "Doc CCA"]
summary = (
    df.groupby("Language")[metrics]
    .agg(["mean", "std"])
)

# Optional: sort by mean JSD (lowest divergence first)
summary = summary.sort_values(("JSD", "mean"))

lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Mean $\pm$ SD pairwise LDA topic metrics across languages.}",
    r"\label{tab:lda_lang_averages}",
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Language & JSD & Word Pearson $r$ & Word CCA & Doc CCA \\",
    r"\midrule",
]

for lang, row in summary.iterrows():
    cells = [lang]
    for m in metrics:
        mu = row[(m, "mean")]
        sd = row[(m, "std")]
        cells.append(f"{mu:.3f} $\\pm$ {sd:.3f}")
    lines.append(" & ".join(cells) + r" \\")

lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
print("\n".join(lines))
