import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("cross_lingual_cosine_similarity.csv")
    summary_df = df.groupby(['model', 'lang1', 'lang2']).agg(
        avg_mean_cos=('mean_cosine_similarity', 'mean'),
        avg_centroid_cos=('centroid_cosine_similarity', 'mean')
    ).reset_index()

    summary_df.to_latex(
        buf="avg-perlang-permodel.tex",   # Omit this argument to return a string instead
        index=False,               # Hides the DataFrame row index
        float_format="%.3f",       # Rounds floats to 2 decimal places
        column_format="lcccc",       # Aligns columns: left, center, center
        caption="This shows the average per model per language",   # Adds a table caption
        label="tab:avg-perlang-permodel",       # Adds a reference label
        escape=False
    )
