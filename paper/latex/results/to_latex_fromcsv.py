import pandas as pd

df = pd.read_csv("silhouette_scores_table.csv")

# Generate clean LaTeX code using booktabs styling
latex_code = df.to_latex(
    index=False,
    float_format="%.2f",  # Rounds floats to 2 decimal places
    caption="Your Table Caption",
    label="tab:my_table",
)

# Save directly to a .tex file
with open("table.tex", "w") as f:
    f.write(latex_code)
