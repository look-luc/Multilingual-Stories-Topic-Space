import argparse
import math
import re
from pathlib import Path

import pandas as pd


# The CSV column names are mapped to the names used internally by this script.
COLUMN_ALIASES = {
    "n1": ["n1", "n_lang1"],
    "n2": ["n2", "n_lang2"],
    "mean_cos": ["mean_cos", "mean_cosine_similarity"],
    "centroid_cos": ["centroid_cos", "centroid_cosine_similarity"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known CSV column variants to the script's canonical names."""
    df = df.copy()
    rename_map = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        found = next((name for name in aliases if name in df.columns), None)
        if found is not None and found != canonical:
            rename_map[found] = canonical

    return df.rename(columns=rename_map)


def latex_escape(text: str) -> str:
    """Escape special LaTeX characters in strings."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = str(text)
    for char, replacement in replacements.items():
        escaped = escaped.replace(char, replacement)
    return escaped


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).lower()).strip("_")
    return slug or "model"


def export_pairwise_tables(
    df: pd.DataFrame,
    model_label: str,
    out_path: Path,
    rows_per_table: int = 55,
    dedupe_pairs: bool = True,
    min_samples: int = 1,
    include_counts: bool = True,
    decimals: int = 2,
    font_size: str = "scriptsize",
    tabcolsep: float = 3.0,
    arraystretch: float = 0.90,
) -> int:
    """Export one model's pairwise similarities as compact ACL table* floats."""
    work = normalize_columns(df)

    required = {
        "lang1", "lang2", "n1", "n2", "mean_cos", "centroid_cos"
    }
    missing = required - set(work.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns after recognizing common aliases: "
            f"{sorted(missing)}. Available columns: {list(work.columns)}"
        )

    if rows_per_table < 1:
        raise ValueError("rows_per_table must be at least 1.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")
    if decimals < 0:
        raise ValueError("decimals cannot be negative.")
    if font_size not in {"small", "footnotesize", "scriptsize", "tiny"}:
        raise ValueError("Invalid font size.")

    # Remove self-comparisons and rows with insufficient sample counts.
    work = work[work["lang1"].astype(str) != work["lang2"].astype(str)].copy()
    work["n1"] = pd.to_numeric(work["n1"], errors="coerce")
    work["n2"] = pd.to_numeric(work["n2"], errors="coerce")
    work["mean_cos"] = pd.to_numeric(work["mean_cos"], errors="coerce")
    work["centroid_cos"] = pd.to_numeric(work["centroid_cos"], errors="coerce")

    work = work.dropna(
        subset=["lang1", "lang2", "n1", "n2", "mean_cos", "centroid_cos"]
    )
    work = work[(work["n1"] >= min_samples) & (work["n2"] >= min_samples)]

    # Treat A-B and B-A as the same unordered pair, retaining one row.
    if dedupe_pairs:
        work["_pair"] = work.apply(
            lambda row: tuple(sorted((str(row["lang1"]), str(row["lang2"])))),
            axis=1,
        )
        work = work.drop_duplicates(subset="_pair", keep="first").drop(
            columns="_pair"
        )

    work = work.sort_values(
        by=["lang1", "lang2"],
        key=lambda col: col.astype(str),
    ).reset_index(drop=True)

    total_rows = len(work)
    table_count = max(1, math.ceil(total_rows / rows_per_table))
    slug = safe_slug(model_label)
    chunks = []

    for table_index in range(table_count):
        subset = work.iloc[
            table_index * rows_per_table : (table_index + 1) * rows_per_table
        ]

        if include_counts:
            column_spec = "llrrrr"
            header = (
                r"\toprule Lang 1 & Lang 2 & $N_1$ & $N_2$ "
                r"& Mean Cos. & Centroid Cos. \\"
            )
        else:
            column_spec = "llrr"
            header = (
                r"\toprule Lang 1 & Lang 2 "
                r"& Mean Cos. & Centroid Cos. \\"
            )

        lines = [
            r"\begin{table*}[t]",
            r"    \centering",
            f"    \\{font_size}",
            f"    \\setlength{{\\tabcolsep}}{{{tabcolsep:g}pt}}",
            f"    \\renewcommand{{\\arraystretch}}{{{arraystretch:g}}}",
            (
                f"    \\caption{{Pairwise cosine similarity across languages "
                f"for {latex_escape(model_label)} "
                f"({table_index + 1}/{table_count}).}}"
            ),
            f"    \\label{{tab:cos_sim_{slug}_{table_index + 1}}}",
            f"    \\begin{{tabular}}{{{column_spec}}}",
            f"        {header}",
            r"        \midrule",
        ]

        for _, row in subset.iterrows():
            lang1 = latex_escape(row["lang1"])
            lang2 = latex_escape(row["lang2"])
            mean_cos = f"{row['mean_cos']:.{decimals}f}"
            centroid_cos = f"{row['centroid_cos']:.{decimals}f}"

            if include_counts:
                n1 = int(row["n1"])
                n2 = int(row["n2"])
                lines.append(
                    f"        {lang1} & {lang2} & {n1} & {n2} "
                    f"& {mean_cos} & {centroid_cos} \\\\"
                )
            else:
                lines.append(
                    f"        {lang1} & {lang2} "
                    f"& {mean_cos} & {centroid_cos} \\\\"
                )

        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table*}",
        ])
        chunks.append("\n".join(lines))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    return table_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export pairwise cosine similarity CSV data to ACL LaTeX tables."
    )
    parser.add_argument("--input_csv", type=Path, required=True)
    parser.add_argument("--output_tex", type=Path, required=True)
    parser.add_argument(
        "--model_label",
        type=str,
        default="all",
        help=(
            "Model to export. Use a model name (e.g. DeBERTa), or 'all' "
            "to create one .tex file per model (default: all)."
        ),
    )
    parser.add_argument("--rows_per_table", type=int, default=55)
    parser.add_argument("--min_samples", type=int, default=1)
    parser.add_argument("--keep_symmetric", action="store_true")
    parser.add_argument("--omit_counts", action="store_true")
    parser.add_argument("--decimals", type=int, default=2)
    parser.add_argument(
        "--font_size",
        choices=["small", "footnotesize", "scriptsize", "tiny"],
        default="scriptsize",
    )
    parser.add_argument("--tabcolsep", type=float, default=3.0)
    parser.add_argument("--arraystretch", type=float, default=0.90)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    df = normalize_columns(df)

    # If the CSV contains a model column, export either one selected model
    # or one separate file for every model.
    if "model" in df.columns:
        available_models = df["model"].dropna().astype(str).unique().tolist()

        if args.model_label.strip().lower() == "all":
            selected_models = available_models
        else:
            selected_models = [
                model for model in available_models
                if model.casefold() == args.model_label.casefold()
            ]
            if not selected_models:
                raise ValueError(
                    f"Model '{args.model_label}' was not found. "
                    f"Available models: {available_models}"
                )

        for model in selected_models:
            model_df = df[df["model"].astype(str) == model].copy()

            if len(selected_models) == 1:
                output_path = args.output_tex
            else:
                output_path = args.output_tex.with_name(
                    f"{args.output_tex.stem}_{safe_slug(model)}"
                    f"{args.output_tex.suffix}"
                )

            count = export_pairwise_tables(
                df=model_df,
                model_label=model,
                out_path=output_path,
                rows_per_table=args.rows_per_table,
                dedupe_pairs=not args.keep_symmetric,
                min_samples=args.min_samples,
                include_counts=not args.omit_counts,
                decimals=args.decimals,
                font_size=args.font_size,
                tabcolsep=args.tabcolsep,
                arraystretch=args.arraystretch,
            )
            print(
                f"{model}: wrote {count} table(s), "
                f"{len(model_df)} source rows -> {output_path}"
            )
    else:
        if args.model_label.strip().lower() == "all":
            raise ValueError(
                "The CSV has no 'model' column. Supply --model_label "
                "to name the model represented by this file."
            )

        count = export_pairwise_tables(
            df=df,
            model_label=args.model_label,
            out_path=args.output_tex,
            rows_per_table=args.rows_per_table,
            dedupe_pairs=not args.keep_symmetric,
            min_samples=args.min_samples,
            include_counts=not args.omit_counts,
            decimals=args.decimals,
            font_size=args.font_size,
            tabcolsep=args.tabcolsep,
            arraystretch=args.arraystretch,
        )
        print(f"Wrote {count} table(s) -> {args.output_tex}")


if __name__ == "__main__":
    main()
