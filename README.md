# Multilingual Stories Topic Space
## Description
This research is an exploratory study on multilingual representation geometry and topic bias on story-telling in underrepresented languages, highlighting both the broad regional/family patterns and the risks of flattening cultural or domain differences.
## Run
```bash
git clone https://github.com/look-luc/Multilingual-Stories-Topic-Space.git
uv sync
uv run run.py --full_pass # To run the embedding space, cosine similarity, and silhouette score
uv run run.py --lda #To run just the LDA portion
```
