"""Find out which model made the dataset's 768-number embeddings, so questions can be embedded the same way.

Run once on your computer (needs GEMINI_API_KEY in .env):
    python check_embeddings.py            # tries Gemini embedding models
    python check_embeddings.py --local    # also tries common open-source models (needs sentence-transformers)

If a model matches (similarity close to 1.0), the script prints the lines to put in .env.
If nothing matches, run build_embeddings.py to make our own vectors instead.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)
DATA = os.getenv("CRIME_DATA_PATH", "./data/bremen_crime_data_2026.parquet")
MATCH = 0.98  # cosine similarity that counts as "same model"


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    df = pd.read_parquet(DATA).sample(4, random_state=1)
    titles, stored = df["title_en"].tolist(), df["title_en_embeddings768"].tolist()
    results = []

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    names = [m.name.removeprefix("models/") for m in client.models.list() if "embed" in m.name.lower()]
    print("Gemini embedding models on your account:", ", ".join(names) or "none")
    for model in names:
        for task in [None, "RETRIEVAL_DOCUMENT", "SEMANTIC_SIMILARITY"]:
            try:
                cfg = types.EmbedContentConfig(output_dimensionality=768, task_type=task)
                r = client.models.embed_content(model=model, contents=titles, config=cfg)
                sims = [cosine(e.values, s) for e, s in zip(r.embeddings, stored)]
                results.append((float(np.mean(sims)), f"gemini:{model}", task))
                print(f"  {model:35s} task={str(task):20s} similarity={np.mean(sims):.3f}")
            except Exception as exc:
                print(f"  {model:35s} task={str(task):20s} failed: {str(exc)[:80]}")

    if "--local" in sys.argv:
        from sentence_transformers import SentenceTransformer
        for name, prefix in [("sentence-transformers/all-mpnet-base-v2", ""),
                             ("sentence-transformers/multi-qa-mpnet-base-cos-v1", ""),
                             ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
                             ("BAAI/bge-base-en-v1.5", ""), ("thenlper/gte-base", ""),
                             ("intfloat/e5-base-v2", "passage: ")]:
            try:
                vecs = SentenceTransformer(name).encode([prefix + t for t in titles])
                sims = [cosine(v, s) for v, s in zip(vecs, stored)]
                results.append((float(np.mean(sims)), f"local:{name}", None))
                print(f"  {name:55s} similarity={np.mean(sims):.3f}")
            except Exception as exc:
                print(f"  {name:55s} failed: {str(exc)[:80]}")

    if not results:
        print("\nNo model could be tested.")
        return
    best = max(results)
    print(f"\nBest match: {best[1]} (task={best[2]}) with similarity {best[0]:.3f}")
    if best[0] >= MATCH and best[1].startswith("gemini:"):
        print("\nMATCH. Add these lines to .env:")
        print(f"EMBEDDING_MODEL={best[1].removeprefix('gemini:')}")
        print(f"EMBEDDING_QUERY_TASK={'RETRIEVAL_QUERY' if best[2] == 'RETRIEVAL_DOCUMENT' else (best[2] or 'NONE')}")
    elif best[0] >= MATCH:
        print("\nMATCH with an open-source model. Tell Claude which one; it needs a small code change to use it.")
    else:
        print("\nNo match. Run: python build_embeddings.py   (makes our own vectors with Gemini)")


if __name__ == "__main__":
    main()
