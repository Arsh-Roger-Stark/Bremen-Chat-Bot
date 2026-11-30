"""Make our own report vectors with a Gemini embedding model (only needed if check_embeddings.py finds no match).

    python build_embeddings.py

Embeds title + description of every report in small batches and saves progress after each batch to
data/our_embeddings.parquet, so you can stop and rerun it (for example when the free daily quota runs out).
At the end it prints the lines to add to .env.
"""
from __future__ import annotations
import os
import time
import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)
DATA = os.getenv("CRIME_DATA_PATH", "./data/bremen_crime_data_2026.parquet")
OUT = "./data/our_embeddings.parquet"
MODEL = os.getenv("EMBEDDING_MODEL", "").strip()  # empty: use the first Gemini embedding model on your account
BATCH = 50


def main():
    from google import genai
    from google.genai import types, errors
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    global MODEL
    if not MODEL:
        MODEL = next(m.name.removeprefix("models/") for m in client.models.list() if "embed" in m.name.lower())
    df = pd.read_parquet(DATA)[["url", "title_en", "description_en"]].drop_duplicates("url")
    done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["url", "vector"])
    todo = df[~df["url"].isin(done["url"])]
    print(f"{len(done)} reports already embedded, {len(todo)} to go, model {MODEL}")
    cfg = types.EmbedContentConfig(output_dimensionality=768, task_type="RETRIEVAL_DOCUMENT")
    for start in range(0, len(todo), BATCH):
        chunk = todo.iloc[start:start + BATCH]
        texts = (chunk["title_en"].fillna("") + ". " + chunk["description_en"].fillna("").str[:2000]).tolist()
        for attempt in range(5):
            try:
                r = client.models.embed_content(model=MODEL, contents=texts, config=cfg)
                break
            except errors.ClientError as exc:
                if exc.code == 429 and attempt < 4:
                    print("  rate limit, waiting 60 s ...")
                    time.sleep(60)
                    continue
                raise
        new = pd.DataFrame({"url": chunk["url"].tolist(), "vector": [list(e.values) for e in r.embeddings]})
        done = pd.concat([done, new], ignore_index=True)
        done.to_parquet(OUT, index=False)
        print(f"  {len(done)}/{len(df)} saved")
    print("\nDone. Add these lines to .env:")
    print(f"EMBEDDING_MODEL={MODEL}")
    print("EMBEDDING_QUERY_TASK=RETRIEVAL_QUERY")
    print(f"CUSTOM_EMBEDDINGS_PATH={OUT}")


if __name__ == "__main__":
    main()
