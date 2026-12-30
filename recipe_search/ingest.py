"""Load recipes into Pinecone with LangChain.

    python -m recipe_search.ingest --limit 500            # start small while testing
    python -m recipe_search.ingest                        # all ~6,700 recipes into BOTH indexes
    python -m recipe_search.ingest --target sparse        # only the keyword index (dense already loaded)

Pipeline:  CSV -> clean (recipes.py) -> Documents -> Embeddings -> VectorStore
           (done twice: dense embeddings for meaning, sparse for keywords)
"""
import argparse
import random
import time

import config
from recipe_search.recipes import load_recipes, to_document
from recipe_search.vectorstore import get_sparse_store, get_vectorstore

BATCH = 96  # Pinecone's hosted embedding models accept up to 96 texts per call


def upload(store, docs, label):
    for start in range(0, len(docs), BATCH):
        batch = docs[start:start + BATCH]
        for attempt in range(5):
            try:
                # add_documents: embeds page_content, then upserts vector + metadata.
                # Passing ids makes re-runs overwrite instead of duplicating.
                store.add_documents(batch, ids=[d.id for d in batch])
                break
            except Exception as e:  # usually a rate limit on the free tier
                wait = 15 * (attempt + 1)
                print(f"  retrying in {wait}s ({str(e)[:80]})")
                time.sleep(wait)
        else:
            raise SystemExit("Too many errors, stopping. Re-run later; it's safe to repeat.")
        print(f"  [{label}] added {start + len(batch)}/{len(docs)}")
    stats = store.index.describe_index_stats()
    print(f"[{label}] done: {stats['total_vector_count']} records in index")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only load the first N recipes")
    ap.add_argument("--target", choices=["both", "dense", "sparse"], default="both")
    args = ap.parse_args()

    recipes = load_recipes(str(config.DATA_FILE))
    if args.limit:
        # Shuffle with a fixed seed so a small sample still mixes cuisines,
        # but always keep every Maharashtrian recipe.
        random.Random(42).shuffle(recipes)
        maha = [r for r in recipes if r["cuisine"] == "Maharashtrian"]
        rest = [r for r in recipes if r["cuisine"] != "Maharashtrian"]
        recipes = (maha + rest)[: args.limit]
    docs = [to_document(r) for r in recipes]
    print(f"Loaded {len(docs)} recipes as LangChain Documents")

    if args.target in ("both", "dense"):
        upload(get_vectorstore(create_if_missing=True), docs, "dense")
    if args.target in ("both", "sparse"):
        upload(get_sparse_store(create_if_missing=True), docs, "sparse")


if __name__ == "__main__":
    main()
