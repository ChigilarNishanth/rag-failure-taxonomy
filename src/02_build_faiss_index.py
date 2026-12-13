import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import pickle
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("D:/rag-failure-taxonomy/data/processed/ragtruth_subset_600.jsonl")
OUT_DIR = Path("D:/rag-failure-taxonomy/data/processed")
RETRIEVERS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "e5-small": "intfloat/e5-small-v2",
}


def format_passage(model_key: str, text: str) -> str:
    return f"passage: {text}" if model_key == "e5-small" else text


def format_query(model_key: str, query: str) -> str:
    return f"query: {query}" if model_key == "e5-small" else query


def main() -> None:
    samples = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    chunk_records = []
    for s in samples:
        for c_idx, chunk_str in enumerate(s["chunks"]):
            chunk_records.append(
                {
                    "sample_id": s["sample_id"],
                    "chunk_idx": c_idx,
                    "text": chunk_str,
                }
            )

    texts = [r["text"] for r in chunk_records]
    print(f"Loaded {len(samples)} samples totaling {len(texts)} chunks.")

    for short_name, hf_model in RETRIEVERS.items():
        print(f"\nEncoding chunks with {short_name} ({hf_model}) ...")
        model = SentenceTransformer(hf_model)

        formatted_passages = [format_passage(short_name, t) for t in texts]
        emb_passages = model.encode(
            formatted_passages,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dim = emb_passages.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_passages)

        index_file = OUT_DIR / f"faiss_{short_name}.faiss"
        meta_file = OUT_DIR / f"chunks_{short_name}.pkl"
        faiss.write_index(index, str(index_file))
        with open(meta_file, "wb") as f:
            pickle.dump(chunk_records, f)

        queries = [format_query(short_name, s["query"]) for s in samples]
        emb_queries = model.encode(
            queries,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

        for k in [1, 3, 5]:
            _, indices = index.search(emb_queries, k)
            hits = 0
            for q_idx, s in enumerate(samples):
                gold_set = set(s["chunks"])
                retrieved_texts = {chunk_records[i]["text"] for i in indices[q_idx] if i >= 0}
                if gold_set & retrieved_texts:
                    hits += 1
            print(f"[{short_name}] Context Recall@{k}: {hits / len(samples):.4f} ({hits}/{len(samples)})")

        print(f"Saved index: {index_file}")


if __name__ == "__main__":
    main()
