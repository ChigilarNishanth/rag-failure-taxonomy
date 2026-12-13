import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import pickle
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("D:/rag-failure-taxonomy/data/processed/ragtruth_subset_600.jsonl")
PROC_DIR = Path("D:/rag-failure-taxonomy/data/processed")
RES_DIR = Path("D:/rag-failure-taxonomy/results")
RES_DIR.mkdir(parents=True, exist_ok=True)

RETRIEVERS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "e5-small": "intfloat/e5-small-v2",
}


def format_query(model_key: str, query: str) -> str:
    return f"query: {query}" if model_key == "e5-small" else query


def main() -> None:
    samples = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    all_exported_rows = []
    summary_rows = []

    for short_name, hf_model in RETRIEVERS.items():
        print(f"Exporting top-5 contexts for {short_name} ...")
        index = faiss.read_index(str(PROC_DIR / f"faiss_{short_name}.faiss"))
        with open(PROC_DIR / f"chunks_{short_name}.pkl", "rb") as f:
            chunk_records = pickle.load(f)

        model = SentenceTransformer(hf_model)
        queries = [format_query(short_name, s["query"]) for s in samples]
        emb_queries = model.encode(
            queries,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

        scores, indices = index.search(emb_queries, 5)

        hits_1, hits_3, hits_5 = 0, 0, 0
        mrr_5_total = 0.0

        for q_idx, s in enumerate(samples):
            gold_set = set(s["chunks"])
            top_chunks = []
            top_scores = []
            first_hit_rank = None

            for rank_idx, (chunk_id, score) in enumerate(zip(indices[q_idx], scores[q_idx]), start=1):
                if chunk_id < 0:
                    continue
                rec = chunk_records[chunk_id]
                top_chunks.append(rec["text"])
                top_scores.append(float(score))
                if first_hit_rank is None and rec["text"] in gold_set:
                    first_hit_rank = rank_idx

            h1 = int(first_hit_rank is not None and first_hit_rank <= 1)
            h3 = int(first_hit_rank is not None and first_hit_rank <= 3)
            h5 = int(first_hit_rank is not None and first_hit_rank <= 5)
            rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

            hits_1 += h1
            hits_3 += h3
            hits_5 += h5
            mrr_5_total += rr

            all_exported_rows.append(
                {
                    "pair_id": f"{s['sample_id']}__{short_name}",
                    "sample_id": s["sample_id"],
                    "retriever": short_name,
                    "query": s["query"],
                    "gold_context": s["gold_context"],
                    "retrieved_chunks": top_chunks,
                    "retrieved_scores": top_scores,
                    "hit_at_1": h1,
                    "hit_at_3": h3,
                    "hit_at_5": h5,
                    "first_hit_rank": first_hit_rank if first_hit_rank is not None else -1,
                }
            )

        n = len(samples)
        summary_rows.append(
            {
                "retriever": short_name,
                "num_queries": n,
                "recall_at_1": round(hits_1 / n, 4),
                "recall_at_3": round(hits_3 / n, 4),
                "recall_at_5": round(hits_5 / n, 4),
                "mrr_at_5": round(mrr_5_total / n, 4),
            }
        )

    out_jsonl = PROC_DIR / "retrieval_top5_all.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in all_exported_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Note: results/*.csv is gitignored by default, so we save a tracked copy in data/processed/
    summary_df = pd.DataFrame(summary_rows)
    tracked_csv = PROC_DIR / "retrieval_metrics_summary.csv"
    summary_df.to_csv(tracked_csv, index=False)

    print("\n--- Retrieval Summary ---")
    print(summary_df.to_string(index=False))
    print(f"\nExported {len(all_exported_rows)} pairs to: {out_jsonl}")
    print(f"Saved summary table to: {tracked_csv}")


if __name__ == "__main__":
    main()
