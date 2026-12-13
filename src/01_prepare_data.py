import json
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset

SEED = 42
SAMPLE_SIZE = 600
DATASET_NAME = "wandb/RAGTruth-processed"
OUT_DIR = Path("D:/rag-failure-taxonomy/data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_query_and_context(row: dict) -> tuple[str, str]:
    # Inspect common column names across RAGTruth-processed schemas
    query_candidates = ["query", "question", "prompt", "instruction"]
    context_candidates = ["context", "contexts", "passages", "document", "source_text"]

    query = ""
    for col in query_candidates:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            query = val.strip()
            break

    context = ""
    for col in context_candidates:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            context = val.strip()
            break
        if isinstance(val, list) and len(val) > 0:
            context = "\n\n".join(str(x).strip() for x in val if str(x).strip())
            break

    return query, context


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def main() -> None:
    np.random.seed(SEED)
    print(f"Loading dataset: {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME)

    # Combine available splits or prefer 'test' / 'train'
    frames = []
    for split_name in ds.keys():
        df_split = ds[split_name].to_pandas()
        df_split["_split"] = split_name
        frames.append(df_split)
    df_all = pd.concat(frames, ignore_index=True)

    print("Available columns:", list(df_all.columns))

    records = []
    for idx, row in df_all.iterrows():
        row_dict = row.to_dict()
        query, context = extract_query_and_context(row_dict)
        if not query or not context:
            continue

        chunks = chunk_text(context, chunk_size=350, overlap=50)
        if not chunks:
            continue

        records.append(
            {
                "sample_id": f"rag_{idx}",
                "source_split": row_dict.get("_split", "unknown"),
                "query": query,
                "gold_context": context,
                "chunks": chunks,
                "num_chunks": len(chunks),
            }
        )

    df_clean = pd.DataFrame(records)
    if len(df_clean) == 0:
        raise RuntimeError(
            "0 valid rows extracted. Print df_all.iloc[0].to_dict() to inspect exact column names."
        )

    n_take = min(SAMPLE_SIZE, len(df_clean))
    df_sub = df_clean.sample(n=n_take, random_state=SEED).reset_index(drop=True)

    # Save JSONL for Colab / downstream scripts
    jsonl_path = OUT_DIR / "ragtruth_subset_600.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in df_sub.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Save metadata summary without huge chunk arrays for fast inspection
    meta_path = OUT_DIR / "ragtruth_subset_600_summary.csv"
    df_sub[["sample_id", "source_split", "num_chunks"]].to_csv(meta_path, index=False)

    print(f"Saved {len(df_sub)} deterministic samples to: {jsonl_path}")
    print(f"Saved summary CSV to: {meta_path}")


if __name__ == "__main__":
    main()
