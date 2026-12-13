import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import time
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = {
    "qwen7b": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    "llama8b": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "phi35": "microsoft/Phi-3.5-mini-instruct",
}

SYSTEM_PROMPT = (
    "You are a strict retrieval-augmented assistant. Answer the user query using ONLY "
    "the provided context passages. Do not use outside knowledge or extrapolate beyond the text. "
    "If the provided context does not contain enough information to answer the query, reply concisely: "
    "'INSUFFICIENT_CONTEXT'."
)


def build_prompt(tokenizer, query: str, chunks: list[str]) -> str:
    context_block = "\n\n".join(
        [f"[Passage {i+1}]: {c}" for i, c in enumerate(chunks[:3])]
    )
    user_msg = f"Context:\n{context_block}\n\nQuery: {query}\n\nAnswer:"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{SYSTEM_PROMPT}\n\n{user_msg}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", choices=list(MODELS.keys()), required=True)
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1350)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    args = parser.parse_args()

    torch.manual_seed(42)
    model_id = MODELS[args.model_key]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"gen_{args.model_key}.jsonl"

    records = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    done_ids = set()
    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["pair_id"])

    pending = [r for r in records if r["pair_id"] not in done_ids]
    print(f"[{args.model_key}] Total: {len(records)} | Already done: {len(done_ids)} | Pending: {len(pending)}")
    if not pending:
        print("All records already completed.")
        return

    print(f"Loading model: {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if "bnb-4bit" in model_id:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            trust_remote_code=False,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=False,
        )
    model.eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    with open(out_file, "a", encoding="utf-8") as f_out:
        for start in tqdm(range(0, len(pending), args.batch_size), desc=args.model_key):
            batch = pending[start : start + args.batch_size]
            prompts = [build_prompt(tokenizer, r["query"], r["retrieved_chunks"]) for r in batch]

            t0 = time.perf_counter()
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(model.device)

            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            elapsed_per_item = (time.perf_counter() - t0) / len(batch)
            input_len = inputs["input_ids"].shape[1]

            for rec, out_ids in zip(batch, outputs):
                gen_tokens = out_ids[input_len:]
                answer_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                out_row = {
                    "pair_id": rec["pair_id"],
                    "sample_id": rec["sample_id"],
                    "retriever": rec["retriever"],
                    "generator": args.model_key,
                    "generator_hf_id": model_id,
                    "hit_at_1": rec["hit_at_1"],
                    "hit_at_3": rec["hit_at_3"],
                    "hit_at_5": rec["hit_at_5"],
                    "first_hit_rank": rec["first_hit_rank"],
                    "query": rec["query"],
                    "used_chunks": rec["retrieved_chunks"][:3],
                    "gold_context": rec["gold_context"],
                    "generated_answer": answer_text,
                    "latency_sec": round(elapsed_per_item, 4),
                }
                f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            f_out.flush()
            del inputs, outputs

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished! Saved generations to: {out_file}")


if __name__ == "__main__":
    main()
