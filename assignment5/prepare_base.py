"""Recreate the Module 9 GPT-2 checkpoint for the Assignment 5 API."""
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

BASE_MODEL = "openai-community/gpt2"
BASE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DATASET = "berkeley-nest/Nectar"
DATASET_REVISION = "03ed7ecdf43a0f7f34a697ea8d927930a5e3645f"
MAX_TOKENS = 384


def read_examples(tokenizer, parquet, size):
    batches = pq.ParquetFile(parquet).iter_batches(
        batch_size=256, columns=["prompt", "answers", "turns", "good_natured"]
    )
    rows = (row for batch in batches for row in batch.to_pylist())
    seen = set()
    examples = []
    for row in rows:
        if row["turns"] != 1 or not row["good_natured"]:
            continue
        prompt = row["prompt"].strip()
        if not (prompt.startswith("Human:") and prompt.endswith("Assistant:")):
            continue
        question = prompt.removeprefix("Human:").removesuffix("Assistant:").strip()
        key = " ".join(question.casefold().split())
        best = next((a["answer"].strip() for a in row["answers"] if a["rank"] == 1), "")
        if not key or key in seen or not best:
            continue
        prefix = tokenizer.encode(f"Human: {question}\n\nAssistant:", add_special_tokens=False, verbose=False)
        answer = tokenizer.encode(" " + best, add_special_tokens=False, verbose=False) + [tokenizer.eos_token_id]
        if len(prefix) + len(answer) > MAX_TOKENS:
            continue
        seen.add(key)
        examples.append((prefix + answer, [-100] * len(prefix) + answer))
        if len(examples) == size:
            return examples
    raise ValueError("Nectar did not provide enough eligible examples.")


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (tokens, targets) in enumerate(batch):
        ids[i, :len(tokens)] = torch.tensor(tokens)
        labels[i, :len(tokens)] = torch.tensor(targets)
        mask[i, :len(tokens)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def answer_loss(model, batch, device):
    # GPT-2 predicts token t+1 from position t. Project only answer positions
    # to vocabulary logits to avoid allocating scores for the masked prompt.
    labels = batch["labels"][:, 1:]
    rows, positions = (labels != -100).nonzero(as_tuple=True)
    hidden = model.transformer(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        use_cache=False,
    ).last_hidden_state
    logits = model.lm_head(hidden[rows.to(device), positions.to(device)])
    return torch.nn.functional.cross_entropy(logits, labels[rows, positions].to(device))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    nll = tokens = 0
    for batch in loader:
        count = (batch["labels"][:, 1:] != -100).sum().item()
        nll += answer_loss(model, batch, device).item() * count
        tokens += count
    return math.exp(nll / tokens)


def make_optimizer(model):
    params = list(model.parameters())
    elements = sum(param.numel() for param in params)
    # File-backed FP32 moments let Linux reclaim idle pages under memory pressure.
    # The mappings stay valid on Linux after the temporary files are unlinked.
    with TemporaryDirectory() as directory:
        mean = torch.from_file(str(Path(directory) / "mean"), shared=True, size=elements)
        variance = torch.from_file(str(Path(directory) / "variance"), shared=True, size=elements)
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0, fused=True)
    offset = 0
    for param in params:
        end = offset + param.numel()
        optimizer.state[param] = {
            "step": torch.zeros((), dtype=torch.float32),
            "exp_avg": mean[offset:end].view_as(param),
            "exp_avg_sq": variance[offset:end].view_as(param),
        }
        offset = end
    return optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("GPT2_BASE_DIR", "/models/gpt2-nectar")))
    args = parser.parse_args()
    if args.output.exists():
        required = ("config.json", "model.safetensors", "tokenizer.json")
        if not all((args.output / name).is_file() for name in required):
            parser.error(f"Existing checkpoint at {args.output} is incomplete.")
        print(f"Reusing checkpoint at {args.output}.", flush=True)
        return

    train_size, test_size, batch_size = 200, 40, 4
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cpu"
    revision = BASE_REVISION if args.base_model == BASE_MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    parquet = args.parquet or hf_hub_download(
        repo_id=DATASET, repo_type="dataset", revision=DATASET_REVISION,
        filename="default/train/0000.parquet",
    )
    examples = read_examples(tokenizer, parquet, train_size + test_size)
    order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(42)).tolist()
    train = [examples[i] for i in order[:train_size]]
    test = [examples[i] for i in order[train_size:]]

    def pad(batch):
        return collate(batch, tokenizer.pad_token_id)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=pad)
    test_loader = DataLoader(test, batch_size=batch_size, collate_fn=pad)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, revision=revision, use_safetensors=True).to(device)
    model.config.use_cache = False
    base_ppl = evaluate(model, test_loader, device)
    print(f"Device: {device}. Base held-out perplexity: {base_ppl:.2f}", flush=True)
    optimizer = make_optimizer(model)
    total_steps = len(train_loader)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for step, batch in enumerate(train_loader, start=1):
        answer_counts = (batch["labels"][:, 1:] != -100).sum(dim=1)
        answer_total = answer_counts.sum().item()
        batch_loss = 0.0
        # Preserve batch-size-four updates while limiting activations to one example.
        for i, count in enumerate(answer_counts.tolist()):
            example = {name: tensor[i:i + 1] for name, tensor in batch.items()}
            loss = answer_loss(model, example, device) * (count / answer_total)
            loss.backward()
            batch_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        if step == 1 or step % 10 == 0 or step == total_steps:
            print(f"Step {step}/{total_steps}: loss {batch_loss:.3f}", flush=True)

    del optimizer, schedule
    model.gradient_checkpointing_disable()
    tuned_ppl = evaluate(model, test_loader, device)
    metrics = {
        "base_model": BASE_MODEL,
        "dataset": DATASET,
        "train_examples": len(train),
        "test_examples": len(test),
        "epochs": 1,
        "batch_size": batch_size,
        "seed": 42,
        "base_test_answer_perplexity": base_ppl,
        "fine_tuned_test_answer_perplexity": tuned_ppl,
    }
    print(json.dumps(metrics, indent=2), flush=True)
    model.config.use_cache = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        target = Path(temporary) / "checkpoint"
        model.save_pretrained(target)
        tokenizer.save_pretrained(target)
        (target / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        os.rename(target, args.output)


if __name__ == "__main__":
    main()
