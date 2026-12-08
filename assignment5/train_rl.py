"""Post-train the Module 9 GPT-2 checkpoint with group-baselined REINFORCE."""
import argparse
import json
import re
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from questions import HELD_OUT, TRAIN

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = HERE.parent / "Module 9/text-generation-api/models/gpt2-nectar"
PREFIX = "The answer is "
FORMAT = re.compile(r"The answer is [^.!?\n]+\.")
TURN_STOPS = ("\nHuman:", "\nQuestion:", "\nContext:", "\nAssistant:")
MAX_NEW_TOKENS = 24
TEMPERATURE = 0.85
TRAIN_SEED = 42
EVAL_SEED = 2026


def prompt(context, question):
    return (
        "Human: Read the context and use the illustrated answer format.\n"
        "Context: Oslo is the capital of Norway.\nQuestion: What is Norway's capital?\n\n"
        "Assistant: The answer is Oslo.\n\n"
        f"Human: Context: {context}\nQuestion: {question}\n\nAssistant:"
    )


def grade(text, references):
    text = text.strip()
    exact_format = FORMAT.fullmatch(text) is not None
    mentions_reference = any(
        re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", text, flags=re.IGNORECASE) is not None
        for answer in references
    )
    prefix_reward = int(text.startswith(PREFIX))
    ending_reward = int(text.endswith(".") and "\n" not in text)
    # Give formatting credit only when the sampled text includes the reference.
    reward = 0 if not mentions_reference else 3 + prefix_reward + ending_reward + 2 * exact_format
    return {
        "format_ok": exact_format,
        "mentions_reference": mentions_reference,
        "reward": reward,
    }


def load_policy(base_dir, adapter_dir=None):
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir, local_files_only=True)
    return model.eval(), tokenizer


@torch.no_grad()
def rollouts(model, tokenizer, context, question, count):
    encoded = tokenizer(prompt(context, question), return_tensors="pt").to(model.device)
    input_ids = encoded.input_ids.repeat(count, 1)
    prompt_length = input_ids.shape[1]
    if prompt_length + MAX_NEW_TOKENS > model.config.max_position_embeddings:
        raise ValueError("Context and question exceed the GPT-2 token budget.")
    sequences = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_k=0,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        stop_strings=TURN_STOPS,
        tokenizer=tokenizer,
        use_cache=True,
    )
    completion_ids = sequences[:, prompt_length:]
    texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    # A transcript's next role is outside the assistant reply. Stop at those
    # markers for both policies, without inserting a prefix or punctuation.
    boundary = re.compile("|".join(re.escape(marker) for marker in TURN_STOPS))
    eos = completion_ids.eq(tokenizer.eos_token_id)
    mask = (eos.cumsum(dim=1) - eos.to(torch.long)).eq(0)
    for i, (ids, text) in enumerate(zip(completion_ids, texts)):
        if boundary.search(text):
            # A stop marker ends the sampled trajectory before EOS padding.
            for count in range(1, len(ids) + 1):
                if boundary.search(tokenizer.decode(ids[:count], skip_special_tokens=True)):
                    mask[i, count:] = False
                    break
    return sequences, prompt_length, mask, [boundary.split(text, maxsplit=1)[0].strip() for text in texts]


def reinforce_loss(model, sequences, prompt_length, mask, rewards):
    completion_ids = sequences[:, prompt_length:]
    with torch.no_grad():
        advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
    def log_probs():
        logits = model(input_ids=sequences, use_cache=False).logits[:, prompt_length - 1:-1]
        return (logits.float() / TEMPERATURE).log_softmax(dim=-1)

    with torch.no_grad(), model.disable_adapter():
        reference_log_probs = log_probs()
    policy_log_probs = log_probs()
    token_log_probs = policy_log_probs.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
    trajectory_log_probs = (token_log_probs * mask).sum(dim=1)
    loss = -(advantages * trajectory_log_probs).mean() / MAX_NEW_TOKENS

    # A small KL penalty keeps the policy close to the Module 9 checkpoint.
    per_token_kl = (reference_log_probs.exp() * (reference_log_probs - policy_log_probs)).sum(dim=-1)
    return loss + 0.05 * (per_token_kl * mask).sum() / mask.sum()


def evaluate(model, tokenizer, group_size):
    torch.manual_seed(EVAL_SEED)
    rows = []
    for context, question, *references in HELD_OUT:
        _, _, _, texts = rollouts(model, tokenizer, context, question, group_size)
        rows.extend(
            {"question": question, "context": context, "expected": references, "completion": text, **grade(text, references)}
            for text in texts
        )
    summary = {"completions": len(rows)}
    for key in ("format_ok", "mentions_reference", "reward"):
        summary[key] = sum(row[key] for row in rows) / len(rows)
    summary["format_and_reference"] = sum(
        row["format_ok"] and row["mentions_reference"] for row in rows
    ) / len(rows)
    return {"summary": summary, "samples": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--eval-samples", type=int, default=4)
    parser.add_argument("--evaluate-adapter", type=Path)
    parser.add_argument("--question")
    parser.add_argument("--context")
    args = parser.parse_args()
    if args.steps < 1 or args.group_size < 2 or args.eval_samples < 1:
        parser.error("Use positive steps and evaluation samples, and at least two rollouts per group.")
    if (args.question or args.context) and not (args.evaluate_adapter and args.question and args.context):
        parser.error("A custom question requires --context, --question, and --evaluate-adapter.")
    if not args.evaluate_adapter and args.output.exists():
        parser.error("Choose a new output directory for this run.")

    torch.set_num_threads(4)
    torch.manual_seed(TRAIN_SEED)
    base, tokenizer = load_policy(args.base, args.evaluate_adapter)
    if args.evaluate_adapter:
        model = base
        if args.question:
            torch.manual_seed(EVAL_SEED)
            _, _, _, texts = rollouts(model, tokenizer, args.context, args.question, args.eval_samples)
            print(json.dumps(texts, indent=2))
        else:
            print(json.dumps(evaluate(model, tokenizer, args.eval_samples)["summary"], indent=2))
        return

    before = evaluate(base, tokenizer, args.eval_samples)
    print("Module 9 baseline:", before["summary"], flush=True)
    torch.manual_seed(TRAIN_SEED)
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["c_attn", "c_proj"],
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        fan_in_fan_out=True,
    )).eval()
    # Evaluation mode disables GPT-2 dropout, so rollouts and policy scoring agree.
    # The adapter parameters still receive gradients.
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=6e-4, weight_decay=0.0)
    history = []
    for step in range(args.steps):
        context, question, *references = TRAIN[step % len(TRAIN)]
        sequences, prompt_length, mask, texts = rollouts(model, tokenizer, context, question, args.group_size)
        evaluations = [grade(text, references) for text in texts]
        rewards = torch.tensor([row["reward"] for row in evaluations], device=model.device, dtype=torch.float32)
        has_signal = bool((rewards != rewards[0]).any())
        if has_signal:
            optimizer.zero_grad(set_to_none=True)
            loss = reinforce_loss(model, sequences, prompt_length, mask, rewards)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        record = {
            "step": step + 1,
            "mean_reward": rewards.mean().item(),
            "format_rate": sum(row["format_ok"] for row in evaluations) / len(texts),
            "updated": has_signal,
        }
        history.append(record)
        if step == 0 or (step + 1) % 4 == 0 or step + 1 == args.steps:
            print(record, flush=True)

    after = evaluate(model, tokenizer, args.eval_samples)
    print("After RL:", after["summary"], flush=True)
    args.output.mkdir(parents=True)
    model.peft_config["default"].base_model_name_or_path = "Module 9/text-generation-api/models/gpt2-nectar"
    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path, save_embedding_layers=False)
    (adapter_path / "README.md").write_text(
        "# Assignment 5 LoRA adapter\n\n"
        "Load this adapter on the Module 9 GPT-2 checkpoint fine-tuned on Nectar. "
        "See the assignment README for the evaluation and inference commands.\n"
    )
    results = {
        "starting_checkpoint": "Module 9 GPT-2 fine-tuned on Nectar",
        "train_questions": len(TRAIN),
        "held_out_questions": len(HELD_OUT),
        "train_seed": TRAIN_SEED,
        "eval_seed": EVAL_SEED,
        "group_size": args.group_size,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "kl_coefficient": 0.05,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "trainable_parameters": sum(p.numel() for p in params),
        "before": before,
        "after": after,
        "history": history,
    }
    (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
