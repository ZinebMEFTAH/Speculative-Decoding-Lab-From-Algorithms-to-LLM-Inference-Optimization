"""Train the Medusa heads on a frozen target model.

Follows docs/medusa_v1.md (§2). Meant for a GPU such as the Colab T4.

Usage (from the speculative-decoding-lab folder):
    python src/train_medusa.py
"""

import argparse
import json
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F

from medusa_greedy import NUM_HEADS
from medusa_heads import MedusaHeads
from speculative_greedy import RESULTS_DIR, TARGET_ID

VALIDATION_BLOCKS = 80  # about 20,000 tokens for text, and the same for code
LOSS_DECAY = 0.8  # further heads count less, as in the paper
LOG_EVERY = 50
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "medusa_heads.safetensors"


def frozen_parts(target_model):
    """The two parts of the target that the heads need, without gradients.

    Returns (tokens -> hidden states, output layer). Both work in float32, because
    float16 gradients can be too small to represent.
    """
    weight = target_model.lm_head.weight.detach().float()

    def read_hidden(input_ids):
        with torch.no_grad():
            return target_model.model(input_ids=input_ids, use_cache=False).last_hidden_state.float()

    return read_hidden, lambda hidden: F.linear(hidden, weight)


def align(m, hidden, input_ids):
    """Head m at position i must predict token i + 1 + m. Returns (hidden states, labels)."""
    return hidden[:, : -(m + 1)], input_ids[:, m + 1 :]


def train(target_model, heads, batches, learning_rate):
    """Train the heads on each batch once. Returns the log: mean loss of each head."""
    read_hidden, lm_head = frozen_parts(target_model)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=learning_rate, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(batches))
    num_heads = len(heads.layers)
    log, recent = [], []

    for step, input_ids in enumerate(batches, start=1):
        hidden = read_hidden(input_ids)
        losses = []
        for m in range(1, num_heads + 1):
            inputs, labels = align(m, hidden, input_ids)
            scores = heads.scores(m, inputs, lm_head)
            loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten())
            # One head at a time: the scores of all heads together need too much memory.
            (LOSS_DECAY**m * loss).backward()
            losses.append(loss.item())
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()

        recent.append(losses)
        if step % LOG_EVERY == 0 or step == len(batches):
            means = [sum(column) / len(recent) for column in zip(*recent)]
            log.append({"step": step, "loss": means})
            print(f"step {step}/{len(batches)}  loss per head: "
                  + "  ".join(f"{x:.2f}" for x in means), flush=True)
            recent = []
    return log


@torch.no_grad()
def evaluate(target_model, heads, batches):
    """Loss and accuracy of each head on validation text."""
    read_hidden, lm_head = frozen_parts(target_model)
    results = []
    hidden_batches = [read_hidden(b) for b in batches]
    for m in range(1, len(heads.layers) + 1):
        loss, correct, count = 0.0, 0, 0
        for hidden, input_ids in zip(hidden_batches, batches):
            inputs, labels = align(m, hidden, input_ids)
            scores = heads.scores(m, inputs, lm_head).flatten(0, 1)
            labels = labels.flatten()
            loss += F.cross_entropy(scores, labels, reduction="sum").item()
            correct += (scores.argmax(dim=-1) == labels).sum().item()
            count += labels.numel()
        results.append({"head": m, "loss": loss / count, "accuracy": correct / count})
    return results


def main():
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from baseline_greedy import pick_device
    from medusa_data import BLOCK_LENGTH, load_code, load_text, make_blocks

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, default=1_000_000, help="half text, half code")
    parser.add_argument("--batch-size", type=int, default=4, help="blocks per training step")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    device, dtype = pick_device()
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)

    print("Preparing the data...")
    blocks_per_source = args.tokens // 2 // BLOCK_LENGTH
    train_blocks, validation = [], {}
    for source, load in (("text", load_text), ("code", load_code)):
        train_docs, validation_docs = load()
        train_blocks.append(make_blocks(train_docs, tokenizer, blocks_per_source))
        blocks = make_blocks(validation_docs, tokenizer, VALIDATION_BLOCKS)
        validation[source] = blocks.to(device).split(args.batch_size)
    train_blocks = torch.cat(train_blocks)
    train_blocks = train_blocks[torch.randperm(len(train_blocks))].to(device)
    batches = train_blocks.split(args.batch_size)
    print(f"{train_blocks.numel():,} training tokens, {len(batches)} steps")

    print(f"Loading {TARGET_ID} on {device} ({dtype})...")
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype).to(device).eval()
    target_model.requires_grad_(False)
    heads = MedusaHeads(target_model.config.hidden_size, NUM_HEADS).to(device)

    def evaluate_all():
        return {source: evaluate(target_model, heads, b) for source, b in validation.items()}

    before = evaluate_all()
    log = train(target_model, heads, batches, args.learning_rate)
    after = evaluate_all()

    print("\nValidation accuracy (before -> after training)")
    for source in validation:
        for b, a in zip(before[source], after[source]):
            print(f"  {source}  head {a['head']}: {b['accuracy']:6.1%} -> {a['accuracy']:6.1%}")

    CHECKPOINT.parent.mkdir(exist_ok=True)
    save_file({k: v.half().cpu() for k, v in heads.state_dict().items()}, CHECKPOINT)
    report = {
        "target_model_id": TARGET_ID,
        "num_heads": NUM_HEADS,
        "datasets": ["Salesforce/wikitext (wikitext-2-raw-v1)",
                     "codeparrot/github-code (Python, MIT, first data file)"],
        "training_tokens": train_blocks.numel(),
        "block_length": BLOCK_LENGTH,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "loss_decay": LOSS_DECAY,
        "device": torch.cuda.get_device_name() if device == "cuda" else "Apple GPU",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "validation_before": before,
        "validation_after": after,
        "training_log": log,
    }
    log_path = RESULTS_DIR / "medusa" / "training_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved the heads to {CHECKPOINT}\nSaved the log to {log_path}")


if __name__ == "__main__":
    main()
