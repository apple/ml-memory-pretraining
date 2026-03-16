"""
Minimal training script for a HuggingFace model with hierarchical memory.

This script demonstrates the training loop:
  1. Load model + memory from HuggingFace (or checkpoint)
  2. Load centroids for cluster assignment (or use generic memory)
  3. For each batch: embed text -> assign cluster -> forward with memory -> backward
  4. Save checkpoint

Note: This uses exemplary hyperparameters and optimizers.
      Tune them to your setup when using this for real training.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import argparse
import torch
from transformers import AutoTokenizer
from datasets import load_dataset
from omegaconf import OmegaConf as om

from huggingface_memory_wrapper import HFModelWithMemory
from clustering_utils.text_to_cluster_id import Router


def build_cluster_ids(texts, router, num_clusters, memory_levels, device):
    """Assign cluster IDs to a batch of texts.

    Returns a dict like {"1": tensor([c0, c1, ...]), "2": tensor([...]), ...}
    ready to pass into the model forward call.
    """
    if router is not None:
        # Learned clustering via Router
        ids = router.get_cluster_id(texts)  # (batch_size, num_levels)
        cluster_ids = {
            level: torch.tensor(ids[:, i], dtype=torch.long, device=device)
            for i, level in enumerate(memory_levels)
        }
    else:
        # Generic memory: use last cluster index for each level
        batch_size = len(texts)
        cluster_ids = {
            level: torch.full((batch_size,), n, dtype=torch.long, device=device)
            for level, n in zip(memory_levels, num_clusters)
        }
    return cluster_ids


def main():
    # Config
    parser = argparse.ArgumentParser(description="Train a memory-augmented LLM")
    parser.add_argument("--model-name", required=True, help="HuggingFace model name or local path")
    parser.add_argument("--train-yaml", required=True, help="Path to training config YAML")
    parser.add_argument("--centroids-file", default=None,
                        help="Path to centroids.npy (omit for generic memory)")
    parser.add_argument("--output", default="joint_model_checkpoint.pt",
                        help="Path to save the final checkpoint")
    args = parser.parse_args()
    cfg = om.load(args.train_yaml)
    memory_levels = list(cfg.memory_levels)
    ffn_memory_tokens = list(cfg.ffn_memory_tokens)
    num_clusters = list(cfg.num_clusters)
    added_generic_memory = cfg.get("added_generic_memory", 1)
    max_seq_len = cfg.get("max_seq_len", 2048)
    batch_size = cfg.get("batch_size", 4)
    lr = cfg.get("lr", 1e-4)
    num_steps = cfg.get("num_steps", 100)
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)

    # Load model
    print(f"Loading model: {args.model_name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HFModelWithMemory(
        args.model_name,
        memory_levels=memory_levels,
        ffn_memory_tokens=ffn_memory_tokens,
        num_clusters=num_clusters,
        added_generic_memory=added_generic_memory,
        seq_len=max_seq_len,
    )
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Total parameters:  {model.num_parameters():,}")
    print(f"Memory parameters: {model.num_parameters(only_memory_parameters=True):,}")

    # Load Memory Retriever
    router = None
    if args.centroids_file is not None:
        print(f"Using learned clustering from: {args.centroids_file}")
        router = Router(
            num_clusters=num_clusters,
            centroids_file=args.centroids_file,
            device=device,
        )
    else:
        print("No centroids file provided – using generic memory.")

    # Load dataset
    dataset_name = cfg.get("dataset_name", "mlfoundations/dclm-baseline-1.0")
    dataset_split = cfg.get("dataset_split", "train")
    text_field = cfg.get("dataset_text_field", "text")
    streaming = cfg.get("dataset_streaming", True)
    print(f"Loading dataset: {dataset_name} (split={dataset_split}, streaming={streaming})")
    dataset = load_dataset(dataset_name, split=dataset_split, streaming=streaming)
    data_iter = iter(dataset)

    # Train
    optimizer = torch.optim.AdamW(model.memory_parameters.parameters(), lr=lr)
    print(f"\nStarting training for {num_steps} steps  (batch_size={batch_size}, lr={lr})")
    model.train()
    for step in range(1, num_steps + 1):
        # Get a batch of data
        texts = []
        for _ in range(batch_size):
            try:
                example = next(data_iter)
            except StopIteration:
                data_iter = iter(dataset)
                example = next(data_iter)
            texts.append(example[text_field])
        tokens = tokenizer(
            texts,
            max_length=max_seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)

        # Get Cluster IDs for these texts and forward them. This triggers loading the corresponding cluster IDs
        cluster_ids = build_cluster_ids(
            texts, router, num_clusters, memory_levels, device
        )
        logits, _, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cluster_ids=cluster_ids,
        )

        # Normal cross-entropy loss and backpropagation
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=tokenizer.pad_token_id,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == 1:
            print(f"  step {step:>5d}/{num_steps}  loss={loss.item():.4f}")

    model.save_checkpoint(args.output)
    print(f"\nTraining complete. Checkpoint saved to {args.output}")


if __name__ == "__main__":
    main()
