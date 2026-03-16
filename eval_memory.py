"""
Evaluation script for HuggingFace models with memory augmentation.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import argparse
import os
import torch
from composer.loggers import InMemoryLogger
from composer.models.huggingface import HuggingFaceModel
from composer.trainer import Trainer
from composer.utils import dist
from omegaconf import OmegaConf as om
from transformers import AutoTokenizer
from llmfoundry.utils.builders import build_icl_evaluators, build_logger
from llmfoundry.eval.metrics.nlp import (
    InContextLearningMultipleChoiceAccuracy,
    InContextLearningGenerationExactMatchAccuracy,
)
from huggingface_memory_wrapper import HFModelWithMemory
from clustering_utils.text_to_cluster_id import add_cluster_ids_to_dataset


class MemoryComposerModel(HuggingFaceModel):
    """Simple wrapper to make HFModelWithMemory compatible with Composer."""

    def __init__(self, model_with_memory, tokenizer):
        # Initialize HuggingFaceModel with the inner model first
        super().__init__(
            model=model_with_memory.model,
            tokenizer=tokenizer,
            use_logits=True,
            eval_metrics=[
                InContextLearningMultipleChoiceAccuracy(),
                InContextLearningGenerationExactMatchAccuracy(),
            ],
        )

        # Store the memory wrapper after parent init
        self.model_with_memory = model_with_memory

    def forward(self, batch):
        cluster_ids_tensor = batch.get('cluster_ids')
        if cluster_ids_tensor is None:
            cluster_ids_tensor = batch.get('generation_kwargs', {}).get('cluster_ids')

        # Convert cluster_ids from tensor [batch_size, num_levels] to dict format
        cluster_ids = None
        if cluster_ids_tensor is not None:
            num_levels = cluster_ids_tensor.shape[1]
            cluster_ids = {
                str(level + 1): cluster_ids_tensor[:, level]
                for level in range(num_levels)
            }

        # Call the memory-augmented model
        logits, _, _ = self.model_with_memory(
            input_ids=batch['input_ids'],
            attention_mask=batch.get('attention_mask'),
            cluster_ids=cluster_ids
        )

        # HuggingFaceModel expects a dict for use_logits=True
        return {'logits': logits}

    def generate(self, *args, **kwargs):
        cluster_ids_tensor = kwargs.pop('cluster_ids', None)

        # Convert cluster_ids from tensor to dict format
        cluster_ids = None
        if cluster_ids_tensor is not None:
            if cluster_ids_tensor.ndim == 2:
                # Batch case: [batch_size, num_levels]
                num_levels = cluster_ids_tensor.shape[1]
                cluster_ids = {
                    str(level + 1): cluster_ids_tensor[:, level]
                    for level in range(num_levels)
                }
            else:
                # Single example case: [num_levels]
                cluster_ids = {
                    str(level + 1): cluster_ids_tensor[level:level+1]
                    for level in range(len(cluster_ids_tensor))
                }

        if cluster_ids is not None:
            self.model_with_memory.memory_parameters.set_current_batch_memory_ids(cluster_ids)
        outputs = self.model_with_memory.model.generate(*args, **kwargs)
        self.model_with_memory.memory_parameters.set_current_batch_memory_ids(None)
        return outputs


@torch.no_grad()
def evaluate(model, tokenizer, cfg, output_path, centroids_file=None):
    """Run evaluation on the memory-augmented model."""
    is_rank_zero = dist.get_global_rank() == 0

    composer_model = MemoryComposerModel(model, tokenizer)

    # Print memory mode
    if is_rank_zero:
        if centroids_file is not None:
            print(f"Using learned cluster assignments from: {centroids_file}")
        else:
            print("Using generic memory (last cluster index for each level).")

    # Add cluster IDs to datasets (only rank 0 to avoid race conditions)
    cfg_icl_tasks = [om.to_container(task, resolve=True) for task in cfg.icl_tasks]
    if is_rank_zero:
        for task in cfg_icl_tasks:
            task['dataset_uri'] = add_cluster_ids_to_dataset(
                task['dataset_uri'],
                task['icl_task_type'],
                model.memory_config['num_clusters'],
                centroids_file
            )

    # Wait for rank 0 to finish creating dataset files
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Build evaluators
    evaluators, logger_keys = build_icl_evaluators(
        cfg_icl_tasks, tokenizer, cfg.max_seq_len, cfg.device_eval_batch_size
    )

    # Setup loggers
    in_memory_logger = InMemoryLogger()
    loggers = [build_logger(name, cfg) for name, cfg in (cfg.get("loggers") or {}).items()]
    loggers.append(in_memory_logger)

    # Create trainer
    trainer = Trainer(
        model=composer_model,
        loggers=loggers,
        precision=cfg.get("precision", "fp32"),
        progress_bar=False,
        log_to_console=True,
    )

    # Run evaluation
    trainer.eval(eval_dataloader=evaluators)

    # Save and print results (only on rank 0)
    if is_rank_zero:
        os.makedirs(output_path, exist_ok=True)
        print("\nResults:")

        for key in logger_keys:
            if key in in_memory_logger.data:
                result = in_memory_logger.data[key][0][1].item()
                print(f"  {key}: {result:.4f}")

                # Create subdirectories if key contains slashes
                file_path = os.path.join(output_path, f"{key}.txt")
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, "w") as f:
                    f.write(f"{result}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint from huggingface_memory_wrapper.py")
    parser.add_argument("--eval-yaml", required=True, help="Path to evaluation config YAML")
    parser.add_argument("--output-path", default="./eval_output/", help="Directory to save results")
    parser.add_argument("--centroids-file", default=None, help="Path to centroids file for learned cluster assignment (optional)")
    args = parser.parse_args()

    # Load config
    eval_cfg = om.load(open(args.eval_yaml))

    # Initialize distributed
    dist.initialize_dist(None, timeout=eval_cfg.get("dist_timeout", 1800.0))

    # Load model with auto-config
    if dist.get_global_rank() == 0:
        print("Loading model from checkpoint...")
    model = HFModelWithMemory.load_checkpoint(args.checkpoint, device='cpu')
    tokenizer = AutoTokenizer.from_pretrained(model.memory_config['model_name'])

    model.eval()

    if dist.get_global_rank() == 0:
        print(f"Model: {model.memory_config['model_name']}")
        print(f"Total params: {model.num_parameters():,}")
        print(f"Memory params: {model.num_parameters(only_memory_parameters=True):,}\n")

    # Run evaluation
    evaluate(model, tokenizer, eval_cfg, args.output_path, args.centroids_file)

    if dist.get_global_rank() == 0:
        print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
