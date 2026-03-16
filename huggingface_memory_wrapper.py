"""
This script defines a wrapper class that takes a Huggingface model
and then attaches memory layers to each block via forward hooks.
The memory layer parameters are stored in the MemoryParameters object,
so that we can save and load them individually.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict
import math

class HierarchicalMemoryLayer(nn.Module):
    """A memory layer that uses clustered parameters instead of linear layers."""

    def __init__(
        self,
        hidden_size: int,
        memory_levels: List[str] = ["1", "2", "3", "4"],
        ffn_memory_tokens: List[int] = [8, 16, 32, 64],
        num_clusters: List[int] = [256, 128, 64, 32],
        layer_id: int = 0,
        n_layers: int = 24,
        linear_ramp_memories: bool = False,
        added_generic_memory: int = 1
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.memory_levels = memory_levels
        self.ffn_memory_tokens = ffn_memory_tokens
        self.num_clusters = num_clusters
        self.layer_id = layer_id
        self.n_layers = n_layers
        self.linear_ramp_memories = linear_ramp_memories
        self.added_generic_memory = added_generic_memory

        # Initialize parameter dictionaries
        self.ffn_memory_tokens_w1 = nn.ParameterDict()
        self.ffn_memory_tokens_w2 = nn.ParameterDict()
        self.ffn_memory_tokens_w3 = nn.ParameterDict()

        for a_level, number_of_memory, num_clusters_level in zip(memory_levels, ffn_memory_tokens, num_clusters):
            if linear_ramp_memories:
                scaled_memory_size = math.floor(2 * number_of_memory * (layer_id + 1) / n_layers)
                scaled_memory_size = max(scaled_memory_size, 1)
            else:
                scaled_memory_size = number_of_memory

            self.ffn_memory_tokens_w1[f"level_{a_level}"] = nn.Parameter(
                torch.zeros(num_clusters_level + added_generic_memory, hidden_size, scaled_memory_size)
            )
            self.ffn_memory_tokens_w2[f"level_{a_level}"] = nn.Parameter(
                torch.zeros(num_clusters_level + added_generic_memory, hidden_size, scaled_memory_size)
            )
            self.ffn_memory_tokens_w3[f"level_{a_level}"] = nn.Parameter(
                torch.zeros(num_clusters_level + added_generic_memory, scaled_memory_size, hidden_size)
            )

        self._initialize_parameters()

    def _initialize_parameters(self):
        """Initialize the memory parameters such that its contribution is 0 at the start of training."""
        std = 1.0 / math.sqrt(self.hidden_size)

        for a_level_key in self.ffn_memory_tokens_w1:
            torch.nn.init.trunc_normal_(self.ffn_memory_tokens_w1[a_level_key], std=std, a=-3 * std, b=3 * std)

        for a_level_key in self.ffn_memory_tokens_w2:
            torch.nn.init.trunc_normal_(self.ffn_memory_tokens_w2[a_level_key], std=std, a=-3 * std, b=3 * std)

        for a_level_key in self.ffn_memory_tokens_w3:
            torch.nn.init.zeros_(self.ffn_memory_tokens_w3[a_level_key])

    def forward(self, h_norm: torch.Tensor, cluster_ids: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the clustered memory layer.

        Args:
            h_norm: Input tensor of shape [batch_size, seq_len, hidden_size] (the normalized attention output)
            cluster_ids: Dictionary with keys being memory levels and values being cluster indices

        Returns:
            Summed up memory contribution tensor of same shape as input (to be added to the input)
        """
        memory_contribution = torch.zeros_like(h_norm)

        # Add the contribution of each layer of the memory hierarchy
        for a_level in cluster_ids:
            # Get the cluster indices for this level
            indices = cluster_ids[a_level]

            # Compute memory gates and values
            memory_gate = h_norm @ self.ffn_memory_tokens_w1[f"level_{a_level}"][indices, :, :]
            memory_x = h_norm @ self.ffn_memory_tokens_w2[f"level_{a_level}"][indices, :, :]
            memory_x = F.silu(memory_gate) * memory_x
            level_contribution = memory_x @ self.ffn_memory_tokens_w3[f"level_{a_level}"][indices, :, :]

            memory_contribution = memory_contribution + level_contribution

        return memory_contribution


class MemoryParameters(nn.Module):
    """Module that manages extra memory layers hooked to transformer blocks."""

    def __init__(
        self,
        base_model,
        hidden_size=None,
        memory_levels: List[str] = ["1", "2", "3", "4"],
        ffn_memory_tokens: List[int] = [8, 16, 32, 64],
        num_clusters: List[int] = [256, 128, 64, 32],
        linear_ramp_memories: bool = False,
        added_generic_memory: int = 1
    ):
        super().__init__()

        # Control variable
        self.cluster_ids = None

        # Find the transformer blocks and their MLPs in the model
        # Be sure not to store references here permanently,
        # otherwise we get circular dependencies when we do FSDP
        blocks = self._find_blocks(base_model)
        self.block_type = blocks[0].__class__
        self.num_blocks = len(blocks)
        mlp_layers = self._find_mlp_layers(blocks)

        # Get hidden size
        if hidden_size is None:
            hidden_size = base_model.config.hidden_size
        self.hidden_size = hidden_size

        # Store memory configuration
        self.memory_levels = memory_levels
        self.ffn_memory_tokens = ffn_memory_tokens
        self.num_clusters = num_clusters
        self.linear_ramp_memories = linear_ramp_memories
        self.added_generic_memory = added_generic_memory

        if self.ffn_memory_tokens is not None:
            # Create clustered memory layers for each block
            self.memory_layers = nn.ModuleList([
                HierarchicalMemoryLayer(
                    hidden_size=hidden_size,
                    memory_levels=memory_levels,
                    ffn_memory_tokens=ffn_memory_tokens,
                    num_clusters=num_clusters,
                    layer_id=i,
                    n_layers=self.num_blocks,
                    linear_ramp_memories=linear_ramp_memories,
                    added_generic_memory=added_generic_memory
                ) for i in range(self.num_blocks)
            ])

            # Hook the extra layers to their corresponding MLPs
            self.hooks = []
            self._register_hooks(mlp_layers)
        else:
            self.memory_layers = nn.ModuleList([])

    def _find_blocks(self, model):
        """Find the transformer blocks in different model architectures."""
        if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):  # BERT-like
            return model.encoder.layer
        elif hasattr(model, 'transformer'):  # GPT-like
            if hasattr(model.transformer, 'h'):
                return model.transformer.h
            elif hasattr(model.transformer, 'blocks'):
                return model.transformer.blocks
        elif hasattr(model, 'decoder') and hasattr(model.decoder, 'layers'):  # GPT-like decoders
            return model.decoder.layers
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):  # LLaMA-like
            return model.model.layers
        elif hasattr(model, 'layers'):  # Generic
            return model.layers
        else:
            raise ValueError(f"Could not detect where to attach memory modules in the external model {type(model).__name__}")

    def _find_mlp_layers(self, blocks):
        """Find the MLP/feed-forward layers within each transformer block."""
        mlp_layers = []
        for block in blocks:
            # Try different common names for MLP/feed-forward layers
            if hasattr(block, 'mlp'):  # Qwen, LLaMA-like
                mlp_layers.append(block.mlp)
            elif hasattr(block, 'fc1') and hasattr(block, 'fc2'):  # Some architectures
                # Hook to the second FC layer (output of MLP)
                mlp_layers.append(block.fc2)
            else:
                raise ValueError(f"Could not find MLP/feed-forward layer in block {type(block).__name__}")

        return mlp_layers

    def set_current_batch_memory_ids(self, cluster_ids=None):
        """Set which cluster IDs to use."""
        self.cluster_ids = cluster_ids

    def parameters(self, *args, **kwargs):
        """
        Return the parameters _only of the memory_.
        Since this object also holds some references to the base model layers (for the hooks),
        we need to overwrite this function, otherwise it would also return them.
        """
        return self.memory_layers.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        """
        Return the named parameters _only of the memory_.
        Since this object also holds some references to the base model layers (for the hooks),
        we need to overwrite this function, otherwise it would also return them.
        """
        return self.memory_layers.named_parameters(*args, **kwargs)

    def _create_hook(self, layer_idx):
        """Create a hook function for a specific layer."""

        def hook_fn(module, input, output):
            # If cluster_ids are not provided, don't apply memory
            if self.cluster_ids is None:
                return output

            # Get the input to the MLP (which is the same shape as output for residual connection)
            # The input is a tuple, we need the first element
            mlp_input = input[0] if isinstance(input, tuple) else input

            # Apply the clustered memory layer
            memory_output = self.memory_layers[layer_idx](mlp_input, self.cluster_ids)

            # Add the memory output to the original MLP output (residual connection)
            if isinstance(output, tuple):
                hidden_states = output[0]
                modified_hidden_states = hidden_states + memory_output
                return (modified_hidden_states,) + output[1:]
            else:
                return output + memory_output

        return hook_fn

    def _register_hooks(self, mlp_layers):
        """Register forward hooks on all MLP layers."""
        for i, mlp_layer in enumerate(mlp_layers):
            hook = mlp_layer.register_forward_hook(self._create_hook(i))
            self.hooks.append(hook)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __del__(self):
        """Cleanup hooks when object is destroyed."""
        if hasattr(self, 'hooks'):
            self.remove_hooks()


class HFModelWithMemory(nn.Module):
    """Joint model that combines a HuggingFace model with extra layers."""

    def __init__(
        self,
        model_name: str,
        memory_levels: List[str] = ["1", "2", "3", "4"],
        ffn_memory_tokens: List[int] = [8, 16, 32, 64],
        num_clusters: List[int] = [256, 128, 64, 32],
        linear_ramp_memories: bool = False,
        added_generic_memory: int = 1,
        seq_len: int = 2048
    ):
        super().__init__()

        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        # Create the MemoryParameters module with clustered memory
        self.memory_parameters = MemoryParameters(
            self.model,
            memory_levels=memory_levels,
            ffn_memory_tokens=ffn_memory_tokens,
            num_clusters=num_clusters,
            linear_ramp_memories=linear_ramp_memories,
            added_generic_memory=added_generic_memory
        )

        # Store memory configuration for saving/loading
        self.memory_config = {
            'model_name': model_name,
            'memory_levels': memory_levels,
            'ffn_memory_tokens': ffn_memory_tokens,
            'num_clusters': num_clusters,
            'linear_ramp_memories': linear_ramp_memories,
            'added_generic_memory': added_generic_memory,
            'seq_len': seq_len
        }

        # General model parameters
        self.params = self.model.config
        self.vocab_size = self.model.config.vocab_size
        self.seq_len = seq_len
        self.fsdp_block = self.memory_parameters.block_type

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        if enable:
            self.model.gradient_checkpointing_enable()
        else:
            self.model.gradient_checkpointing_disable()

    def forward(
            self,
            *args,
            **kwargs
    ):
        """
        Set which memories we want to use, then forward the batch through the model.
        """
        cluster_ids = kwargs.pop("cluster_ids", None)

        self.memory_parameters.set_current_batch_memory_ids(cluster_ids)
        outputs = self.model(*args, **kwargs)
        self.memory_parameters.set_current_batch_memory_ids(None)

        return outputs.logits, None, outputs.past_key_values  # Output format compatible to Transformer in model.py

    def num_parameters(self, only_memory_parameters=False):
        """Count parameters in the model."""
        if only_memory_parameters:
            return sum(p.numel() for p in self.memory_parameters.parameters())
        else:
            return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, path: str):
        """Save model state and memory configuration."""
        checkpoint = {
            'state_dict': self.state_dict(),
            'memory_config': self.memory_config,
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    @classmethod
    def load_checkpoint(cls, path: str, device='cpu'):
        """Load model from checkpoint with automatic config restoration."""
        checkpoint = torch.load(path, map_location=device)

        # Extract config
        if 'memory_config' in checkpoint:
            config = checkpoint['memory_config']
            print(f"Loading model with memory config from checkpoint:")
            print(f"  Memory levels: {config['memory_levels']}")
            print(f"  Memory tokens per level: {config['ffn_memory_tokens']}")
            print(f"  Clusters per level: {config['num_clusters']}")
        else:
            raise ValueError("Checkpoint does not contain memory_config. Please specify config manually.")

        # Create model with the saved config
        model = cls(
            model_name=config['model_name'],
            memory_levels=config['memory_levels'],
            ffn_memory_tokens=config['ffn_memory_tokens'],
            num_clusters=config['num_clusters'],
            linear_ramp_memories=config['linear_ramp_memories'],
            added_generic_memory=config['added_generic_memory'],
            seq_len=config.get('seq_len', 2048)
        )

        # Load state dict
        state_dict = checkpoint.get('state_dict', checkpoint)
        model.load_state_dict(state_dict)

        return model


if __name__ == "__main__":
    import os

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    # Create the joint model with clustered memory
    model = HFModelWithMemory(
        model_name,
        memory_levels=["1", "2", "3"],
        ffn_memory_tokens=[128, 32, 8],
        num_clusters=[16, 32, 128],
        linear_ramp_memories=False,
        added_generic_memory=1
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Print model info
    print(f"Number of transformer blocks: {model.memory_parameters.num_blocks}")
    print(f"Hidden size: {model.memory_parameters.hidden_size}")
    print(f"Total parameters: {model.num_parameters():,}")
    print(f"Memory parameters: {model.num_parameters(only_memory_parameters=True):,}")

    # Prepare some example input
    texts = [
        "Hello, how are you today?",
        "The weather is nice outside."
    ]
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    batch_size = inputs['input_ids'].shape[0]

    # Create example cluster IDs (you would compute these based on your clustering logic)
    # Using the first cluster (index 0) plus the generic memory (last index)
    example_cluster_ids = {
        "1": torch.tensor([0, 16], device=device),  # Cluster 0 + generic for level 1
        "2": torch.tensor([0, 32], device=device),  # Cluster 0 + generic for level 2
        "3": torch.tensor([0, 128], device=device),   # Cluster 0 + generic for level 3
    }

    # The memory cells are intentionally zero-initialized, so they are empty so far.
    # Manually re-initialize w3 parameters to non-zero for testing.
    for i, memory_layer in enumerate(model.memory_parameters.memory_layers):
        for a_level_key in memory_layer.ffn_memory_tokens_w3:
            nn.init.xavier_uniform_(memory_layer.ffn_memory_tokens_w3[a_level_key], gain=0.1)

    # Example 1: Check that outputs are different with and without using memories
    print("\n1. Checking that clustered memory layers modify the output:")
    with torch.no_grad():
        outputs1, _, _ = model(cluster_ids=example_cluster_ids, **inputs)
        outputs2, _, _ = model(cluster_ids=None, **inputs)

        diff = (outputs1 - outputs2).abs().mean().item()
        print(f"   Mean absolute difference: {diff:.6f}")
        print(f"   Memory layers are {'working' if diff > 1e-6 else 'not working'}")

    # Example 2: Test with different cluster IDs
    print("\n2. Testing different cluster IDs:")
    different_cluster_ids = {
        "1": torch.tensor([1, 16], device=device),  # Different cluster
        "2": torch.tensor([1, 32], device=device),
        "3": torch.tensor([1, 128], device=device),
    }

    with torch.no_grad():
        outputs3, _, _ = model(cluster_ids=different_cluster_ids, **inputs)
        diff = (outputs1 - outputs3).abs().mean().item()
        print(f"   Difference with different clusters: {diff:.6f}")
        print(f"   Cluster selection is {'working' if diff > 1e-6 else 'not working'}")

    # Example 3: Save and load the whole model
    print("\n3. Testing save/load functionality:")
    save_path = "joint_model_checkpoint.pt"
    model.save_checkpoint(save_path)

    model2 = HFModelWithMemory.load_checkpoint(save_path, device=device)
    model2 = model2.to(device)
    print(f"   Model successfully loaded from {save_path}")

    # Verify the loaded model works
    with torch.no_grad():
        outputs_loaded, _, _ = model2(cluster_ids=example_cluster_ids, **inputs)
        diff = (outputs1 - outputs_loaded).abs().max().item()
        print(f"   Max difference after reload: {diff:.10f}")
        print(f"   Save/load {'successful' if diff < 1e-6 else 'failed'}")

    os.remove("joint_model_checkpoint.pt")
