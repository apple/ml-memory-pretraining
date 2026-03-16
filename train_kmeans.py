"""
Trains the memory retriever, based on hierarchically clustering the training dataset.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import argparse
import itertools
import os
from typing import Dict, Optional

import numpy as np
import yaml

import clustering_utils.dataset as clustering_dataset
import clustering_utils.kmeans as hier_kmeans


def _take_embeddings_until(d: clustering_dataset.Dataset, n: int):
    """Concatenate batches from dataset until at least n embedding rows are collected."""
    output = []
    for _, x in d:
        output.append(x)
        n -= x.shape[0]
        if n <= 0:
            break
    return np.concatenate(output)


def _cluster_path(output_path, cluster_id, dirname="data"):
    """Build a filesystem path for a given cluster ID and subdirectory type."""
    if cluster_id is None:
        return os.path.join(output_path, dirname)
    level = len(cluster_id)
    return os.path.join(
        output_path,
        dirname,
        f"level_{level}",
        "/".join(f"{c:05d}" for c in cluster_id),
    )


def _data_path(output_path, cluster_id):
    """Return the data directory path for a given cluster."""
    return _cluster_path(output_path, cluster_id, "data")


def _model_path(output_path, cluster_id=None):
    """Return the model directory path for a given cluster."""
    return _cluster_path(output_path, cluster_id, "model")


def load_config(yaml_file: Optional[str] = None) -> Dict:
    """Load configuration from a YAML file, or return hardcoded defaults."""
    if yaml_file is None:
        return dict(
            output_path="/mnt/tmp/dclm_kmeans",
            dataset_name="mlfoundations/dclm-baseline-1.0",
            num_docs=8_000_000,
            embedder="sentence-transformers/all-MiniLM-L6-v2",
            num_levels=2,
            num_clusters_per_level=16,
            num_examples_per_cluster_per_batch=200,
            num_iter=20,
            balancing=1.5 / 16,
            seed=0,
        )

    with open(yaml_file, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Embed documents, train hierarchical KMeans, and save all centroids."""

    # read parameters
    parser = argparse.ArgumentParser(
        description="Train hierarchical KMeans clustering"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    config_file = args.config

    cfg = load_config(config_file)

    output_path = cfg["output_path"]
    dataset_name = cfg["dataset_name"]
    num_docs = cfg["num_docs"]
    embedder = cfg["embedder"]
    num_levels = cfg["num_levels"]
    num_clusters_per_level = cfg["num_clusters_per_level"]
    num_examples_per_cluster_per_batch = cfg[
        "num_examples_per_cluster_per_batch"
    ]
    num_iter = cfg["num_iter"]
    balancing = cfg["balancing"]
    seed = cfg["seed"]
    num_train_examples = (
        num_clusters_per_level * num_examples_per_cluster_per_batch * num_iter
    )

    # embed data
    dataset_path = os.path.join(output_path, "data", "level_0")
    if not os.path.exists(dataset_path):
        dataset = clustering_dataset.load_hf_dataset(
            dataset_name=dataset_name,
            embedder_name=embedder,
            from_doc=0,
            to_doc=num_docs,
            batch_size=32_768,
            seed=seed,
        )
        clustering_dataset.cache_dataset(dataset, dataset_path)

    # train kmeans
    print("Training the memory router...")
    for level in range(num_levels):
        for cluster_id in itertools.product(
            range(num_clusters_per_level), repeat=level
        ):
            train_data = clustering_dataset.load_cached_dataset(
                cache_path=_data_path(output_path, cluster_id),
                load_texts=False,
            )
            train_data = _take_embeddings_until(
                train_data,
                num_train_examples,
            )
            model_path = _model_path(output_path, cluster_id)
            hier_kmeans.train_kmeans(
                train_data,
                num_clusters_per_level,
                num_examples_per_cluster_per_batch,
                num_iter,
                model_path,
                balancing,
                seed,
            )

            infer_data = clustering_dataset.load_cached_dataset(
                cache_path=_data_path(output_path, cluster_id),
            )
            hier_kmeans.group_dataset_by_cluster(
                infer_data,
                model_path,
                [
                    _data_path(output_path, cluster_id + (c,))
                    for c in range(num_clusters_per_level)
                ],
            )

    # gather all centroids in a single file.
    centroids = []
    for level in range(num_levels):
        for cluster_id in itertools.product(
            range(num_clusters_per_level), repeat=level
        ):
            model_path = _model_path(output_path, cluster_id)
            centroids.append(np.load(os.path.join(model_path, "centroids.npy")))

    model_path = _model_path(output_path)
    centroids_path = os.path.join(model_path, "centroids.npy")
    np.save(
        centroids_path,
        np.stack(centroids),
    )
    print(f"Saved centroids to {centroids_path}")


if __name__ == "__main__":
    main()
