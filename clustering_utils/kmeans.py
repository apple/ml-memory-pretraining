"""
Minimal KMeans inference for hierarchical clustering.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import logging
import os
from typing import List

import numpy as np
from sklearn import cluster as skluster

import clustering_utils.dataset as clustering_dataset


class BalancedKMeans:
    """Balanced k-means training."""

    def __init__(
        self,
        num_cluster,
        max_cluster_size=1.0,
        seed=0,
        minibatching=True,
    ):
        self._num_cluster = num_cluster
        self._max_cluster_size = max_cluster_size
        self._seed = seed
        self._minibatching = minibatching

    def _rebalance(self, labels, batch, centroids):
        new_centroids = None
        num_clusters = centroids.shape[0]
        batch_size = batch.shape[0]

        # cluster sorted by assignment frequency
        c_ids, counts = np.unique(labels, return_counts=True)
        freq = np.zeros((num_clusters,), np.float32)
        freq[c_ids] = counts / batch_size
        c_ids = np.argsort(freq)

        for id_small, id_large in zip(c_ids, c_ids[::-1]):
            if freq[id_large] > self._max_cluster_size:  # too large?
                logging.info("Rebalancing %.3f" % freq[id_large])
                if new_centroids is None:
                    new_centroids = centroids.copy()

                # examples from the largest and the smallest cluster...
                reassign = np.where(
                    np.logical_or(labels == id_small, labels == id_large),
                )[0]
                # ... are mixed and randomly splitted.
                np.random.RandomState(self._seed).shuffle(reassign)
                half = reassign.size // 2
                new_centroids[id_small] = batch[reassign[:half]].mean(axis=0)
                new_centroids[id_large] = batch[reassign[half:]].mean(axis=0)
            else:
                break

        # return
        #    the new centroids or None if nothing has changed.
        #    the largest cluster size as a fraction of the batch.
        return new_centroids, freq.max()

    def _partial_fit(self, kmeans, init, batch):
        batch_size = batch.shape[0]

        if self._minibatching:
            kmeans_init = skluster.MiniBatchKMeans
            kmeans_fit = lambda k, b: k.partial_fit(b)
        else:

            def kmeans_init(**kwargs):
                kwargs = {k: v for k, v in kwargs.items() if k != "batch_size"}
                return skluster.KMeans(**kwargs)

            init = kmeans.cluster_centers_ if init is None else init
            kmeans_fit = lambda k, b: k.fit(b)

        if init is not None:
            kmeans = kmeans_init(
                init=init,
                n_init="auto",
                n_clusters=self._num_cluster,
                batch_size=batch_size,
                random_state=self._seed,
            )

        kmeans_fit(kmeans, batch)
        return kmeans

    def fit(self, batches):
        init = "k-means++"
        kmeans = None
        train_log = []

        for batch in batches:
            kmeans = self._partial_fit(kmeans, init, batch)
            init, max_freq = self._rebalance(
                kmeans.labels_,
                batch,
                kmeans.cluster_centers_,
            )
            train_log.append((kmeans.inertia_ / batch.shape[0], max_freq))
            logging.info(
                f"{len(train_log)}:" + "loss=%.3f max_freq=%.3f" % train_log[-1]
            )

        return kmeans.cluster_centers_, train_log


class InferKmeans:
    """Single-level KMeans inference."""

    def __init__(self, centroids):
        self._centroids = centroids
        self._centroid_norm2 = np.sum(centroids**2, axis=-1, keepdims=True)

    def infer(self, examples):
        """Assign examples to nearest centroid."""
        x = examples
        norm2_x = np.sum(x**2, axis=-1, keepdims=True)
        norm2_c = self._centroid_norm2
        dist2 = norm2_x + norm2_c.T - 2 * x @ self._centroids.T
        return dist2.argmin(axis=-1)


class InferKMeansTree:
    """Hierarchical KMeans inference for multi-level clustering."""

    def __init__(self, centroids):
        if centroids.ndim == 2:
            centroids = centroids[np.newaxis]
        self._centroids = centroids

    def _infer_one_level(self, examples, node_memberships, centroids):
        """Infer cluster assignments for one level of the hierarchy."""
        num_clusters = centroids.shape[1]
        num_examples = node_memberships.size

        # group the example indexes by memberships
        m = np.stack([node_memberships, np.arange(num_examples)], axis=-1)
        m = m[m[:, 0].argsort()]
        values, boundaries = np.unique(m[:, 0], return_index=True)
        group_by = np.split(m[:, 1], boundaries[1:])

        # kmean inference for each group
        new_memberships = node_memberships.copy()
        for v, g in zip(values, group_by):
            offset = v * num_clusters
            km = InferKmeans(centroids[v])
            new_memberships[g] = km.infer(examples[g]) + offset

        return new_memberships

    def infer(self, examples):
        """Infer hierarchical cluster assignments for examples."""
        num_examples, _ = examples.shape
        num_clusters = self._centroids.shape[1]
        node_offset, level = 0, 0
        node_memberships = np.zeros(num_examples, np.uint32)
        outputs = []
        while True:
            num_nodes = num_clusters**level
            node_memberships = self._infer_one_level(
                examples,
                node_memberships,
                self._centroids[node_offset : node_offset + num_nodes],
            )
            outputs.append(node_memberships)
            node_offset += num_nodes
            level += 1
            if node_offset == self._centroids.shape[0]:
                break

        return np.stack(outputs, axis=-1)


def placeholder_centroids(num_clusters, dim):
    training_log = []
    centroids = np.zeros((num_clusters, dim), dtype=np.float32)
    return centroids, training_log


def train_kmeans(
    train_data: np.ndarray,
    num_clusters: int,
    num_examples_per_cluster_per_batch: int,
    num_iter: int,
    output_dir: str,
    balancing: float,
    seed: int = 0,
):
    """Train kmeans with balancing and save centroids."""
    rng = np.random.RandomState(seed)
    num_examples, data_dim = train_data.shape

    if num_examples == 0:  # corner case: empty dataset
        logging.info("Empty dataset: placeholder centroids.")
        centroids, training_log = placeholder_centroids(num_clusters, data_dim)
    else:
        needed_examples = (
            num_clusters * num_examples_per_cluster_per_batch * num_iter
        )
        while num_examples < needed_examples:
            train_data = np.concatenate((train_data, train_data))
            num_examples, _ = train_data.shape
        train_data = rng.permutation(train_data)[:needed_examples]
        batches = train_data.reshape((num_iter, -1, data_dim))

        bkm = BalancedKMeans(
            num_clusters,
            max_cluster_size=balancing,
            minibatching=True,
            seed=seed,
        )
        centroids, training_log = bkm.fit(batches)

    os.makedirs(output_dir, exist_ok=True)
    for f, arr in [("centroids", centroids), ("log", training_log)]:
        f = os.path.join(output_dir, f + ".npy")
        arr = np.array(arr)
        np.save(f, arr)


def group_dataset_by_cluster(
    infer_data: clustering_dataset.Dataset,
    model_path: str,
    output_paths: List[str],
):
    """Split a dataset with one directory per cluster."""
    centroids = np.load(os.path.join(model_path, "centroids.npy"))
    ikt = InferKMeansTree(centroids)
    caches = [clustering_dataset.DatasetCache(p) for p in output_paths]
    for texts, embeddings in infer_data:
        memberships = ikt.infer(embeddings)[:, 0]
        for c in np.unique(memberships):
            c = int(c)
            indices = np.flatnonzero(memberships == c)
            e = embeddings[indices]
            t = [texts[i] for i in indices]
            caches[c].add(t, e)
    for c in caches:
        c.flush()
