"""
Memory retriever module (Router).
For a given document, this gives the cluster ID for each level.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import numpy as np
import sentence_transformers
import torch
from datasets import load_dataset
import json
from typing import List, Optional
from clustering_utils.kmeans import InferKMeansTree
from difflib import SequenceMatcher


class Router:
    """Router for assigning cluster IDs to text using learned clustering."""

    def __init__(
        self,
        num_clusters: List[int] = [256, 128, 64, 32],
        centroids_file: Optional[str] = None,
        sbert_model: str = "all-MiniLM-L6-v2",  # alternative choice is `all-mpnet-base-v2`
        device: torch.device = torch.device('cpu'),
        batchsize: int = 512,
        tokenizer = None,
        local_cache: Optional[str] = None,
    ):
        if centroids_file is None:
            raise ValueError("Router requires centroids_file for learned clustering.")

        self.num_clusters = num_clusters
        self.cluster_level = len(num_clusters)
        self.centroids_file = centroids_file

        # Load sentence transformer model
        if local_cache is None:
            self.model = sentence_transformers.SentenceTransformer(sbert_model)
        else:
            self.model = sentence_transformers.SentenceTransformer(local_cache)
        self.model.to(device)
        self.batchsize = batchsize
        self.tokenizer = tokenizer

        # Load centroids and create KMeans tree
        with open(centroids_file, 'rb') as f:
            centroids = np.load(f)
        self.km = InferKMeansTree(centroids)

    def get_cluster_id(self, text, tokenized=False):
        """Get cluster IDs from text using learned clustering."""
        if torch.is_tensor(text):
            text = text.tolist()
        elif not isinstance(text, list):
            text = [text]

        if tokenized:
            assert self.tokenizer
            decoded = self.tokenizer.batch_decode(text)
            text = [line.strip('<|endoftext|>') for line in decoded]

        embedding = self.model.encode(
            text,
            batch_size=self.batchsize,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding = embedding.cpu().numpy()
        cluster_ids = self.km.infer(embedding)

        return cluster_ids


def summarize_string_pair(string_list):
    """Extract common parts from a pair of strings."""
    s1, s2 = string_list
    seqmatcher = SequenceMatcher(None, s1, s2)
    outstring_parts = []
    for tag, a0, a1, b0, b1 in seqmatcher.get_opcodes():
        if tag == 'equal' and a1 - a0 >= 5:
            outstring_parts.append(s1[a0:a1])
    outstring = ''.join(outstring_parts)
    return outstring


def include_memories(row, router, task_type):
    if task_type == 'schema':
        common_ctx = summarize_string_pair(row['context_options'])
        memory_string = common_ctx + ' ' + row['continuation']
    elif task_type == "multiple_choice":
        query_key = 'query' if 'query' in row.keys() else 'context'
        memory_string = row[query_key]
    elif task_type == 'generation_task_with_answers':
        memory_string = row['context']
    elif task_type == 'language_modeling':
        memory_string = row['context']
    else:
        raise Exception('unknown task type')
    cluster_ids = router.get_cluster_id(memory_string)
    cluster_ids = cluster_ids.astype('int32').tolist()[0]
    row.update({'cluster_ids': cluster_ids})
    return row


def add_cluster_ids_to_dataset(
    dataset_name: str,
    task_type: str,
    num_clusters: List[int] = [256, 128, 64, 32],
    centroids_file: Optional[str] = None
):
    """Add cluster IDs to dataset using learned clustering or generic memory."""
    path_ext = '.jsonl'
    out_file = dataset_name.split(f'{path_ext}')[0]+f'_memories{path_ext}'

    if centroids_file is not None:
        # Learned clustering: use Router
        router = Router(num_clusters=num_clusters, centroids_file=centroids_file)
        dataset = load_dataset('json', data_files=(dataset_name), split='train')
        with open(out_file, "w", encoding='utf8') as f:
            for row in dataset:
                row = include_memories(row, router, task_type)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        # Generic memory: directly add last cluster index for each level
        with open(dataset_name, 'r') as f:
            data = [json.loads(line) for line in f]

        # Create list of cluster IDs (last index for each level), matching router format
        generic_cluster_ids = [n-1 for n in num_clusters]

        with open(out_file, 'w') as f:
            for example in data:
                example['cluster_ids'] = generic_cluster_ids
                f.write(json.dumps(example, ensure_ascii=False) + '\n')

    return out_file
