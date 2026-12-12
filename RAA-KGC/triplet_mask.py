import torch

from typing import List, Tuple, Set

from config import args
from dict_hub import get_train_triplet_dict, get_entity_dict, get_link_graph, EntityDict, TripletDict

entity_dict: EntityDict = get_entity_dict()
train_triplet_dict: TripletDict = get_train_triplet_dict() if not args.is_test else None
_hop_cache = {}


def _get_hop_indices(head_id: str, n_hop: int, max_nodes: int = 100000) -> Set[int]:
    if n_hop <= 0 or not head_id:
        return set()
    cache_key = (head_id, n_hop, max_nodes)
    cached = _hop_cache.get(cache_key)
    if cached is not None:
        return cached
    indices = get_link_graph().get_n_hop_entity_indices(
        head_id, entity_dict=entity_dict, n_hop=n_hop, max_nodes=max_nodes
    )
    _hop_cache[cache_key] = indices
    return indices


def get_excluded_entity_indices(ex, exclude_hop_n: int = 0, max_nodes: int = 100000) -> Set[int]:
    """Return entity indices to exclude as negatives for example `ex`:
    known train neighbors of (head, relation), head, tail, and 1..exclude_hop_n hop neighbors.
    """
    excluded = set()
    if ex.head_id and ex.head_id in entity_dict.entity2idx:
        excluded.add(entity_dict.entity_to_idx(ex.head_id))
    if ex.tail_id and ex.tail_id in entity_dict.entity2idx:
        excluded.add(entity_dict.entity_to_idx(ex.tail_id))
    if train_triplet_dict is not None and ex.head_id:
        for n_id in train_triplet_dict.get_neighbors(ex.head_id, ex.relation):
            if n_id in entity_dict.entity2idx:
                excluded.add(entity_dict.entity_to_idx(n_id))
    if exclude_hop_n > 0 and ex.head_id:
        excluded.update(_get_hop_indices(ex.head_id, n_hop=exclude_hop_n, max_nodes=max_nodes))
    return excluded


def construct_pre_batch_mask(row_exs: List,
                           col_exs: List,
                           exclude_hop_n: int = 0,
                           max_nodes: int = 100000) -> torch.Tensor:
    """Boolean mask [len(row_exs), len(col_exs)] where False marks entries to exclude
    (known train positives, head/tail collisions, and 1..exclude_hop_n hop neighbors).
    """
    num_row = len(row_exs)
    num_col = len(col_exs)
    mask = torch.ones((num_row, num_col), dtype=torch.bool)
    col_tail_indices = [
        entity_dict.entity_to_idx(ex.tail_id) if (ex is not None and ex.tail_id in entity_dict.entity2idx) else -1
        for ex in col_exs
    ]
    for i, row_ex in enumerate(row_exs):
        excluded = get_excluded_entity_indices(row_ex, exclude_hop_n=exclude_hop_n, max_nodes=max_nodes)
        for j, col_idx in enumerate(col_tail_indices):
            if col_idx < 0 or col_idx in excluded:
                mask[i, j] = False
    return mask


def construct_global_mask_indices(row_exs: List,
                                  exclude_hop_n: int = 0,
                                  max_nodes: int = 100000) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Return (row_indices, col_indices) for vectorized masking of [B, num_entities] global scores."""
    row_indices, col_indices = [], []
    for i, row_ex in enumerate(row_exs):
        excluded = get_excluded_entity_indices(row_ex, exclude_hop_n=exclude_hop_n, max_nodes=max_nodes)
        if excluded:
            row_indices.extend([i] * len(excluded))
            col_indices.extend(excluded)
    if not row_indices:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    return torch.LongTensor(row_indices), torch.LongTensor(col_indices)


def construct_mask(row_exs: List, col_exs: List = None) -> torch.tensor:
    positive_on_diagonal = col_exs is None
    num_row = len(row_exs)
    col_exs = row_exs if col_exs is None else col_exs
    num_col = len(col_exs)

    # exact match
    row_entity_ids = torch.LongTensor([entity_dict.entity_to_idx(ex.tail_id) for ex in row_exs])
    col_entity_ids = row_entity_ids if positive_on_diagonal else \
        torch.LongTensor([entity_dict.entity_to_idx(ex.tail_id) for ex in col_exs])
    # num_row x num_col
    triplet_mask = (row_entity_ids.unsqueeze(1) != col_entity_ids.unsqueeze(0))
    if positive_on_diagonal:
        triplet_mask.fill_diagonal_(True)

    # mask out other possible neighbors
    for i in range(num_row):
        head_id, relation = row_exs[i].head_id, row_exs[i].relation
        neighbor_ids = train_triplet_dict.get_neighbors(head_id, relation)
        # exact match is enough, no further check needed
        if len(neighbor_ids) <= 1:
            continue

        for j in range(num_col):
            if i == j and positive_on_diagonal:
                continue
            tail_id = col_exs[j].tail_id
            if tail_id in neighbor_ids:
                triplet_mask[i][j] = False

    return triplet_mask


def construct_self_negative_mask(exs: List) -> torch.tensor:
    mask = torch.ones(len(exs))
    for idx, ex in enumerate(exs):
        head_id, relation = ex.head_id, ex.relation
        neighbor_ids = train_triplet_dict.get_neighbors(head_id, relation)
        if head_id in neighbor_ids:
            mask[idx] = 0
    return mask.bool()
