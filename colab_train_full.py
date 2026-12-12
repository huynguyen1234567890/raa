
import os
import json
import torch
import shutil
import random
import logging
import warnings
import glob
from abc import ABC
from copy import deepcopy
from typing import Dict, List, Tuple, Optional
from collections import deque
import numpy as np

import torch.nn as nn
import torch.utils.data
import torch.backends.cudnn as cudnn
from dataclasses import dataclass

from transformers import (
    AutoModel, 
    AutoConfig, 
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup, 
    get_cosine_schedule_with_warmup
)

class Args:
    pretrained_model = 'bert-base-uncased'
    task = 'wn18rr'
    train_path = 'data/WN18RR/train.txt.json'
    valid_path = 'data/WN18RR/valid.txt.json'
    model_dir = 'checkpoint/'
    eval_model_path = 'checkpoint/model_best.mdl'
    epochs = 1
    batch_size = 64
    lr = 5e-5
    lr_scheduler = 'linear'
    warmup = 400
    weight_decay = 1e-4
    grad_clip = 10.0
    dropout = 0.1
    additive_margin = 0.02
    t = 0.05
    finetune_t = True
    pooling = 'mean'
    max_num_tokens = 50
    use_link_graph = True
    use_self_negative = True
    pre_batch = 0
    pre_batch_weight = 0.5
    workers = 2
    use_amp = True
    print_freq = 20
    eval_every_n_step = 10000
    max_to_keep = 4
    seed = 42
    is_test = False
    rerank_n_hop = 2
    neighbor_weight = 0.02

args = Args()

def _setup_logger():
    log_format = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    logger.handlers = [console_handler]
    return logger

logger = _setup_logger()

# ========================================
# File: metric.py
# ========================================
import torch

from typing import List


def accuracy(output: torch.tensor, target: torch.tensor, topk=(1,)) -> List[torch.tensor]:
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# ========================================
# File: utils.py
# ========================================
import os
import glob
import torch
import shutil

import numpy as np
import torch.nn as nn



class AttrDict:
    pass


def save_checkpoint(state: dict, is_best: bool, filename: str):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, os.path.dirname(filename) + '/model_best.mdl')
    shutil.copyfile(filename, os.path.dirname(filename) + '/model_last.mdl')


def delete_old_ckt(path_pattern: str, keep=5):
    files = sorted(glob.glob(path_pattern), key=os.path.getmtime, reverse=True)
    for f in files[keep:]:
        logger.info('Delete old checkpoint1 {}'.format(f))
        os.system('rm -f {}'.format(f))


def report_num_trainable_parameters(model: torch.nn.Module) -> int:
    assert isinstance(model, torch.nn.Module), 'Argument must be nn.Module'

    num_parameters = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            num_parameters += np.prod(list(p.size()))
            logger.info('{}: {}'.format(name, np.prod(list(p.size()))))

    logger.info('Number of parameters: {}M'.format(num_parameters // 10**6))
    return num_parameters


def get_model_obj(model: nn.Module):
    return model.module if hasattr(model, "module") else model

def move_to_device(tensor, device):
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device, non_blocking=True)
    elif isinstance(tensor, dict):
        return {key: move_to_device(value, device) for key, value in tensor.items()}
    elif isinstance(tensor, list):
        return [move_to_device(x, device) for x in tensor]
    elif isinstance(tensor, tuple):
        return tuple(move_to_device(x, device) for x in tensor)
    else:
        return tensor

def split_and_move_to_cuda(tensor_list, device_ids):
    num_gpus = len(device_ids)
    split_batch_dict = [[] for _ in device_ids]

    for i, tensor in enumerate(tensor_list):
        device_id = device_ids[i % num_gpus]
        split_batch_dict[device_id].append(move_to_device(tensor, device_id))

    return split_batch_dict


def move_to_cuda(sample):
    if len(sample) == 0:
        return {}

    def _move_to_cuda(maybe_tensor):
        if torch.is_tensor(maybe_tensor):
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            # return maybe_tensor.cuda(non_blocking=True)
            return maybe_tensor.to(device)
        elif isinstance(maybe_tensor, dict):
            return {key: _move_to_cuda(value) for key, value in maybe_tensor.items()}
        elif isinstance(maybe_tensor, list):
            return [_move_to_cuda(x) for x in maybe_tensor]
            # return split_and_move_to_cuda(maybe_tensor, list(range(torch.cuda.device_count())))
        elif isinstance(maybe_tensor, tuple):
            return [_move_to_cuda(x) for x in maybe_tensor]
        else:
            return maybe_tensor

    return _move_to_cuda(sample)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch: int):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        logger.info('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches: int) -> str:
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


# ========================================
# File: triplet.py
# ========================================
import os
import json
import torch
from typing import List
from dataclasses import dataclass
from collections import deque
import numpy as np


@dataclass
class EntityExample:
    entity_id: str
    entity: str
    entity_desc: str = ''


class TripletDict:

    def __init__(self, path_list: List[str]):
        self.path_list = path_list
        logger.info('Triplets path: {}'.format(self.path_list))
        self.relations = set()
        self.hr2tails = {}
        self.triplet_cnt = 0

        for path in self.path_list:
            self._load(path)
        logger.info('Triplet statistics: {} relations, {} triplets'.format(len(self.relations), self.triplet_cnt))

    def _load(self, path: str):
        examples = json.load(open(path, 'r', encoding='utf-8'))
        examples += [reverse_triplet(obj) for obj in examples]
        for ex in examples:
            self.relations.add(ex['relation'])
            key = (ex['head_id'], ex['relation'])
            if key not in self.hr2tails:
                self.hr2tails[key] = set()
            self.hr2tails[key].add(ex['tail_id'])
        self.triplet_cnt = len(examples)

    def get_neighbors(self, h: str, r: str) -> set:
        return self.hr2tails.get((h, r), set())


class EntityDict:

    def __init__(self, entity_dict_dir: str, inductive_test_path: str = None):
        path = os.path.join(entity_dict_dir, 'entities.json')
        assert os.path.exists(path)
        self.entity_exs = [EntityExample(**obj) for obj in json.load(open(path, 'r', encoding='utf-8'))]

        if inductive_test_path:
            examples = json.load(open(inductive_test_path, 'r', encoding='utf-8'))
            valid_entity_ids = set()
            for ex in examples:
                valid_entity_ids.add(ex['head_id'])
                valid_entity_ids.add(ex['tail_id'])
            self.entity_exs = [ex for ex in self.entity_exs if ex.entity_id in valid_entity_ids]

        self.id2entity = {ex.entity_id: ex for ex in self.entity_exs}
        self.entity2idx = {ex.entity_id: i for i, ex in enumerate(self.entity_exs)}
        logger.info('Load {} entities from {}'.format(len(self.id2entity), path))

    def entity_to_idx(self, entity_id: str) -> int:
        return self.entity2idx[entity_id]

    def get_entity_by_id(self, entity_id: str) -> EntityExample:
        return self.id2entity[entity_id]

    def get_entity_by_idx(self, idx: int) -> EntityExample:
        return self.entity_exs[idx]

    def __len__(self):
        return len(self.entity_exs)


class LinkGraph:

    def __init__(self, train_path: str):
        logger.info('Start to build link graph from {}'.format(train_path))
        # id -> set(id)
        self.graph = {}
        examples = json.load(open(train_path, 'r', encoding='utf-8'))
        for ex in examples:
            head_id, tail_id = ex['head_id'], ex['tail_id']
            if head_id not in self.graph:
                self.graph[head_id] = set()
            self.graph[head_id].add(tail_id)
            if tail_id not in self.graph:
                self.graph[tail_id] = set()
            self.graph[tail_id].add(head_id)
        logger.info('Done build link graph with {} nodes'.format(len(self.graph)))

    def get_neighbor_ids(self, entity_id: str, max_to_keep=10) -> List[str]:
        # make sure different calls return the same results
        neighbor_ids = self.graph.get(entity_id, set())
        return sorted(list(neighbor_ids))[:max_to_keep]

    def get_n_hop_entity_indices(self, entity_id: str,
                                 entity_dict: EntityDict,
                                 n_hop: int = 2,
                                 # return empty if exceeds this number
                                 max_nodes: int = 100000) -> set:
        if n_hop < 0:
            return set()

        seen_eids = set()
        seen_eids.add(entity_id)
        queue = deque([entity_id])
        for i in range(n_hop):
            len_q = len(queue)
            for _ in range(len_q):
                tp = queue.popleft()
                a = self.graph.get(tp, set())
                for node in self.graph.get(tp, set()):
                    if node not in seen_eids:
                        queue.append(node)
                        seen_eids.add(node)
                        if len(seen_eids) > max_nodes:
                            return set()
        return set([entity_dict.entity_to_idx(e_id) for e_id in seen_eids])

def reverse_triplet(obj):
    return {
        'head_id': obj['tail_id'],
        'head': obj['tail'],
        'relation': 'inverse {}'.format(obj['relation']),
        'tail_id': obj['head_id'],
        'tail': obj['head']
    }


# ========================================
# File: dict_hub.py
# ========================================
import os
import glob

from transformers import AutoTokenizer


train_triplet_dict: TripletDict = None
all_triplet_dict: TripletDict = None
link_graph: LinkGraph = None
entity_dict: EntityDict = None
tokenizer: AutoTokenizer = None


def _init_entity_dict():
    global entity_dict
    if not entity_dict:
        entity_dict = EntityDict(entity_dict_dir=os.path.dirname(args.valid_path))


def _init_train_triplet_dict():
    global train_triplet_dict
    if not train_triplet_dict:
        train_triplet_dict = TripletDict(path_list=[args.train_path])


def _init_all_triplet_dict():
    global all_triplet_dict
    if not all_triplet_dict:
        path_pattern = '{}/*.txt.json'.format(os.path.dirname(args.train_path))
        all_triplet_dict = TripletDict(path_list=glob.glob(path_pattern))


def _init_link_graph():
    global link_graph
    if not link_graph:
        link_graph = LinkGraph(train_path=args.train_path)


def get_entity_dict():
    _init_entity_dict()
    return entity_dict


def get_train_triplet_dict():
    _init_train_triplet_dict()
    return train_triplet_dict


def get_all_triplet_dict():
    _init_all_triplet_dict()
    return all_triplet_dict


def get_link_graph():
    _init_link_graph()
    return link_graph


def build_tokenizer(args):
    global tokenizer
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
        logger.info('Build tokenizer from {}'.format(args.pretrained_model))


def get_tokenizer():
    if tokenizer is None:
        build_tokenizer(args)
    return tokenizer


# ========================================
# File: triplet_mask.py
# ========================================
import torch

from typing import List


entity_dict: EntityDict = get_entity_dict()
train_triplet_dict: TripletDict = get_train_triplet_dict() if not args.is_test else None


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


# ========================================
# File: doc.py
# ========================================
import os
import json
import torch
import torch.utils.data.dataset

from typing import Optional, List


entity_dict = get_entity_dict()
if args.use_link_graph:
    # make the lazy data loading happen
    get_link_graph()


def _custom_tokenize(text: str, text_pair: Optional[str] = None, text_triplet: Optional[str] = None) -> dict:
    tokenizer = get_tokenizer()
    if text_triplet:
        full_text = f"{text_pair} [SEP] {text_triplet}"
        encoded_inputs = tokenizer(text=text,
                                   text_pair=full_text,
                                   add_special_tokens=True,
                                   max_length=args.max_num_tokens,
                                   return_token_type_ids=True,
                                   truncation=True)
    else:
        encoded_inputs = tokenizer(text=text,
                                   text_pair=text_pair if text_pair else None,
                                   add_special_tokens=True,
                                   max_length=args.max_num_tokens,
                                   return_token_type_ids=True,
                                   truncation=True)
    return encoded_inputs


def _parse_entity_name(entity: str) -> str:
    # if args.task.lower() == 'wn18rr':
    #     # family_alcidae_NN_1
    #     entity = ' '.join(entity.split('_')[:-2])
    #     return entity
    # a very small fraction of entities in wiki5m do not have name
    return entity or ''


def _concat_name_desc(entity: str, entity_desc: str) -> str:
    if entity_desc.startswith(entity):
        entity_desc = entity_desc[len(entity):].strip()
    if entity_desc:
        return '{}: {}'.format(entity, entity_desc)
    return entity


def get_neighbor_desc(head_id: str, tail_id: str = None) -> str:
    neighbor_ids = get_link_graph().get_neighbor_ids(head_id)
    # avoid label leakage during training
    if not args.is_test:
        neighbor_ids = [n_id for n_id in neighbor_ids if n_id != tail_id]
    entities = [entity_dict.get_entity_by_id(n_id).entity for n_id in neighbor_ids]
    entities = [_parse_entity_name(entity) for entity in entities]
    return ' '.join(entities)


class Example:

    def __init__(self, head_id, relation, tail_id, **kwargs):
        self.head_id = head_id
        self.tail_id = tail_id
        self.relation = relation

    @property
    def head_desc(self):
        if not self.head_id:
            return ''
        return entity_dict.get_entity_by_id(self.head_id).entity_desc

    @property
    def tail_desc(self):
        return entity_dict.get_entity_by_id(self.tail_id).entity_desc

    @property
    def head(self):
        if not self.head_id:
            return ''
        return entity_dict.get_entity_by_id(self.head_id).entity

    @property
    def tail(self):
        return entity_dict.get_entity_by_id(self.tail_id).entity

    def vectorize(self, test=False) -> dict:
        head_desc, tail_desc = self.head_desc, self.tail_desc
        if args.use_link_graph:
            if len(head_desc.split()) < 20:
                head_desc += ' ' + get_neighbor_desc(head_id=self.head_id, tail_id=self.tail_id)
            if len(tail_desc.split()) < 20:
                tail_desc += ' ' + get_neighbor_desc(head_id=self.tail_id, tail_id=self.head_id)

        head_word = _parse_entity_name(self.head)
        head_text = _concat_name_desc(head_word, head_desc)
        head_encoded_inputs = _custom_tokenize(text=head_text)

        tail_word = _parse_entity_name(self.tail)
        tail_text = _concat_name_desc(tail_word, tail_desc)
        tail_encoded_inputs = _custom_tokenize(text=tail_text)

        if test:
            h_triple_encoded_inputs = _custom_tokenize(text=head_text, text_pair=self.relation)
        else:
            h_triple_encoded_inputs = _custom_tokenize(text=head_text, text_pair=self.relation, text_triplet=tail_text)

        return {'h_triple_token_ids': h_triple_encoded_inputs['input_ids'],
                'h_triple_token_type_ids': h_triple_encoded_inputs['token_type_ids'],
                'tail_token_ids': tail_encoded_inputs['input_ids'],
                'tail_token_type_ids': tail_encoded_inputs['token_type_ids'],
                'head_token_ids': head_encoded_inputs['input_ids'],
                'head_token_type_ids': head_encoded_inputs['token_type_ids'],
                'obj': self}


class Dataset(torch.utils.data.dataset.Dataset):

    def __init__(self, path, teset_set=False, examples=None):
        self.path_list = path.split(',')
        self.test_set = teset_set
        assert all(os.path.exists(path) for path in self.path_list) or examples
        if examples:
            self.examples = examples
        else:
            self.examples = []
            for path in self.path_list:
                if not self.examples:
                    self.examples = load_data(path)
                else:
                    self.examples.extend(load_data(path))

    def __len__(self):
        return len(self.examples)

    def get_related_triplets(self, head_id, relation, tail):
        related_triplets = []
        for example in self.examples:
            if example.relation == relation and example.tail_id != tail:
                related_triplets.append(example)
            # if example.head_id == head_id and example.relation == relation and example.tail_id != tail:
            #     related_triplets.append(example)
            # if example.head_id == head_id and example.relation != relation and example.tail_id != tail:
            #     related_triplets.append(example)
        return related_triplets

    # def __getitem__(self, index):
    #     return self.examples[index].vectorize()

    def __getitem__(self, index):
        example = self.examples[index]
        example_vectorized = example.vectorize(test=True)

        if self.test_set:
            # print('len(self.examples[index])={}'.format(len(self.examples[index])))
            return self.examples[index].vectorize(test=True)
        else:
            related_triplets = self.get_related_triplets(example.head_id, example.relation, example.tail_id)
            if len(related_triplets) == 0:
                related_triplets_vectorized = [example_vectorized]
                return {
                    'example_vectorized': example_vectorized,
                    'related_triplets_vectorized': related_triplets_vectorized
                }
            else:
                if len(related_triplets) > 3:
                    # logger.info('{} - {} has {} neighbors'.format(example.head_id, example.relation, len(related_triplets)))
                    related_triplets = related_triplets[:3]
                related_triplets_vectorized = [triplet.vectorize(test=False) for triplet in related_triplets]
                # print('len(related_triplets_vectorized)={}'.format(len(related_triplets_vectorized)))
                return {
                    'example_vectorized': example_vectorized,
                    'related_triplets_vectorized': related_triplets_vectorized
                }


def load_data(path: str,
              add_forward_triplet: bool = True,
              add_backward_triplet: bool = True) -> List[Example]:
    assert path.endswith('.json'), 'Unsupported format: {}'.format(path)
    assert add_forward_triplet or add_backward_triplet

    data = json.load(open(path, 'r', encoding='utf-8'))
    logger.info('Load {} examples from {}'.format(len(data), path))

    cnt = len(data)
    examples = []
    for i in range(cnt):
        obj = data[i]
        if add_forward_triplet:
            examples.append(Example(**obj))
        if add_backward_triplet:
            examples.append(Example(**reverse_triplet(obj)))
        data[i] = None
    return examples


def collate(batch_data: List[dict]) -> dict:
    h_triple_token_ids, h_triple_mask = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['h_triple_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    h_triple_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['h_triple_token_type_ids']) for ex in batch_data],
        need_mask=False)

    tail_token_ids, tail_mask = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['tail_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    tail_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['tail_token_type_ids']) for ex in batch_data],
        need_mask=False)

    head_token_ids, head_mask = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['head_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    head_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['example_vectorized']['head_token_type_ids']) for ex in batch_data],
        need_mask=False)

    related_h_triple_token_ids_list = []
    related_h_triple_token_type_ids_list = []
    related_h_triple_mask_list = []

    for ex in batch_data:
        related_h_triple_token_ids, related_h_triple_mask = to_indices_and_mask(
            [torch.LongTensor(related_ex['h_triple_token_ids']) for related_ex in ex['related_triplets_vectorized']],
            pad_token_id=get_tokenizer().pad_token_id)
        related_h_triple_token_type_ids = to_indices_and_mask(
            [torch.LongTensor(related_ex['h_triple_token_type_ids']) for related_ex in
             ex['related_triplets_vectorized']],
            need_mask=False)
        related_h_triple_token_ids_list.append((related_h_triple_token_ids))
        related_h_triple_mask_list.append(related_h_triple_mask)
        related_h_triple_token_type_ids_list.append(related_h_triple_token_type_ids)

    batch_exs = [ex['example_vectorized']['obj'] for ex in batch_data]
    batch_exs_list = [ex['related_triplets_vectorized'][0]['obj'] for ex in batch_data]

    batch_dict = {
        'h_triple_token_ids': h_triple_token_ids,
        'h_triple_mask': h_triple_mask,
        'h_triple_token_type_ids': h_triple_token_type_ids,
        'tail_token_ids': tail_token_ids,
        'tail_mask': tail_mask,
        'tail_token_type_ids': tail_token_type_ids,
        'head_token_ids': head_token_ids,
        'head_mask': head_mask,
        'head_token_type_ids': head_token_type_ids,
        'related_h_triple_token_ids_list': related_h_triple_token_ids_list,
        'related_h_triple_mask_list': related_h_triple_mask_list,
        'related_h_triple_token_type_ids_list': related_h_triple_token_type_ids_list,
        # 'related_head_token_ids_list': related_head_token_ids_list,
        # 'related_head_token_type_ids_list': related_head_token_type_ids_list,
        # 'related_head_mask_list': related_head_mask_list,
        'triplet_mask': construct_mask(row_exs=batch_exs) if not args.is_test else None,
        'self_negative_mask': construct_self_negative_mask(batch_exs) if not args.is_test else None,
        'related_triplet_mask': construct_mask(row_exs=batch_exs_list) if not args.is_test else None,
        # 'related_self_negative_mask': construct_self_negative_mask(batch_exs_list) if not args.is_test else None,
        'test_forward': False,
    }
    return batch_dict


def collate_test(batch_data: List[dict]) -> dict:
    h_triple_token_ids, h_triple_mask = to_indices_and_mask(
        [torch.LongTensor(ex['h_triple_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    h_triple_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['h_triple_token_type_ids']) for ex in batch_data],
        need_mask=False)

    tail_token_ids, tail_mask = to_indices_and_mask(
        [torch.LongTensor(ex['tail_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    tail_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['tail_token_type_ids']) for ex in batch_data],
        need_mask=False)

    head_token_ids, head_mask = to_indices_and_mask(
        [torch.LongTensor(ex['head_token_ids']) for ex in batch_data],
        pad_token_id=get_tokenizer().pad_token_id)
    head_token_type_ids = to_indices_and_mask(
        [torch.LongTensor(ex['head_token_type_ids']) for ex in batch_data],
        need_mask=False)

    batch_exs = [ex['obj'] for ex in batch_data]
    batch_dict = {
        'h_triple_token_ids': h_triple_token_ids,
        'h_triple_mask': h_triple_mask,
        'h_triple_token_type_ids': h_triple_token_type_ids,
        'tail_token_ids': tail_token_ids,
        'tail_mask': tail_mask,
        'tail_token_type_ids': tail_token_type_ids,
        'head_token_ids': head_token_ids,
        'head_mask': head_mask,
        'head_token_type_ids': head_token_type_ids,
        'related_h_triple_token_ids_list': None,
        'related_h_triple_mask_list': None,
        'related_h_triple_token_type_ids_list': None,
        'related_head_token_ids_list': None,
        'related_head_token_type_ids_list': None,
        'related_head_mask_list': None,
        'batch_data': batch_exs,
        'triplet_mask': construct_mask(row_exs=batch_exs) if not args.is_test else None,
        'self_negative_mask': construct_self_negative_mask(batch_exs) if not args.is_test else None,
        'test_forward': True,
    }

    return batch_dict


def to_indices_and_mask(batch_tensor, pad_token_id=0, need_mask=True):
    mx_len = max([t.size(0) for t in batch_tensor])
    batch_size = len(batch_tensor)
    indices = torch.LongTensor(batch_size, mx_len).fill_(pad_token_id)
    # For BERT, mask value of 1 corresponds to a valid position
    if need_mask:
        mask = torch.ByteTensor(batch_size, mx_len).fill_(0)
    for i, t in enumerate(batch_tensor):
        indices[i, :len(t)].copy_(t)
        if need_mask:
            mask[i, :len(t)].fill_(1)
    if need_mask:
        return indices, mask
    else:
        return indices


# ========================================
# File: models.py
# ========================================
from abc import ABC
from copy import deepcopy

import torch
import torch.nn as nn

from dataclasses import dataclass
from transformers import AutoModel, AutoConfig



def build_model(args) -> nn.Module:
    return CustomBertModel(args)


@dataclass
class ModelOutput:
    related_logits: torch.tensor
    related_labels: torch.tensor
    hr_labels: torch.tensor
    hr_logits: torch.tensor


class CustomBertModel(nn.Module, ABC):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.config = AutoConfig.from_pretrained(args.pretrained_model)
        self.log_inv_t = torch.nn.Parameter(torch.tensor(1.0 / args.t).log(), requires_grad=args.finetune_t)
        self.add_margin = args.additive_margin
        self.batch_size = args.batch_size
        self.pre_batch = args.pre_batch
        num_pre_batch_vectors = max(1, self.pre_batch) * self.batch_size
        random_vector = torch.randn(num_pre_batch_vectors, self.config.hidden_size)
        self.register_buffer("pre_batch_vectors",
                             nn.functional.normalize(random_vector, dim=1),
                             persistent=False)
        self.offset = 0
        self.pre_batch_exs = [None for _ in range(num_pre_batch_vectors)]

        self.hr_bert = AutoModel.from_pretrained(args.pretrained_model)
        self.tail_bert = deepcopy(self.hr_bert)

    def _encode(self, encoder, token_ids, mask, token_type_ids):
        outputs = encoder(input_ids=token_ids,
                          attention_mask=mask,
                          token_type_ids=token_type_ids,
                          return_dict=True)

        last_hidden_state = outputs.last_hidden_state
        cls_output = last_hidden_state[:, 0, :]
        cls_output = _pool_output(self.args.pooling, cls_output, mask, last_hidden_state)
        return cls_output

    def forward(self, related_h_triple_token_ids_list, related_h_triple_mask_list, related_h_triple_token_type_ids_list,
                h_triple_token_ids, h_triple_mask, h_triple_token_type_ids,
                tail_token_ids, tail_mask, tail_token_type_ids,
                head_token_ids, head_mask, head_token_type_ids,
                test_forward,
                only_ent_embedding=False, **kwargs) -> dict:

        if test_forward:
            if only_ent_embedding:
                return self.predict_ent_embedding(tail_token_ids=tail_token_ids,
                                                  tail_mask=tail_mask,
                                                  tail_token_type_ids=tail_token_type_ids)
            hr_vector = self._encode(self.hr_bert,
                                     token_ids=h_triple_token_ids,
                                     mask=h_triple_mask,
                                     token_type_ids=h_triple_token_type_ids)

            tail_vector = self._encode(self.tail_bert,
                                       token_ids=tail_token_ids,
                                       mask=tail_mask,
                                       token_type_ids=tail_token_type_ids)

            head_vector = self._encode(self.tail_bert,
                                       token_ids=head_token_ids,
                                       mask=head_mask,
                                       token_type_ids=head_token_type_ids)

            # DataParallel only support tensor/dict
            # del related_h_triple_token_ids_list, related_h_triple_mask_list, related_h_triple_token_type_ids_list
            # del h_triple_token_ids, h_triple_mask, h_triple_token_type_ids, tail_token_ids, tail_mask, tail_token_type_ids, head_token_ids, head_mask, head_token_type_ids,
            return {'hr_vector': hr_vector,
                    'tail_vector': tail_vector,
                    'head_vector': head_vector,
                    'related': False}
        # follow is true code
        else:
            tail_vector = self._encode(self.tail_bert,
                                       token_ids=tail_token_ids,
                                       mask=tail_mask,
                                       token_type_ids=tail_token_type_ids)
            hr_vector = self._encode(self.hr_bert,
                                     token_ids=h_triple_token_ids,
                                     mask=h_triple_mask,
                                     token_type_ids=h_triple_token_type_ids)
            head_vector = self._encode(self.tail_bert,
                                       token_ids=head_token_ids,
                                       mask=head_mask,
                                       token_type_ids=head_token_type_ids)

            # ======  follow related======
            hr_vector_list = []
            related_head_vector_list = []
            for related_h_triple_token_ids, related_h_triple_mask, related_h_triple_token_type_ids in zip(
                    related_h_triple_token_ids_list, related_h_triple_mask_list, related_h_triple_token_type_ids_list):
                re_hr_vector = self._encode(self.hr_bert,
                                         token_ids=related_h_triple_token_ids,
                                         mask=related_h_triple_mask,
                                         token_type_ids=related_h_triple_token_type_ids)
                hr_vector_list.append(re_hr_vector)
            averaged_hr_vectors = [torch.mean(hr_vec, dim=0, keepdim=True) for hr_vec in hr_vector_list]
            final_hr_vector = torch.cat(averaged_hr_vectors, dim=0)

        # # follow is topk train code
        # else:
        #     tail_vector = self._encode(self.tail_bert,
        #                                token_ids=tail_token_ids,
        #                                mask=tail_mask,
        #                                token_type_ids=tail_token_type_ids)
        #     hr_vector = self._encode(self.hr_bert,
        #                              token_ids=h_triple_token_ids,
        #                              mask=h_triple_mask,
        #                              token_type_ids=h_triple_token_type_ids)
        #     head_vector = self._encode(self.tail_bert,
        #                                token_ids=head_token_ids,
        #                                mask=head_mask,
        #                                token_type_ids=head_token_type_ids)
        #
        #     # ======  follow related======
        #     hr_vector_list = []
        #     related_head_vector_list = []
        #     for related_h_triple_token_ids, related_h_triple_mask, related_h_triple_token_type_ids in zip(
        #             related_h_triple_token_ids_list, related_h_triple_mask_list, related_h_triple_token_type_ids_list):
        #         re_hr_vector = self._encode(self.hr_bert,
        #                                     token_ids=related_h_triple_token_ids,
        #                                     mask=related_h_triple_mask,
        #                                     token_type_ids=related_h_triple_token_type_ids)
        #         hr_vector_list.append(re_hr_vector)
        #
        #     # for related_head_token_ids, related_head_mask, related_head_token_type_ids in zip(
        #     #         related_head_token_ids_list, related_head_mask_list,related_head_token_type_ids_list):
        #     #     related_head_vector = self._encode(self.tail_bert,
        #     #                                        token_ids=related_head_token_ids,
        #     #                                        mask=related_head_mask,
        #     #                                        token_type_ids=related_head_token_type_ids)
        #     #     related_head_vector_list.append(related_head_vector)
        #     # Average each tensor along the first dimension to get (1, 768)
        #
        #     # =====used to test , cosine======
        #     # 计算相似度
        #     similarity_results = []
        #     for i in range(hr_vector.size(0)):
        #         hr_vector_i = hr_vector[i, :]
        #         hr_vector_i = hr_vector_i.unsqueeze(0)  # 变为 (1, 768)
        #         similarity = hr_vector_i.mm(hr_vector_list[i].t())  # 计算相似度
        #         similarity_results.append(similarity.squeeze(0))  # 去掉第一个维度
        #
        #     # 排序并提取排名前五的 hr_vector_list[i]
        #     top_five_vectors = []
        #     for i, similarity in enumerate(similarity_results):
        #         k = min(similarity.size(0), 5)
        #         # 获取前五名的索引
        #         _, top_indices = torch.topk(similarity, k=k, dim=0, largest=True, sorted=True)
        #
        #         # 从 hr_vector_list 中提取前五名
        #         top_vectors = [hr_vector_list[i][idx].unsqueeze(0) for idx in top_indices]
        #         top_vectors = torch.cat(top_vectors, dim=0)
        #         top_five_vectors.append(top_vectors)
        #
        #     averaged_hr_vectors = [torch.mean(hr_vec, dim=0, keepdim=True) for hr_vec in top_five_vectors]
        #     final_hr_vector = torch.cat(averaged_hr_vectors, dim=0)

            return {'related_hr_vector': final_hr_vector,
                    'hr_vector': hr_vector,
                    'tail_vector': tail_vector,
                    'head_vector': head_vector,
                    'related': True}

    def compute_logits(self, output_dict: dict, batch_dict: dict) -> dict:
        if output_dict['related'] == True:
            related_hr_vector, tail_vector = output_dict['related_hr_vector'], output_dict['tail_vector']

            related_batch_size = related_hr_vector.size(0)
            related_labels = torch.arange(related_batch_size).to(related_hr_vector.device)
            related_logits = related_hr_vector.mm(tail_vector.t())
            if self.training:
                related_logits -= torch.zeros(related_logits.size()).fill_diagonal_(self.add_margin).to(related_logits.device)
            related_logits *= self.log_inv_t.exp()
            related_triplet_mask = batch_dict.get('related_triplet_mask', None)
            if related_triplet_mask is not None:
                related_logits.masked_fill_(~related_triplet_mask, -1e4)
            # if self.args.use_self_negative and self.training:
            #     related_head_vector = output_dict['related_head_vector']
            #     self_neg_related_logits = torch.sum(related_hr_vector * related_head_vector, dim=1) * self.log_inv_t.exp()
            #     self_negative_related_mask = batch_dict['related_self_negative_mask']
            #     self_neg_related_logits.masked_fill_(~self_negative_related_mask, -1e4)
            #     related_logits = torch.cat([related_logits, self_neg_related_logits.unsqueeze(1)], dim=-1)

            tail_vector, hr_vector = output_dict['tail_vector'], output_dict['hr_vector']
            hr_batch_size = hr_vector.size(0)
            hr_labels = torch.arange(hr_batch_size).to(hr_vector.device)
            hr_logits = hr_vector.mm(tail_vector.t())
            if self.training:
                hr_logits -= torch.zeros(hr_logits.size()).fill_diagonal_(self.add_margin).to(hr_logits.device)
                hr_logits *= self.log_inv_t.exp()
            triplet_mask = batch_dict.get('triplet_mask', None)
            if triplet_mask is not None:
                hr_logits.masked_fill_(~triplet_mask, -1e4)
            if self.args.use_self_negative and self.training:
                head_vector = output_dict['head_vector']
                self_neg_logits = torch.sum(hr_vector * head_vector, dim=1) * self.log_inv_t.exp()
                self_negative_mask = batch_dict['self_negative_mask']
                self_neg_logits.masked_fill_(~self_negative_mask, -1e4)
                hr_logits = torch.cat([hr_logits, self_neg_logits.unsqueeze(1)], dim=-1)
            return {'related_logits': related_logits,
                    'related_labels': related_labels,
                    'hr_labels': hr_labels,
                    'hr_logits': hr_logits}
        else:
            hr_vector, tail_vector = output_dict['hr_vector'], output_dict['tail_vector']
            batch_size = hr_vector.size(0)
            hr_labels = torch.arange(batch_size).to(hr_vector.device)
            hr_logits = hr_vector.mm(tail_vector.t())

            if self.training:
                hr_logits -= torch.zeros(hr_logits.size()).fill_diagonal_(self.add_margin).to(hr_logits.device)
                hr_logits *= self.log_inv_t.exp()

            # 因为doc中该内容没有实现，先不完成该项目
            triplet_mask = batch_dict.get('triplet_mask', None)
            if triplet_mask is not None:
                hr_logits.masked_fill_(~triplet_mask, -1e4)
                # print("triplet_mask")

            if self.pre_batch > 0 and self.training:
                pre_batch_logits = self._compute_pre_batch_logits(hr_vector, tail_vector, batch_dict)
                hr_logits = torch.cat([hr_logits, pre_batch_logits], dim=-1)
                # print("pre_batch")

            if self.args.use_self_negative and self.training:
                head_vector = output_dict['head_vector']
                self_neg_logits = torch.sum(hr_vector * head_vector, dim=1) * self.log_inv_t.exp()
                self_negative_mask = batch_dict['self_negative_mask']
                self_neg_logits.masked_fill_(~self_negative_mask, -1e4)
                hr_logits = torch.cat([hr_logits, self_neg_logits.unsqueeze(1)], dim=-1)
                # print("self-negative")

            return {'related_logits': None,
                    'related_labels': None,
                    'hr_labels': hr_labels,
                    'hr_logits': hr_logits}

    def _compute_pre_batch_logits(self, hr_vector: torch.tensor,
                                  tail_vector: torch.tensor,
                                  batch_dict: dict) -> torch.tensor:
        assert tail_vector.size(0) == self.batch_size
        batch_exs = batch_dict['batch_data']
        # batch_size x num_neg
        pre_batch_logits = hr_vector.mm(self.pre_batch_vectors.clone().t())
        # pre_batch_logits = torch.cdist(hr_vector, self.pre_batch_vectors.clone(), p=2).clone()
        pre_batch_logits *= self.log_inv_t.exp() * self.args.pre_batch_weight
        if self.pre_batch_exs[-1] is not None:
            pre_triplet_mask = construct_mask(batch_exs, self.pre_batch_exs).to(hr_vector.device)
            pre_batch_logits.masked_fill_(~pre_triplet_mask, -1e4)

        self.pre_batch_vectors[self.offset:(self.offset + self.batch_size)] = tail_vector.data.clone()
        self.pre_batch_exs[self.offset:(self.offset + self.batch_size)] = batch_exs
        self.offset = (self.offset + self.batch_size) % len(self.pre_batch_exs)

        return pre_batch_logits

    @torch.no_grad()
    def predict_ent_embedding(self, tail_token_ids, tail_mask, tail_token_type_ids, **kwargs) -> dict:
        ent_vectors = self._encode(self.tail_bert,
                                   token_ids=tail_token_ids,
                                   mask=tail_mask,
                                   token_type_ids=tail_token_type_ids)
        return {'ent_vectors': ent_vectors.detach()}


def _pool_output(pooling: str,
                 cls_output: torch.tensor,
                 mask: torch.tensor,
                 last_hidden_state: torch.tensor) -> torch.tensor:
    if pooling == 'cls':
        output_vector = cls_output
    elif pooling == 'max':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).long()
        last_hidden_state[input_mask_expanded == 0] = -1e4
        output_vector = torch.max(last_hidden_state, 1)[0]
    elif pooling == 'mean':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-4)
        output_vector = sum_embeddings / sum_mask
    else:
        assert False, 'Unknown pooling mode: {}'.format(pooling)

    output_vector = nn.functional.normalize(output_vector, dim=1)
    return output_vector


# ========================================
# File: trainer.py
# ========================================
import glob
import json
import torch
import shutil

import torch.nn as nn
import torch.utils.data

from typing import Dict
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers import AdamW

# from doc_norela import Dataset, collate, collate_test


class Trainer:

    def __init__(self, args, ngpus_per_node):
        self.args = args
        self.ngpus_per_node = ngpus_per_node
        build_tokenizer(args)

        # create model
        logger.info("=> creating model")
        self.model = build_model(self.args)
        logger.info(self.model)
        self._setup_training()

        # define loss function (criterion) and optimizer
        self.criterion = nn.CrossEntropyLoss().cuda()

        self.optimizer = AdamW([p for p in self.model.parameters() if p.requires_grad],
                               lr=args.lr,
                               weight_decay=args.weight_decay)
        report_num_trainable_parameters(self.model)

        train_dataset = Dataset(path=args.train_path, teset_set=False)
        valid_dataset = Dataset(path=args.valid_path, teset_set=False) if args.valid_path else None
        num_training_steps = args.epochs * len(train_dataset) // max(args.batch_size, 1)
        args.warmup = min(args.warmup, num_training_steps // 10)
        logger.info('Total training steps: {}, warmup steps: {}'.format(num_training_steps, args.warmup))
        self.scheduler = self._create_lr_scheduler(num_training_steps)
        self.best_metric = None

        self.train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate,
            num_workers=args.workers,
            pin_memory=False,
            drop_last=True)

        self.valid_loader = None
        if valid_dataset:
            self.valid_loader = torch.utils.data.DataLoader(
                valid_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collate,
                num_workers=args.workers,
                pin_memory=False)

    def train_loop(self):
        if self.args.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.epochs):
            # train for one epoch
            self.train_epoch(epoch)
            self._run_eval(epoch=epoch)

    @torch.no_grad()
    def _run_eval(self, epoch, step=0):
        metric_dict = self.eval_epoch(epoch)
        is_best = self.valid_loader and (self.best_metric is None or metric_dict['Acc@1'] > self.best_metric['Acc@1'])
        if is_best:
            self.best_metric = metric_dict

        filename = '{}/checkpoint_{}_{}.mdl'.format(self.args.model_dir, epoch, step)
        if step == 0:
            filename = '{}/checkpoint_epoch{}.mdl'.format(self.args.model_dir, epoch)
        save_checkpoint({
            'epoch': epoch,
            'args': self.args.__dict__,
            'state_dict': self.model.state_dict(),
        }, is_best=is_best, filename=filename)
        delete_old_ckt(path_pattern='{}/checkpoint_*.mdl'.format(self.args.model_dir),
                       keep=self.args.max_to_keep)

    @torch.no_grad()
    def eval_epoch(self, epoch) -> Dict:
        if not self.valid_loader:
            return {}

        losses = AverageMeter('Loss', ':.4')
        top1 = AverageMeter('Acc@1', ':6.2f')
        top3 = AverageMeter('Acc@3', ':6.2f')

        for i, batch_dict in enumerate(self.valid_loader):
            self.model.eval()

            if torch.cuda.is_available():
                batch_dict = move_to_cuda(batch_dict)
            batch_size = self.args.batch_size

            outputs = self.model(**batch_dict)
            outputs = get_model_obj(self.model).compute_logits(output_dict=outputs, batch_dict=batch_dict)
            outputs = ModelOutput(**outputs)
            logits, labels = outputs.hr_logits, outputs.hr_labels
            loss = self.criterion(logits, labels)
            losses.update(loss.item(), batch_size)

            acc1, acc3 = accuracy(logits, labels, topk=(1, 3))
            top1.update(acc1.item(), batch_size)
            top3.update(acc3.item(), batch_size)

        metric_dict = {'Acc@1': round(top1.avg, 3),
                       'Acc@3': round(top3.avg, 3),
                       'loss': round(losses.avg, 3)}
        logger.info('Epoch {}, valid metric: {}'.format(epoch, json.dumps(metric_dict)))

        # Ensure memory is cleared
        # del losses, top1, top3, outputs, logits, labels
        # torch.cuda.empty_cache()
        return metric_dict

    def train_epoch(self, epoch):
        losses = AverageMeter('Loss', ':.4')
        related_losses = AverageMeter('Loss', ':.4')
        hr_losses = AverageMeter('Loss', ':.4')
        top1 = AverageMeter('Acc@1', ':6.2f')
        top3 = AverageMeter('Acc@3', ':6.2f')
        inv_t = AverageMeter('InvT', ':6.2f')
        progress = ProgressMeter(
            len(self.train_loader),
            [losses, inv_t, top1, top3, hr_losses, related_losses],
            prefix="Epoch: [{}]".format(epoch))

        for i, batch_dict in enumerate(self.train_loader):
            # switch to train mode
            self.model.train()

            if torch.cuda.is_available():
                batch_dict = move_to_cuda(batch_dict)

            if self.args.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(**batch_dict)
            else:
                outputs = self.model(**batch_dict)
            outputs = get_model_obj(self.model).compute_logits(output_dict=outputs, batch_dict=batch_dict)
            outputs = ModelOutput(**outputs)
            related_logits, related_labels = outputs.related_logits, outputs.related_labels
            assert related_logits.size(0) == self.args.batch_size
            # head + relation -> tail
            related_loss = self.criterion(related_logits, related_labels)
            # tail -> head + relation
            related_loss = related_loss + self.criterion(related_logits[:, :self.args.batch_size].t(), related_labels)

            hr_logits, hr_labels = outputs.hr_logits, outputs.hr_labels
            assert hr_logits.size(0) == self.args.batch_size
            # head + relation -> tail
            hr_loss = self.criterion(hr_logits, hr_labels)
            # tail -> head + relation
            hr_loss = hr_loss + self.criterion(hr_logits[:, :self.args.batch_size].t(), hr_labels)

            loss = 0.2*related_loss + 1*hr_loss
            # loss = hr_loss

            acc1, acc3 = accuracy(hr_logits, hr_labels, topk=(1, 3))
            top1.update(acc1.item(), self.args.batch_size)
            top3.update(acc3.item(), self.args.batch_size)

            # inv_t.update(20, 1)
            losses.update(loss.item(), self.args.batch_size)
            related_losses.update(related_loss.item(), self.args.batch_size)
            hr_losses.update(hr_loss.item(), self.args.batch_size)

            # compute gradient and do SGD step
            self.optimizer.zero_grad()
            if self.args.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.optimizer.step()
            self.scheduler.step()

            if i % self.args.print_freq == 0:
                progress.display(i)
            if (i + 1) % self.args.eval_every_n_step == 0:
                self._run_eval(epoch=epoch, step=i + 1)
            # 确保在每次循环结束后清理不必要的变量
            # del batch_dict, outputs, logits, labels
            # torch.cuda.empty_cache()
        logger.info('Learning rate: {}'.format(self.scheduler.get_last_lr()[0]))

    def _setup_training(self):
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        # if torch.cuda.device_count() > 1:
        #     self.model = torch.nn.DataParallel(self.model).cuda()
        # elif torch.cuda.is_available():
        #     self.model.cuda()
        # else:
        #     logger.info('No gpu will be used')

    def _create_lr_scheduler(self, num_training_steps):
        if self.args.lr_scheduler == 'linear':
            return get_linear_schedule_with_warmup(optimizer=self.optimizer,
                                                   num_warmup_steps=self.args.warmup,
                                                   num_training_steps=num_training_steps)
        elif self.args.lr_scheduler == 'cosine':
            return get_cosine_schedule_with_warmup(optimizer=self.optimizer,
                                                   num_warmup_steps=self.args.warmup,
                                                   num_training_steps=num_training_steps)
        else:
            assert False, 'Unknown lr scheduler: {}'.format(self.args.scheduler)



# ========================================
# MAIN FUNCTION
# ========================================
def main():
    ngpus_per_node = torch.cuda.device_count()
    cudnn.benchmark = True
    logger.info("Use {} gpus for training".format(ngpus_per_node))
    
    trainer = Trainer(args, ngpus_per_node=ngpus_per_node)
    logger.info('Args={}'.format(json.dumps(args.__dict__, ensure_ascii=False, indent=4)))
    trainer.train_loop()

if __name__ == '__main__':
    main()
