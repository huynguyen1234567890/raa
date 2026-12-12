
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
from collections import OrderedDict
import numpy as np
import tqdm
from time import time

import torch.nn as nn
import torch.utils.data
import torch.backends.cudnn as cudnn
from dataclasses import dataclass, asdict

from transformers import (
    AutoModel, 
    AutoConfig, 
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup, 
    get_cosine_schedule_with_warmup
)

# ==========================================
# CẤU HÌNH Args ĐỂ EVALUATE/TEST
# ==========================================
class Args:
    pretrained_model = 'bert-base-uncased'
    task = 'wn18rr'
    
    # TRỎ ĐẾN FILE TEST CỦA BẠN (.json)
    train_path = '/content/drive/MyDrive/DACN/data_model/data/WN18RR/train.txt.json'
    valid_path = '/content/drive/MyDrive/DACN/data_model/data/WN18RR/valid.txt.json' # ĐỔI THÀNH FILE TEST CỦA BẠN NẾU MUỐN TEST CUSTOM
    
    # TRỎ ĐẾN TRỌNG SỐ MÔ HÌNH BẠN ĐÃ TRAIN
    model_dir = 'checkpoint/'
    eval_model_path = '/content/drive/MyDrive/DACN/data_model/checkpoint/model_best.mdl'
    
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
    
    # BẬT CHẾ ĐỘ TEST = TRUE
    is_test = True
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
# File: predict.py
# ========================================
import os
import json
import tqdm
import torch
import torch.utils.data

from typing import List
from collections import OrderedDict

# from doc_norela import collate, Example, Dataset, collate_test


class BertPredictor:

    def __init__(self):
        self.model = None
        self.train_args = AttrDict()
        self.use_cuda = False

    def load(self, ckt_path, use_data_parallel=False):
        assert os.path.exists(ckt_path)
        ckt_dict = torch.load(ckt_path, map_location=lambda storage, loc: storage)
        self.train_args.__dict__ = ckt_dict['args']
        self._setup_args()
        build_tokenizer(self.train_args)
        self.model = build_model(self.train_args)

        # DataParallel will introduce 'module.' prefix
        state_dict = ckt_dict['state_dict']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith('module.'):
                k = k[len('module.'):]
            new_state_dict[k] = v
        self.model.load_state_dict(new_state_dict, strict=True)
        self.model.eval()

        if use_data_parallel and torch.cuda.device_count() > 1:
            logger.info('Use data parallel predictor')
            self.model = torch.nn.DataParallel(self.model).cuda()
            self.use_cuda = True
        elif torch.cuda.is_available():
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            self.model.to(device)
            # self.model.cuda()
            self.use_cuda = True
        logger.info('Load model from {} successfully'.format(ckt_path))

    def _setup_args(self):
        for k, v in args.__dict__.items():
            if k not in self.train_args.__dict__:
                logger.info('Set default attribute: {}={}'.format(k, v))
                self.train_args.__dict__[k] = v
        logger.info('Args used in training: {}'.format(json.dumps(self.train_args.__dict__, ensure_ascii=False, indent=4)))
        args.use_link_graph = self.train_args.use_link_graph
        args.is_test = True

    @torch.no_grad()
    def predict_by_examples(self, examples: List[Example]):
        data_loader = torch.utils.data.DataLoader(
            Dataset(path='', examples=examples, teset_set=False),
            num_workers=1,
            batch_size=args.batch_size,
            collate_fn=collate,
            shuffle=False)

        hr_tensor_list, tail_tensor_list, related_hr_tensor_list = [], [], []
        for idx, batch_dict in enumerate(data_loader):
            if self.use_cuda:
                batch_dict = move_to_cuda(batch_dict)
            outputs = self.model(**batch_dict)
            hr_tensor_list.append(outputs['hr_vector'])
            tail_tensor_list.append(outputs['tail_vector'])
            related_hr_tensor_list.append(outputs['related_hr_vector'])

        return torch.cat(hr_tensor_list, dim=0), torch.cat(tail_tensor_list, dim=0), torch.cat(related_hr_tensor_list, dim=0)

    @torch.no_grad()
    def predict_by_entities(self, entity_exs) -> torch.tensor:
        examples = []
        for entity_ex in entity_exs:
            examples.append(Example(head_id='', relation='',
                                    tail_id=entity_ex.entity_id))
        data_loader = torch.utils.data.DataLoader(
            Dataset(path='', examples=examples, teset_set=True),
            num_workers=2,
            batch_size=args.batch_size,
            collate_fn=collate_test,
            shuffle=False)

        ent_tensor_list = []
        for idx, batch_dict in enumerate(tqdm.tqdm(data_loader)):
            batch_dict['only_ent_embedding'] = True
            if self.use_cuda:
                batch_dict = move_to_cuda(batch_dict)
            outputs = self.model(**batch_dict)
            ent_tensor_list.append(outputs['ent_vectors'])

        return torch.cat(ent_tensor_list, dim=0)


# ========================================
# File: rerank.py
# ========================================
import torch
from typing import List
# from doc_norela import Example
import numpy as np


def rerank_by_graph(related_batch_score: torch.tensor,
                    batch_score: torch.tensor,
                    examples: List[Example],
                    entity_dict: EntityDict):

    if args.task == 'wiki5m_ind':
        assert args.neighbor_weight < 1e-6, 'Inductive setting can not use re-rank strategy'

    if args.neighbor_weight < 1e-6:
        return
    related_batch_sorted_score, related_batch_sorted_indices = torch.sort(related_batch_score, dim=-1, descending=True)
    for idx in range(batch_score.size(0)): 
        cur_ex = examples[idx]             
        n_hop_indices = get_link_graph().get_n_hop_entity_indices(cur_ex.head_id,
                                                                  entity_dict=entity_dict,
                                                                  n_hop=args.rerank_n_hop)

        delta = torch.tensor([args.neighbor_weight for _ in n_hop_indices]).to(batch_score.device)
        n_hop_indices = torch.LongTensor(list(n_hop_indices)).to(batch_score.device)
        batch_score[idx].index_add_(0, n_hop_indices, delta)

        # related_n_hop_indices = related_batch_sorted_indices[idx][:len(delta)]
        # batch_score[idx].index_add_(0, related_n_hop_indices, delta)

        related_n_hop_indices = related_batch_sorted_indices[idx][:len(delta)]
        redelta = torch.tensor([0.0 for _ in related_n_hop_indices]).to(batch_score.device)
        batch_score[idx].index_add_(0, related_n_hop_indices, redelta)

        # The test set of FB15k237 removes triples that are connected in train set,
        # so any two entities that are connected in train set will not appear in test,
        # however, this is not a trick that could generalize.
        # by default, we do not use this piece of code .

        # if args.task == 'FB15k237':
        #     n_hop_indices = get_link_graph().get_n_hop_entity_indices(cur_ex.head_id,
        #                                                               entity_dict=entity_dict,
        #                                                               n_hop=1)
        #     n_hop_indices.remove(entity_dict.entity_to_idx(cur_ex.head_id))
        #     delta = torch.tensor([-0.5 for _ in n_hop_indices]).to(batch_score.device)
        #     n_hop_indices = torch.LongTensor(list(n_hop_indices)).to(batch_score.device)
        #
        #     batch_score[idx].index_add_(0, n_hop_indices, delta)


# ========================================
# File: evaluate.py
# ========================================
import os
import json
import tqdm
import torch
from time import time
from typing import List, Tuple
from dataclasses import dataclass, asdict
# from doc_norela import load_data, Example

# get all entities dictionary
def _setup_entity_dict() -> EntityDict:
    if args.task == 'wiki5m_ind':
        return EntityDict(entity_dict_dir=os.path.dirname(args.valid_path),
                          inductive_test_path=args.valid_path)
    return get_entity_dict()


# Iterate over all relations and head-relation pairs in the triplet dictionary
def find_all_heads_for_tail(entity_id: str, cur_ex_tail_id, all_triplet_dict, mask_indices):
    '''
    entity_id:         current head entity id
    cur_ex_tail_id:    current tail entity id
    all_triplet_dict:  all triples dictionary
    '''
    for (head_id, relation), tail_ids in all_triplet_dict.hr2tails.items():
        if entity_id in tail_ids:
            if head_id == cur_ex_tail_id:
                continue
            mask_indices.append(entity_dict.entity_to_idx(head_id))

    return mask_indices

# get all entities dictionary
entity_dict = _setup_entity_dict()
# get all triples dictionary
all_triplet_dict = get_all_triplet_dict()


@dataclass
class PredInfo:
    head: str
    relation: str
    tail: str
    pred_tail: str
    pred_score: float
    topk_score_info: str
    rank: int
    correct: bool


@torch.no_grad()
def compute_metrics(related_hr_tensor: torch.tensor,
                    hr_tensor: torch.tensor,
                    entities_tensor: torch.tensor,
                    target: List[int],
                    examples: List[Example],
                    k=20, batch_size=256) -> Tuple:
    '''
    related_hr_tensor: the embedding (head-anchor, relation, tail-anchors)
    hr_tensor:         the embedding (head-anchor, relation)
    entities_tensor:   the embedding of tail entities set t
    target:            target entity
    examples:          the all triples
    k:                 save top-k prediction and its probability
    '''
    assert hr_tensor.size(1) == entities_tensor.size(1)
    assert hr_tensor.size(0) == related_hr_tensor.size(0)
    total = hr_tensor.size(0)
    entity_cnt = len(entity_dict)
    assert entity_cnt == entities_tensor.size(0)
    target = torch.LongTensor(target).unsqueeze(-1).to(hr_tensor.device)
    topk_scores, topk_indices = [], []
    ranks = []

    mean_rank, mrr, hit1, hit3, hit10, hit50 = 0, 0, 0, 0, 0, 0

    for start in tqdm.tqdm(range(0, total, batch_size)):
        end = start + batch_size
        # Calculate scores within batchsize using matrix multiplication
        # hr_tensor is a two-dimensional tensor
        # entities_tensor is a two-dimensional tensor
        batch_score = torch.mm(hr_tensor[start:end, :], entities_tensor.t())
        related_batch_score = torch.mm(related_hr_tensor[start:end, :], entities_tensor.t())

        assert entity_cnt == batch_score.size(1)
        batch_target = target[start:end]

        # re-ranking based on topological structure
        rerank_by_graph(related_batch_score, batch_score, examples[start:end], entity_dict=entity_dict)

        # filter known triplets
        for idx in range(batch_score.size(0)):
            mask_indices = []
            cur_ex = examples[start + idx]
            gold_neighbor_ids = all_triplet_dict.get_neighbors(cur_ex.head_id, cur_ex.relation)
            if len(gold_neighbor_ids) > 10000:
                logger.debug('{} - {} has {} neighbors'.format(cur_ex.head_id, cur_ex.relation, len(gold_neighbor_ids)))
            for e_id in gold_neighbor_ids:
                if e_id == cur_ex.tail_id:
                    continue
                mask_indices.append(entity_dict.entity_to_idx(e_id))
            mask_indices = find_all_heads_for_tail(cur_ex.head_id, cur_ex.tail_id, all_triplet_dict, mask_indices)
            mask_indices = torch.LongTensor(mask_indices).to(batch_score.device)
            batch_score[idx].index_fill_(0, mask_indices, -1)
        # rank scores
        batch_sorted_score, batch_sorted_indices = torch.sort(batch_score, dim=-1, descending=True)
        target_rank = torch.nonzero(batch_sorted_indices.eq(batch_target).long(), as_tuple=False)
        assert target_rank.size(0) == batch_score.size(0)
        # calculate metrics
        for idx in range(batch_score.size(0)):
            idx_rank = target_rank[idx].tolist()
            assert idx_rank[0] == idx
            cur_rank = idx_rank[1]
            cur_rank += 1
            mean_rank += cur_rank
            mrr += 1.0 / cur_rank
            hit1 += 1 if cur_rank <= 1 else 0
            hit3 += 1 if cur_rank <= 3 else 0
            hit10 += 1 if cur_rank <= 10 else 0
            hit50 += 1 if cur_rank <= 50 else 0
            ranks.append(cur_rank)

        topk_scores.extend(batch_sorted_score[:, :k].tolist())
        topk_indices.extend(batch_sorted_indices[:, :k].tolist())

    metrics = {'mean_rank': mean_rank, 'mrr': mrr, 'hit@1': hit1, 'hit@3': hit3, 'hit@10': hit10, 'hit@50': hit50}
    metrics = {k: round(v / total, 4) for k, v in metrics.items()}
    assert len(topk_scores) == total
    return topk_scores, topk_indices, metrics, ranks


def predict_by_split():
    assert os.path.exists(args.valid_path)
    assert os.path.exists(args.train_path)
    # load the pre-trained model
    predictor = BertPredictor()
    predictor.load(ckt_path=args.eval_model_path)
    # embedding tail entities set t
    entity_tensor = predictor.predict_by_entities(entity_dict.entity_exs)
    # (h,t,?) and (?,r,t)
    forward_metrics = eval_single_direction(predictor,
                                            entity_tensor=entity_tensor,
                                            eval_forward=True)
    backward_metrics = eval_single_direction(predictor,
                                             entity_tensor=entity_tensor,
                                             eval_forward=False)
    # the avarage of head entity prediction and tail entity prediction
    metrics = {k: round((forward_metrics[k] + backward_metrics[k]) / 2, 4) for k in forward_metrics}
    logger.info('Averaged metrics: {}'.format(metrics))
    # save prediction results
    prefix, basename = os.path.dirname(args.eval_model_path), os.path.basename(args.eval_model_path)
    split = os.path.basename(args.valid_path)
    with open('{}/task_hrt_{}_{}.json'.format(prefix, split, basename), 'w', encoding='utf-8') as writer:
        writer.write('forward metrics: {}\n'.format(json.dumps(forward_metrics)))
        writer.write('backward metrics: {}\n'.format(json.dumps(backward_metrics)))
        writer.write('average metrics: {}\n'.format(json.dumps(metrics)))


def eval_single_direction(predictor: BertPredictor,
                          entity_tensor: torch.tensor,
                          eval_forward=True,
                          batch_size=64) -> dict:
    start_time = time()
    examples = load_data(args.valid_path, add_forward_triplet=eval_forward, add_backward_triplet=not eval_forward)
    # embedding (h,r) and (h,r,tail-anchors)
    hr_tensor, _, related_hr_tensor = predictor.predict_by_examples(examples)
    hr_tensor = hr_tensor.to(entity_tensor.device)
    # target entity
    target = [entity_dict.entity_to_idx(ex.tail_id) for ex in examples]
    logger.info('predict tensor done, compute metrics...')
    # compute metrics
    topk_scores, topk_indices, metrics, ranks = compute_metrics(related_hr_tensor=related_hr_tensor,
                                                                hr_tensor=hr_tensor,
                                                                entities_tensor=entity_tensor,
                                                                target=target, examples=examples,
                                                                batch_size=batch_size)
    eval_dir = 'forward' if eval_forward else 'backward'
    logger.info('{} metrics: {}'.format(eval_dir, json.dumps(metrics)))

    pred_infos = []
    for idx, ex in enumerate(examples):
        cur_topk_scores = topk_scores[idx]
        cur_topk_indices = topk_indices[idx]
        pred_idx = cur_topk_indices[0]
        cur_score_info = {entity_dict.get_entity_by_idx(topk_idx).entity: round(topk_score, 3)
                          for topk_score, topk_idx in zip(cur_topk_scores, cur_topk_indices)}

        pred_info = PredInfo(head=ex.head, relation=ex.relation,
                             tail=ex.tail, pred_tail=entity_dict.get_entity_by_idx(pred_idx).entity,
                             pred_score=round(cur_topk_scores[0], 4),
                             topk_score_info=json.dumps(cur_score_info),
                             rank=ranks[idx],
                             correct=pred_idx == target[idx])
        pred_infos.append(pred_info)

    prefix, basename = os.path.dirname(args.eval_model_path), os.path.basename(args.eval_model_path)
    split = os.path.basename(args.valid_path)
    with open('{}/task_hrt_{}_{}_{}.json'.format(prefix, split, eval_dir, basename), 'w', encoding='utf-8') as writer:
        writer.write(json.dumps([asdict(info) for info in pred_infos], ensure_ascii=False, indent=4))

    logger.info('Evaluation takes {} seconds'.format(round(time() - start_time, 3)))
    return metrics


if __name__ == '__main__':
    predict_by_split()



# ========================================
# MAIN FUNCTION (TESTING)
# ========================================
def main():
    ngpus_per_node = torch.cuda.device_count()
    cudnn.benchmark = True
    logger.info("Use {} gpus for evaluating".format(ngpus_per_node))
    logger.info('Args={}'.format(json.dumps(args.__dict__, ensure_ascii=False, indent=4)))
    
    predict_by_split()

if __name__ == '__main__':
    main()
