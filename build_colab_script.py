import os
import re

files_to_merge = [
    'metric.py',
    'utils.py',
    'triplet.py',
    'dict_hub.py',
    'triplet_mask.py',
    'doc.py',
    'models.py',
    'trainer.py',
]

local_modules = ['config', 'metric', 'utils', 'triplet', 'dict_hub', 'triplet_mask', 'doc', 'models', 'trainer', 'logger_config']

def is_local_import(line):
    line = line.strip()
    if line.startswith('import ') or line.startswith('from '):
        for mod in local_modules:
            if line.startswith(f'import {mod}') or line.startswith(f'from {mod}'):
                return True
    return False

out_lines = []

# Add the header and mock args
header = """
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

"""
out_lines.append(header)

for fname in files_to_merge:
    with open(fname, 'r', encoding='utf-8') as f:
        out_lines.append(f'# {"="*40}\n# File: {fname}\n# {"="*40}\n')
        for line in f:
            if not is_local_import(line):
                out_lines.append(line)
        out_lines.append('\n\n')

footer = """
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
"""
out_lines.append(footer)

with open('colab_train_full.py', 'w', encoding='utf-8') as f:
    f.writelines(out_lines)

print("Generated colab_train_full.py successfully!")
