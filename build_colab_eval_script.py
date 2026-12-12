import os

files_to_merge = [
    'metric.py',
    'utils.py',
    'triplet.py',
    'dict_hub.py',
    'triplet_mask.py',
    'doc.py',
    'models.py',
    'predict.py',
    'rerank.py',
    'evaluate.py'
]

local_modules = ['config', 'metric', 'utils', 'triplet', 'dict_hub', 'triplet_mask', 'doc', 'models', 'trainer', 'logger_config', 'predict', 'rerank', 'evaluate']

def is_local_import(line):
    line = line.strip()
    if line.startswith('import ') or line.startswith('from '):
        for mod in local_modules:
            if line.startswith(f'import {mod}') or line.startswith(f'from {mod}'):
                return True
    return False

out_lines = []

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
"""
out_lines.append(footer)

with open('colab_eval_full.py', 'w', encoding='utf-8') as f:
    f.writelines(out_lines)

print("Generated colab_eval_full.py successfully!")
