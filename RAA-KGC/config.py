import os
import random
import torch
import argparse
import warnings

import torch.backends.cudnn as cudnn

parser = argparse.ArgumentParser(description='SimKGC arguments')
parser.add_argument('--pretrained-model', default='bert-base-uncased', type=str, metavar='N',
                    help='path to pretrained model')
parser.add_argument('--task', default='wn18rr', type=str, metavar='N',
                    help='dataset name')
parser.add_argument('--train-path', default='data/WN18RR/train.txt.json', type=str, metavar='N',
                    help='path to training data')
parser.add_argument('--valid-path', default='data/WN18RR/valid.txt.json', type=str, metavar='N',
                    help='path to valid data')
parser.add_argument('--model-dir', default='data/WN18RR/checkpoint/', type=str, metavar='N',
                    help='path to model dir')
parser.add_argument('--warmup', default=400, type=int, metavar='N',
                    help='warmup steps')
parser.add_argument('--max-to-keep', default=4, type=int, metavar='N',
                    help='max number of checkpoints to keep')
parser.add_argument('--grad-clip', default=10.0, type=float, metavar='N',
                    help='gradient clipping')
parser.add_argument('--pooling', default='mean', type=str, metavar='N',
                    help='bert pooling')
parser.add_argument('--dropout', default=0.1, type=float, metavar='N',
                    help='dropout on final linear layer')
parser.add_argument('--use-amp', action='store_true',
                    help='Use amp if available')
parser.add_argument('--t', default=0.05, type=float,
                    help='temperature parameter')
parser.add_argument('--use-link-graph', action='store_true',
                    help='use neighbors from link graph as context')
parser.add_argument('--eval-every-n-step', default=10000, type=int,
                    help='evaluate every n steps')
parser.add_argument('--pre-batch', default=0, type=int,
                    help='number of pre-batch used for negatives')
parser.add_argument('--pre-batch-weight', default=0.5, type=float,
                    help='the weight for logits from pre-batch negatives')
parser.add_argument('--pre-batch-hard', default=False, action='store_true',
                    help='mine top hard negatives from pre-batch queue instead of using all')
parser.add_argument('--pre-batch-top-k', default=30, type=int,
                    help='top-k candidate pool size in pre-batch hard mining')
parser.add_argument('--pre-batch-skip-top', default=0, type=int,
                    help='skip top-s highest scoring pre-batch candidates to avoid false negatives')
parser.add_argument('--pre-batch-sample-k', default=8, type=int,
                    help='number of hard negatives randomly sampled from pre-batch top pool (<=0 uses all in pool)')
parser.add_argument('--exclude-hop-n', default=2, type=int,
                    help='exclude entities within n-hop (1-hop, 2-hop, ...) of head when mining hard negatives (0 to disable)')
parser.add_argument('--hop-max-nodes', default=100000, type=int,
                    help='max nodes limit for BFS n-hop neighbor lookup in link graph')
parser.add_argument('--use-global-hard', default=False, action='store_true',
                    help='append global hard negatives mined across all entities to the back of hr_logits')
parser.add_argument('--global-hard-k', default=8, type=int,
                    help='number of global hard negatives randomly sampled from top pool per query')
parser.add_argument('--global-hard-top-k', default=30, type=int,
                    help='top-k candidate pool size per query for global hard negative mining')
parser.add_argument('--global-hard-skip-top', default=0, type=int,
                    help='skip top-s global candidates to avoid hidden false negatives')
parser.add_argument('--global-hard-weight', default=0.5, type=float,
                    help='weight multiplier for global hard negative logits')
parser.add_argument('--global-hard-start-epoch', default=1, type=int,
                    help='epoch to start mining/using global hard negatives (0 uses initial model)')
parser.add_argument('--global-hard-refresh-epochs', default=0, type=int,
                    help='re-compute global entity embedding cache every N epochs (0 computes only once)')
parser.add_argument('--global-hard-encode-live', default=False, action='store_true',
                    help='re-encode selected global hard entities with live tail_bert under no_grad instead of using cached vectors')
parser.add_argument('--global-cache-path', default='', type=str,
                    help='optional path to save/load precomputed global entity embedding cache (.pt)')
parser.add_argument('--global-cache-fp16', default=False, action='store_true',
                    help='store global entity embedding cache in float16 to reduce memory')
parser.add_argument('--global-cache-on-cpu', default=False, action='store_true',
                    help='keep global entity embedding cache on CPU instead of GPU')
parser.add_argument('--global-mine-chunk-size', default=0, type=int,
                    help='chunk size along entities when scoring global embeddings (0 scores all at once)')
parser.add_argument('--global-eval-batch-size', default=128, type=int,
                    help='batch size used when computing global entity embedding cache')
parser.add_argument('--related-loss-weight', default=0.2, type=float,
                    help='weight for relation-aware anchor loss')
parser.add_argument('--resume-ckt-path', default='', type=str,
                    help='optional checkpoint path to resume training from')
parser.add_argument('--auto-resume', default=False, action='store_true',
                    help='automatically resume from <model_dir>/model_last.mdl if it exists')
parser.add_argument('--epochs-per-run', default=0, type=int,
                    help='max number of epochs to run in this session (0 runs all remaining epochs up to --epochs)')
parser.add_argument('--resume-weights-only', default=False, action='store_true',
                    help='only load model weights when resuming (reset epoch, optimizer, scheduler, best_metric)')
parser.add_argument('--resume-best-acc1', default=-1.0, type=float,
                    help='optional Acc@1 override when resuming from an old checkpoint without best_metric (<0 disables)')
parser.add_argument('--additive-margin', default=0.02, type=float, metavar='N',
                    help='additive margin for InfoNCE loss function')
parser.add_argument('--finetune-t', action='store_true',
                    help='make temperature as a trainable parameter or not')
parser.add_argument('--max-num-tokens', default=50, type=int,
                    help='maximum number of tokens')


parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers')
parser.add_argument('--epochs', default=20, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=32, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr', '--learning-rate', default=5e-5, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--lr-scheduler', default='linear', type=str,
                    help='Lr scheduler to use')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=20, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')

# only used for evaluation
parser.add_argument('--is-test', default=False, action='store_true',
                    help='is in test mode or not')
parser.add_argument('--use-self-negative', default=True, action='store_true',
                    help='use head entity as negative')
parser.add_argument('--rerank-n-hop', default=2, type=int,
                    help='use n-hops node for re-ranking entities, only used during evaluation')
parser.add_argument('--neighbor-weight', default=0.02, type=float,
                    help='weight for re-ranking entities')
parser.add_argument('--eval-model-path', default='data/WN18RR/checkpoint/model_best.mdl', type=str, metavar='N',
                    help='path to model, only used for evaluation')

args = parser.parse_args()

assert not args.train_path or os.path.exists(args.train_path)
assert args.pooling in ['cls', 'mean', 'max']
assert args.task.lower() in ['wn18rr', 'fb15k237', 'wiki5m_ind', 'wiki5m_trans']
assert args.lr_scheduler in ['linear', 'cosine']

if args.model_dir:
    os.makedirs(args.model_dir, exist_ok=True)
else:
    assert os.path.exists(args.eval_model_path), 'One of args.model_dir and args.eval_model_path should be valid path'
    args.model_dir = os.path.dirname(args.eval_model_path)

if args.seed is not None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cudnn.deterministic = True

try:
    if args.use_amp:
        import torch.cuda.amp
except Exception:
    args.use_amp = False
    warnings.warn('AMP training is not available, set use_amp=False')

if not torch.cuda.is_available():
    args.use_amp = False
    args.print_freq = 1
    warnings.warn('GPU is not available, set use_amp=False and print_freq=1')
