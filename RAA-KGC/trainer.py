import os
import glob
import json
import torch
import shutil
import warnings
from collections import OrderedDict

import torch.nn as nn
import torch.utils.data

from typing import Dict
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW

from doc import Dataset, Example, collate, collate_test, to_indices_and_mask
# from doc_norela import Dataset, collate, collate_test
from utils import AverageMeter, ProgressMeter
from utils import save_checkpoint, delete_old_ckt, report_num_trainable_parameters, move_to_cuda, get_model_obj
from metric import accuracy
from models import build_model, ModelOutput
from dict_hub import build_tokenizer, get_entity_dict, get_tokenizer
from logger_config import logger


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
        self.scaler = torch.cuda.amp.GradScaler() if self.args.use_amp else None
        self.best_metric = None
        self.start_epoch = 0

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

        self._maybe_resume_checkpoint()

    def _maybe_resume_checkpoint(self):
        ckt_path = getattr(self.args, 'resume_ckt_path', '')
        if not ckt_path and getattr(self.args, 'auto_resume', False):
            auto_last = os.path.join(self.args.model_dir, 'model_last.mdl')
            if os.path.exists(auto_last):
                ckt_path = auto_last
        if not ckt_path:
            return
        assert os.path.exists(ckt_path), 'Resume checkpoint not found: {}'.format(ckt_path)
        ckt_dict = torch.load(ckt_path, map_location='cpu')
        state_dict = ckt_dict.get('state_dict', ckt_dict)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith('module.'):
                k = k[len('module.'):]
            new_state_dict[k] = v
        self.model.load_state_dict(new_state_dict, strict=False)

        if getattr(self.args, 'resume_weights_only', False):
            logger.info('Resumed model weights only from {} (starting at epoch 0)'.format(ckt_path))
            return

        if 'epoch' in ckt_dict:
            self.start_epoch = int(ckt_dict['epoch']) + 1

        if ckt_dict.get('optimizer') is not None:
            self.optimizer.load_state_dict(ckt_dict['optimizer'])
        else:
            logger.warning('Old checkpoint {} has no optimizer state; AdamW momentum reinitialized.'.format(ckt_path))

        if ckt_dict.get('scheduler') is not None:
            self.scheduler.load_state_dict(ckt_dict['scheduler'])
        elif self.start_epoch > 0:
            steps_done = self.start_epoch * len(self.train_loader)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for _ in range(steps_done):
                    self.scheduler.step()
            logger.info('Old checkpoint has no scheduler state; fast-forwarded {} steps (lr={})'.format(
                steps_done, self.scheduler.get_last_lr()[0]))

        if self.scaler is not None and ckt_dict.get('scaler') is not None:
            self.scaler.load_state_dict(ckt_dict['scaler'])

        if ckt_dict.get('best_metric') is not None:
            self.best_metric = ckt_dict['best_metric']
        elif getattr(self.args, 'resume_best_acc1', -1.0) >= 0.0:
            self.best_metric = {'Acc@1': float(self.args.resume_best_acc1), 'Acc@3': 0.0, 'loss': 0.0}

        logger.info('Resumed full state from {} (next_epoch={}, best_metric={}, lr={})'.format(
            ckt_path, self.start_epoch, self.best_metric, self.scheduler.get_last_lr()[0]))

    @torch.no_grad()
    def _prepare_global_cache(self, epoch: int):
        if not getattr(self.args, 'use_global_hard', False):
            return
        start_epoch = getattr(self.args, 'global_hard_start_epoch', 1)
        if epoch < start_epoch:
            return

        model_obj = get_model_obj(self.model)
        refresh_epochs = getattr(self.args, 'global_hard_refresh_epochs', 0)
        is_first = (epoch == start_epoch)
        need_load_in_ram = (model_obj.entity_emb_cache is None)
        should_refresh = (epoch > start_epoch) and (refresh_epochs > 0) and ((epoch - start_epoch) % refresh_epochs == 0)
        if not (is_first or need_load_in_ram or should_refresh):
            return

        cache_path = getattr(self.args, 'global_cache_path', '')
        entity_dict = get_entity_dict()
        ent_examples = [Example(head_id='', relation='', tail_id=ex.entity_id) for ex in entity_dict.entity_exs]

        if (not should_refresh) and cache_path and os.path.exists(cache_path):
            logger.info('Loading global entity embedding cache from {}'.format(cache_path))
            emb_cache = torch.load(cache_path, map_location='cpu')
        else:
            logger.info('Computing global entity embedding cache at epoch {} for {} entities...'.format(
                epoch, len(ent_examples)))
            was_training = self.model.training
            self.model.eval()
            ent_dataset = Dataset(path='', examples=ent_examples, teset_set=True)
            ent_loader = torch.utils.data.DataLoader(
                ent_dataset,
                batch_size=getattr(self.args, 'global_eval_batch_size', 128),
                collate_fn=collate_test,
                shuffle=False,
                num_workers=0,
            )
            ent_vecs = []
            for batch_dict in ent_loader:
                batch_dict['only_ent_embedding'] = True
                if torch.cuda.is_available():
                    batch_dict = move_to_cuda(batch_dict)
                outputs = self.model(**batch_dict)
                ent_vecs.append(outputs['ent_vectors'].cpu())
            emb_cache = torch.cat(ent_vecs, dim=0)
            if getattr(self.args, 'global_cache_fp16', False):
                emb_cache = emb_cache.half()
            if cache_path:
                cache_dir = os.path.dirname(cache_path)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                torch.save(emb_cache, cache_path)
                logger.info('Saved global entity embedding cache to {}'.format(cache_path))
            if was_training:
                self.model.train()

        if getattr(self.args, 'global_cache_fp16', False):
            emb_cache = emb_cache.half()
        target_device = torch.device('cpu') if getattr(self.args, 'global_cache_on_cpu', False) else next(model_obj.parameters()).device
        model_obj.set_entity_emb_cache(emb_cache.to(target_device))

        if getattr(self.args, 'global_hard_encode_live', False) and model_obj.entity_token_cache is None:
            logger.info('Preparing tokenized entity cache for live global hard encoding...')
            ent_dataset = Dataset(path='', examples=ent_examples, teset_set=True)
            all_items = [ent_dataset[i] for i in range(len(ent_dataset))]
            pad_id = get_tokenizer().pad_token_id
            tail_token_ids, tail_mask = to_indices_and_mask(
                [torch.LongTensor(ex['tail_token_ids']) for ex in all_items],
                pad_token_id=pad_id,
            )
            tail_token_type_ids = to_indices_and_mask(
                [torch.LongTensor(ex['tail_token_type_ids']) for ex in all_items],
                need_mask=False,
            )
            model_obj.set_entity_token_cache({
                'token_ids': tail_token_ids,
                'mask': tail_mask,
                'token_type_ids': tail_token_type_ids,
            })

    def train_loop(self):
        if self.args.use_amp and self.scaler is None:
            self.scaler = torch.cuda.amp.GradScaler()

        if self.start_epoch >= self.args.epochs:
            logger.info('Training already completed (start_epoch={} >= epochs={})'.format(
                self.start_epoch, self.args.epochs))
            return

        epochs_per_run = getattr(self.args, 'epochs_per_run', 0)
        end_epoch = min(self.args.epochs, self.start_epoch + epochs_per_run) if epochs_per_run > 0 else self.args.epochs
        logger.info('Running epochs [{}, {}) out of total {} epochs'.format(
            self.start_epoch, end_epoch, self.args.epochs))

        for epoch in range(self.start_epoch, end_epoch):
            self._prepare_global_cache(epoch)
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
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'scaler': self.scaler.state_dict() if hasattr(self, 'scaler') and self.scaler is not None else None,
            'best_metric': self.best_metric,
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

            related_loss_weight = getattr(self.args, 'related_loss_weight', 0.2)
            loss = related_loss_weight * related_loss + 1 * hr_loss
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
