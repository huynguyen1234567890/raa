from abc import ABC
from copy import deepcopy

import torch
import torch.nn as nn

from dataclasses import dataclass
from transformers import AutoModel, AutoConfig

from triplet_mask import construct_mask, construct_pre_batch_mask, construct_global_mask_indices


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
        self.pre_batch_valid_count = 0
        self.pre_batch_exs = [None for _ in range(num_pre_batch_vectors)]

        self.pre_batch_hard = getattr(args, 'pre_batch_hard', False)
        self.pre_batch_top_k = getattr(args, 'pre_batch_top_k', 30)
        self.pre_batch_skip_top = getattr(args, 'pre_batch_skip_top', 0)
        self.pre_batch_sample_k = getattr(args, 'pre_batch_sample_k', 8)
        self.exclude_hop_n = getattr(args, 'exclude_hop_n', 2)
        self.hop_max_nodes = getattr(args, 'hop_max_nodes', 100000)

        self.use_global_hard = getattr(args, 'use_global_hard', False)
        self.global_hard_k = getattr(args, 'global_hard_k', 8)
        self.global_hard_top_k = getattr(args, 'global_hard_top_k', 30)
        self.global_hard_skip_top = getattr(args, 'global_hard_skip_top', 0)
        self.global_hard_weight = getattr(args, 'global_hard_weight', 0.5)
        self.global_hard_encode_live = getattr(args, 'global_hard_encode_live', False)
        self.global_mine_chunk_size = getattr(args, 'global_mine_chunk_size', 0)
        self.register_buffer("entity_emb_cache", None, persistent=False)
        self.entity_token_cache = None

        self.hr_bert = AutoModel.from_pretrained(args.pretrained_model)
        self.tail_bert = deepcopy(self.hr_bert)

    def set_entity_emb_cache(self, emb_cache: torch.Tensor):
        self.entity_emb_cache = emb_cache

    def set_entity_token_cache(self, token_cache: dict):
        self.entity_token_cache = token_cache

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
            hr_logits = hr_vector.mm(tail_vector.t())   #cái này là nhân điểm tương đồng
            if self.training:
                hr_logits -= torch.zeros(hr_logits.size()).fill_diagonal_(self.add_margin).to(hr_logits.device) #cái này là trừ đi cho phần tử trên đường chéo chính
                hr_logits *= self.log_inv_t.exp() #cái này là nhân với nghịch đảo của nhiệt độ
            triplet_mask = batch_dict.get('triplet_mask', None)
            if triplet_mask is not None:
                hr_logits.masked_fill_(~triplet_mask, -1e4)
            hr_logits = self._append_extra_negatives(hr_logits, hr_vector, tail_vector, output_dict, batch_dict)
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

            hr_logits = self._append_extra_negatives(hr_logits, hr_vector, tail_vector, output_dict, batch_dict)

            return {'related_logits': None,
                    'related_labels': None,
                    'hr_labels': hr_labels,
                    'hr_logits': hr_logits}

    def _append_extra_negatives(self, hr_logits: torch.Tensor,
                                hr_vector: torch.Tensor,
                                tail_vector: torch.Tensor,
                                output_dict: dict,
                                batch_dict: dict) -> torch.Tensor:
        """Append self-negative, pre-batch hard negatives, and global hard negatives to the back of hr_logits."""
        if not self.training:
            return hr_logits

        if self.args.use_self_negative:
            head_vector = output_dict['head_vector']
            self_neg_logits = torch.sum(hr_vector * head_vector, dim=1) * self.log_inv_t.exp()
            self_negative_mask = batch_dict['self_negative_mask']
            self_neg_logits.masked_fill_(~self_negative_mask, -1e4)
            hr_logits = torch.cat([hr_logits, self_neg_logits.unsqueeze(1).to(hr_logits.dtype)], dim=-1)

        if self.pre_batch > 0:
            pre_batch_logits = self._compute_pre_batch_logits(hr_vector, tail_vector, batch_dict, hr_logits.dtype)
            if pre_batch_logits.size(1) > 0:
                hr_logits = torch.cat([hr_logits, pre_batch_logits], dim=-1)

        if self.use_global_hard and self.entity_emb_cache is not None:
            global_hard_logits = self._compute_global_hard_logits(hr_vector, batch_dict, hr_logits.dtype)
            if global_hard_logits.size(1) > 0:
                hr_logits = torch.cat([hr_logits, global_hard_logits], dim=-1)

        return hr_logits

    def _sample_hard_from_scores(self, scores: torch.Tensor,
                                 top_k: int,
                                 skip_top: int,
                                 sample_k: int):
        """Given masked similarity scores [B, M], take top_k, skip top `skip_top`, and randomly sample `sample_k`."""
        batch_size, num_candidates = scores.size()
        if num_candidates == 0:
            return scores, scores.new_empty((batch_size, 0), dtype=torch.long)

        eff_top_k = min(top_k, num_candidates) if top_k > 0 else num_candidates
        eff_skip = min(max(0, skip_top), max(0, eff_top_k - 1))

        top_vals, top_idx = torch.topk(scores, k=eff_top_k, dim=-1)
        pool_vals = top_vals[:, eff_skip:]
        pool_idx = top_idx[:, eff_skip:]
        pool_size = pool_vals.size(1)

        if 0 < sample_k < pool_size:
            # Sample uniformly without replacement per row, prioritizing unmasked (> -1e3) candidates
            noise = torch.rand((batch_size, pool_size), device=scores.device, dtype=torch.float32)
            noise = noise.masked_fill(pool_vals <= -1e3, -1.0)
            _, pick_pos = torch.topk(noise, k=sample_k, dim=-1)
            sampled_vals = torch.gather(pool_vals, 1, pick_pos)
            sampled_idx = torch.gather(pool_idx, 1, pick_pos)
            return sampled_vals, sampled_idx

        return pool_vals, pool_idx

    def _compute_pre_batch_logits(self, hr_vector: torch.tensor,
                                  tail_vector: torch.tensor,
                                  batch_dict: dict,
                                  target_dtype: torch.dtype = torch.float32) -> torch.tensor:
        cur_bs = tail_vector.size(0)
        batch_exs = batch_dict['batch_data']
        cap = len(self.pre_batch_exs)

        if self.pre_batch_valid_count > 0:
            valid_vecs = self.pre_batch_vectors[:self.pre_batch_valid_count]
            valid_exs = self.pre_batch_exs[:self.pre_batch_valid_count]
            raw_scores = hr_vector.mm(valid_vecs.clone().to(device=hr_vector.device, dtype=hr_vector.dtype).t())

            if self.pre_batch_hard:
                pre_mask = construct_pre_batch_mask(
                    batch_exs, valid_exs, exclude_hop_n=self.exclude_hop_n, max_nodes=self.hop_max_nodes
                ).to(hr_vector.device)
                raw_scores.masked_fill_(~pre_mask, -1e4)
                selected_scores, _ = self._sample_hard_from_scores(
                    raw_scores,
                    top_k=self.pre_batch_top_k,
                    skip_top=self.pre_batch_skip_top,
                    sample_k=self.pre_batch_sample_k,
                )
            else:
                pre_mask = construct_mask(batch_exs, valid_exs).to(hr_vector.device)
                raw_scores.masked_fill_(~pre_mask, -1e4)
                selected_scores = raw_scores

            scaled_logits = selected_scores * self.log_inv_t.exp() * self.args.pre_batch_weight
            scaled_logits = scaled_logits.masked_fill(selected_scores <= -1e3, -1e4).to(target_dtype)
        else:
            scaled_logits = hr_vector.new_empty((hr_vector.size(0), 0), dtype=target_dtype)

        # Update ring buffer with current batch's tail vectors
        tail_detached = tail_vector.data.clone().to(self.pre_batch_vectors.dtype)
        if cur_bs >= cap:
            self.pre_batch_vectors.copy_(tail_detached[-cap:])
            self.pre_batch_exs = list(batch_exs[-cap:])
            self.offset = 0
            self.pre_batch_valid_count = cap
        else:
            first_part = min(cur_bs, cap - self.offset)
            self.pre_batch_vectors[self.offset:(self.offset + first_part)] = tail_detached[:first_part]
            self.pre_batch_exs[self.offset:(self.offset + first_part)] = batch_exs[:first_part]
            rem = cur_bs - first_part
            if rem > 0:
                self.pre_batch_vectors[:rem] = tail_detached[first_part:]
                self.pre_batch_exs[:rem] = batch_exs[first_part:]
            self.offset = (self.offset + cur_bs) % cap
            self.pre_batch_valid_count = min(cap, self.pre_batch_valid_count + cur_bs)

        return scaled_logits

    def _compute_global_hard_logits(self, hr_vector: torch.Tensor,
                                    batch_dict: dict,
                                    target_dtype: torch.dtype) -> torch.Tensor:
        batch_exs = batch_dict['batch_data']
        cache = self.entity_emb_cache
        num_entities = cache.size(0)

        if self.global_mine_chunk_size > 0 and self.global_mine_chunk_size < num_entities:
            score_chunks = []
            for start in range(0, num_entities, self.global_mine_chunk_size):
                end = min(start + self.global_mine_chunk_size, num_entities)
                chunk = cache[start:end].to(device=hr_vector.device, dtype=hr_vector.dtype)
                score_chunks.append(hr_vector.mm(chunk.t()))
            scores = torch.cat(score_chunks, dim=-1)
        else:
            scores = hr_vector.mm(cache.to(device=hr_vector.device, dtype=hr_vector.dtype).t())

        row_idx, col_idx = construct_global_mask_indices(
            batch_exs, exclude_hop_n=self.exclude_hop_n, max_nodes=self.hop_max_nodes
        )
        if row_idx.numel() > 0:
            scores[row_idx.to(scores.device), col_idx.to(scores.device)] = -1e4

        selected_scores, selected_indices = self._sample_hard_from_scores(
            scores,
            top_k=self.global_hard_top_k,
            skip_top=self.global_hard_skip_top,
            sample_k=self.global_hard_k,
        )

        if self.global_hard_encode_live and self.entity_token_cache is not None and selected_indices.size(1) > 0:
            flat_idx = selected_indices.reshape(-1).cpu()
            token_ids = self.entity_token_cache['token_ids'][flat_idx].to(hr_vector.device)
            mask = self.entity_token_cache['mask'][flat_idx].to(hr_vector.device)
            token_type_ids = self.entity_token_cache['token_type_ids'][flat_idx].to(hr_vector.device)
            with torch.no_grad():
                live_vecs = self._encode(self.tail_bert,
                                         token_ids=token_ids,
                                         mask=mask,
                                         token_type_ids=token_type_ids)
            live_vecs = live_vecs.view(hr_vector.size(0), selected_indices.size(1), -1).to(hr_vector.dtype)
            live_scores = torch.bmm(hr_vector.unsqueeze(1), live_vecs.transpose(1, 2)).squeeze(1)
            selected_scores = live_scores.masked_fill(selected_scores <= -1e3, -1e4)

        scaled_logits = selected_scores * self.log_inv_t.exp() * self.global_hard_weight
        return scaled_logits.masked_fill(selected_scores <= -1e3, -1e4).to(target_dtype)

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
