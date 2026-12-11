# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import pdb
import os
# Must be set before the first CUDA allocation. Mixed precision keeps fp32 weights,
# grads and AdamW state on every GPU (~21 GB more than pure bf16 for this 1.5B model),
# so memory is tight; expandable segments reduce allocator fragmentation. Does not
# change numerics. On this cluster it only takes effect in single-process runs: with
# 2 processes (DDP/FSDP) PyTorch prints "expandable_segments not supported on this
# platform" and ignores it (harmless).
# Measured on H200 (2026-09-25): DDP and 1-GPU still OOM at 50 examples/GPU; DDP fits
# at 40/GPU; FSDP fits at 50/GPU.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import hashlib
from collections import Counter
import time
import sys
import torch
import torch.nn.functional as F
import logging
import time
import pickle
import json
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from datetime import timedelta

from src.options import Options
from src import data, slurm, dist_utils, utils, inf_retriever, finetuning_data, inbatch
import src.index
import src.data
import src.normalize_text
import src.inf_retriever

import wandb
from tqdm import tqdm

# add accelerator
from accelerate import Accelerator, InitProcessGroupKwargs, DistributedDataParallelKwargs
from accelerate.utils import LoggerType, DistributedType


os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = logging.getLogger(__name__)



##########
# For indexing the passages
##########

def embed_queries(per_gpu_batch_size, queries, model, tokenizer, device):
    model.eval()
    embeddings, batch_question = [], []
    
    
    with torch.no_grad():

        for k, q in enumerate(queries):
            # Format with instruction for INF-Retriever
           # q_with_instruction = get_detailed_instruct(task, q)
            batch_question.append(q)

            if len(batch_question) == per_gpu_batch_size or k == len(queries) - 1:

                encoded_batch = tokenizer.batch_encode_plus(
                    batch_question,
                    return_tensors="pt",
                    max_length=8192,
                    padding=True,
                    truncation=True,
                )
                encoded_batch = {k: v.to(device) for k, v in encoded_batch.items()}
                
                output = model(**encoded_batch)
                    
                embeddings.append(output.cpu())

                batch_question = []

    embeddings = torch.cat(embeddings, dim=0)
    print(f"Questions embeddings shape: {embeddings.size()}")

    return embeddings.numpy()


def index_encoded_data(index, embedding_files, indexing_batch_size):
    allids = []
    allembeddings = np.array([])
    for i, file_path in enumerate(embedding_files):
        print(f"Loading file {file_path}", flush=True)
        with open(file_path, "rb") as fin:
            ids, embeddings = pickle.load(fin)

        allembeddings = np.vstack((allembeddings, embeddings)) if allembeddings.size else embeddings
        allids.extend(ids)
        while allembeddings.shape[0] > indexing_batch_size:
            allembeddings, allids = add_embeddings(index, allembeddings, allids, indexing_batch_size)

    while allembeddings.shape[0] > 0:
        allembeddings, allids = add_embeddings(index, allembeddings, allids, indexing_batch_size)

    print("Data indexing completed.")


def add_embeddings(index, embeddings, ids, indexing_batch_size):
    end_idx = min(indexing_batch_size, embeddings.shape[0])
    ids_toadd = ids[:end_idx]
    embeddings_toadd = embeddings[:end_idx]
    ids = ids[end_idx:]
    embeddings = embeddings[end_idx:]
    index.index_data(ids_toadd, embeddings_toadd)
    return embeddings, ids



def add_passages(data, passages, top_passages_and_scores):
    # add passages to original data
    merged_data = []
    assert len(data) == len(top_passages_and_scores)
    for i, d in enumerate(data):
        results_and_scores = top_passages_and_scores[i]
        docs = [passages[doc_id] for doc_id in results_and_scores[0]]
        scores = [str(score) for score in results_and_scores[1]]
        ctxs_num = len(docs)
        d["ctxs"] = [
            {
                "id": results_and_scores[0][c],
                "title": docs[c]["title"],
                "text": docs[c]["text"],
                "score": scores[c],
            }
            for c in range(ctxs_num)
        ]


def load_data(data_path):
    if data_path.endswith(".json"):
        with open(data_path, "r") as fin:
            data = json.load(fin)
    elif data_path.endswith(".jsonl"):
        data = []
        with open(data_path, "r") as fin:
            for k, example in enumerate(fin):
                example = json.loads(example)
                data.append(example)
    return data


def train_drop_last():
    """drop_last for the TRAINING loaders: True only when more than one process trains (2026-12-11, user decision).

    With several GPUs every rank must run the same number of steps (FSDP collectives), so incomplete batches are
    dropped. On a single GPU there is nothing to keep in lockstep, so the incomplete batches are kept: with
    gold-count grouping (multi) each group's remainder becomes one smaller batch, instead of being dropped every
    epoch (at a per-GPU batch of 100 AmbigQA's 98 five-gold training questions would otherwise never be trained).
    Steps per epoch therefore change on 1 GPU (AmbigQA, batch 100: multi 37 -> 41, single 39 -> 40).
    Reads WORLD_SIZE from the launcher: prepare_data runs before the Accelerator initialises torch.distributed, so
    dist_utils.get_world_size() is still 1 here. Eval loaders never drop (drop_last=False below)."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def prepare_data(opt, tokenizer):
    if opt.training_mode == 'standard_org_q':
        collator = finetuning_data.CollatorMulti(tokenizer, passage_maxlength=opt.chunk_length)
    elif opt.training_mode == 'multi':
        collator = finetuning_data.CollatorDocEncMultiQuery(tokenizer, passage_maxlength=opt.chunk_length)
    else:
        raise NotImplementedError
    
    logger.info("Loading training data from %s", opt.train_data)
    print(opt.sample_length, flush=True)
    
    if opt.sample_length:
        print("Sampling document lengths: %s", ' '.join(str(x) for x in opt.doc_lengths), flush=True)
        train_dataset = finetuning_data.SampleDataset(
            datapaths=opt.train_data,
            training_mode=opt.training_mode,
            negative_ctxs=opt.negative_ctxs,
            negative_hard_ratio=opt.negative_hard_ratio,
            negative_hard_min_idx=opt.negative_hard_min_idx,

            normalize=opt.eval_normalize_text,
            global_rank=dist_utils.get_rank(),
            world_size=dist_utils.get_world_size(),
            maxload=opt.maxload,
            training=True,
            tokenizer=tokenizer,
            doc_lengths=opt.doc_lengths
        )
        eval_dataset = finetuning_data.SampleDataset(
            datapaths=opt.eval_data,
            normalize=opt.eval_normalize_text,
            training_mode=opt.training_mode,
            global_rank=dist_utils.get_rank(),
            world_size=dist_utils.get_world_size(),
            maxload=opt.maxload,
            training=False,
            tokenizer=tokenizer,
            doc_lengths=opt.doc_lengths
        )
    else:
        print("sample didn't work", flush=True)
        train_dataset = finetuning_data.Dataset(
            datapaths=opt.train_data,
            training_mode=opt.training_mode,
            negative_ctxs=opt.negative_ctxs,
            negative_hard_ratio=opt.negative_hard_ratio,
            negative_hard_min_idx=opt.negative_hard_min_idx,

            normalize=opt.eval_normalize_text,
            global_rank=dist_utils.get_rank(),
            world_size=dist_utils.get_world_size(),
            maxload=opt.maxload,
            training=True,
        )
        eval_dataset = finetuning_data.Dataset(
            datapaths=opt.eval_data,
            normalize=opt.eval_normalize_text,
            training_mode=opt.training_mode,
            global_rank=dist_utils.get_rank(),
            world_size=dist_utils.get_world_size(),
            maxload=opt.maxload,
            training=False,
        )
    
    
    if opt.training_mode == 'multi' and hasattr(train_dataset, 'gold_counts') and train_dataset.gold_counts:
        train_batch_sampler = finetuning_data.GoldLengthGroupedBatchSampler(
            train_dataset.gold_counts, opt.per_gpu_batch_size, drop_last=train_drop_last(), shuffle=True,
            seed=opt.seed,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            collate_fn=collator,
        )
    else:
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=opt.per_gpu_batch_size,
            drop_last=train_drop_last(),
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            collate_fn=collator,
        )

    logger.warning(f"[train_loader] WORLD_SIZE={os.environ.get('WORLD_SIZE', '1')} drop_last={train_drop_last()} "
                   f"per_gpu_batch_size={opt.per_gpu_batch_size} batches per epoch on this process={len(train_dataloader)}")
    eval_collator = finetuning_data.CollatorDocEncMultiQuery(tokenizer, passage_maxlength=opt.chunk_length) if opt.training_mode == 'multi' else collator
    if opt.training_mode == 'multi' and hasattr(eval_dataset, 'gold_counts') and eval_dataset.gold_counts:
        eval_batch_sampler = finetuning_data.GoldLengthGroupedBatchSampler(
            eval_dataset.gold_counts, opt.per_gpu_eval_batch_size, drop_last=False, shuffle=False,
        )
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_sampler=eval_batch_sampler,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            collate_fn=eval_collator,
        )
    else:
        eval_sampler = SequentialSampler(eval_dataset)
        eval_dataloader = DataLoader(
            eval_dataset,
            sampler=eval_sampler,
            batch_size=opt.per_gpu_eval_batch_size,
            drop_last=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            collate_fn=eval_collator,
        )

    return train_dataloader, eval_dataloader

##########
##########


def evaluate_recall(opt, model, tokenizer, device):
    import glob
    model.eval()
    index = src.index.Indexer(1536, 0, 8)

    # index all passages
    input_paths = glob.glob("/scratch/cluster/hungting/models/Contriever/contriever_msmarcos/wikipedia_embeddings/*")
    input_paths = sorted(input_paths)
    embeddings_dir = os.path.dirname(input_paths[0])
    index_path = os.path.join(embeddings_dir, "index.faiss")
    
    print(f"Indexing passages from files {input_paths}")
    start_time_indexing = time.time()
    index_encoded_data(index, input_paths, 1000000)
    print(f"Indexing time: {time.time()-start_time_indexing:.1f} s.")

    # load passages
    passages = src.data.load_passages('/scratch/cluster/hungting/projects/ODQA/DPR/downloads/data/wikipedia_split/psgs_w100.tsv')
    passage_id_map = {x["id"]: x for x in passages}

    
    data = load_data('/scratch/cluster/hungting/projects/diverse_response/data/qampari_data/nqformat_data/qampari_dev.json')

    queries = [ex["question"] for ex in data]
    questions_embedding = embed_queries(64, queries, model, tokenizer, device)

    # get top k results
    start_time_retrieval = time.time()
    top_ids_and_scores = index.search_knn(questions_embedding, 5)
    print(f"Search time: {time.time()-start_time_retrieval:.1f} s.")

    add_passages(data, passage_id_map, top_ids_and_scores)
    
    precision_score, mrecall_score, recall_score = eval_retrieve_docs(
        data,
        '../../data/qampari_data/dev_data.jsonl',
        has_gold_id=False,
        topk=5
    )
    return precision_score, mrecall_score, recall_score

##########
# Utils functions for evaluating the outputs
##########


import json
from sklearn.metrics import precision_score, recall_score, f1_score
import regex
import string
from tqdm import tqdm
import unicodedata

def score_recall(preds):
    # average 
    recalls = []
    for inst in preds:
        recalls.append(sum([any(preds_per_perspective) for preds_per_perspective in inst])/len(inst))

    return sum(recalls) / float(len(recalls))

def score_mrecall(preds):
    # average 
    mrecalls = []
    topk = len(preds[0][0])
    for inst in preds:  # compute mrecall for each instance
        if len(inst) > topk:
            mrecalls.append(int(sum([any(preds_per_perspective) for preds_per_perspective in inst])>=topk))
        else:
            mrecalls.append(int(all([any(preds_per_perspective) for preds_per_perspective in inst])))

    return sum(mrecalls) / float(len(mrecalls))

def score_precision(preds, topk):
    # average 
    precisions = []
    for inst in preds:
        assert len(inst[0]) >= topk, len(inst[0])
        # if len(inst[0]) < topk:
        #     topk = len(inst[0])
        num_perspective_containing_docs = 0
        for j in range(topk):
            contain_any_perspective = False
            for p in inst:
                if p[j]:
                    contain_any_perspective = True
                    break
            if contain_any_perspective:
                num_perspective_containing_docs += 1

        precisions.append(num_perspective_containing_docs / topk)

    return sum(precisions) / float(len(precisions))

def _normalize(text):
    return unicodedata.normalize('NFD', text)

def normalize_answer(s):
    def remove_articles(text):
        return regex.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def has_answer(answers, text, tokenizer) -> bool:
    """Check if a document contains an answer string."""
    text = _normalize(text)
    text = tokenizer.tokenize(text, uncased=True)

    for answer in answers:
        answer = _normalize(answer)
        answer = tokenizer.tokenize(answer, uncased=True)
        for i in range(0, len(text) - len(answer) + 1):
            if answer == text[i: i + len(answer)]:
                return True
    return False


class SimpleTokenizer(object):
    ALPHA_NUM = r'[\p{L}\p{N}\p{M}]+'
    NON_WS = r'[^\p{Z}\p{C}]'

    def __init__(self):
        """
        Args:
            annotators: None or empty set (only tokenizes).
        """
        self._regexp = regex.compile(
            '(%s)|(%s)' % (self.ALPHA_NUM, self.NON_WS),
            flags=regex.IGNORECASE + regex.UNICODE + regex.MULTILINE
        )

    def tokenize(self, text, uncased=False):
        matches = [m for m in self._regexp.finditer(text)]
        if uncased:
            tokens = [m.group().lower() for m in matches]
        else:
            tokens = [m.group() for m in matches]
        return tokens

def read_jsonl(file_path):
    import json
    with open(file_path, 'r') as file:
        return [json.loads(line) for line in file]


##########
##########

##########
# for evaluating the outputs
##########

def eval_retrieve_docs(retrieved_docs, data_path, has_gold_id=False, topk=100):
    dataset = read_jsonl(data_path)
    tok = SimpleTokenizer()
    # retrieved_docs = read_jsonl(retrieved_docs_path)
    len_docs = []
    # precisions = []
    preds = []
    
    for gold_inst, docs in tqdm(zip(dataset, retrieved_docs)):
        pred_inst = []
        # valid_answers = process_reference(gold_inst)
        # print(valid_answers)
        
        # for ans in valid_answers:
        if has_gold_id:
            gold_indices = [doc['id'] for doc in gold_inst['positive_ctxs']]
            for gold_index in gold_indices:
                pred_inst.append([])
                len_docs.append(len(docs['ctxs']))
                for doc in docs['ctxs'][:topk]:
                    # print(gold_index, doc['id'])
                    pred = gold_index == doc['id']
                    pred_inst[-1].append(pred)
        else:
            for answer in gold_inst['answer_list']:
                pred_inst.append([])
                len_docs.append(len(docs['ctxs']))
                for doc in docs['ctxs'][:topk]:
                    pred = has_answer(answer['aliases'], doc['text'], tok)
                    pred_inst[-1].append(pred)
        preds.append(pred_inst)    
        # precisions.append(sum([any(doc[pred_str]) for doc in docs[:topk]]) / topk)
        
    mrecall_score = score_mrecall(preds)
    recall_score = score_recall(preds)
    precision_score = score_precision(preds, topk)
    print(f'Precision: {100*precision_score:.2f}')
    print(f'Recall: {100*recall_score:.2f}')
    print(f'MRecall: {100*mrecall_score:.2f}')
    print('Average number of retrieved documents:', sum(len_docs) / len(len_docs)) 
    return precision_score, mrecall_score, recall_score

##########
##########


@torch.no_grad()
def evaluate(opt, state_dict, eval_loader, accelerator, step, device):
    if opt.training_mode == 'standard_org_q':
        if getattr(opt, "freeze_doc_encoder", False):
            model = inbatch.EmbeddingModelFrozenDocEncSingleQuery(opt, None, None)
        else:
            model = inbatch.EmbeddingModelDocEncNoProjSingleQuery(opt, None, None)
    elif opt.training_mode == 'multi':
        if getattr(opt, "freeze_doc_encoder", False):
            model = inbatch.EmbeddingModelFrozenDocEnc(opt, None, None)
        else:
            model = inbatch.EmbeddingModelDocEncNoProj(opt, None, None)
    else:
        raise NotImplementedError
    inbatch.load_model_state(model, state_dict)  # strict, except a frozen doc-encoder copy may be absent
    model.eval()
    model = model.to(device)
    print('finish getting model')

    is_multi = opt.training_mode == 'multi'
    total_correct = 0
    total_mrr = 0.0
    total_queries = 0

    # Multi-embedding diagnostics
    multi_step_correct = {}   # step_j -> total correct across all batches
    multi_step_count = {}     # step_j -> number of queries with more than j golds (the ones that have a step j)
    multi_step_total = 0
    # Gold coverage of the k free-running embeddings (2026-10-13): share of a query's golds that
    # are the top-1 (cover1) / in the top 5 (cover5) of at least one embedding, over the in-batch pool.
    total_cover1 = 0.0
    total_cover5 = 0.0
    total_all_cover5 = 0
    total_pairwise_sim = 0.0
    total_pairwise_count = 0
    total_same_top1 = 0       # queries where all k embeddings retrieve the same top-1 doc
    total_top1_agree_frac = 0.0  # sum of (mode_count / k) per query
    # Query/gold geometry (inbatch.geometry_stats): name -> [sum, count] over eval examples
    geom = {}
    def _add_geom(stats):
        for name, (v, c) in stats.items():
            acc_ = geom.setdefault(name, [0.0, 0])
            acc_[0] += v; acc_[1] += c

    for i, batch in tqdm(enumerate(eval_loader)):
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

        all_tokens = torch.cat([batch["g_tokens"], batch["n_tokens"]], dim=0)  # (2 * batch_size, seq_len)
        all_mask = torch.cat([batch["g_mask"], batch["n_mask"]], dim=0)  # (2 * batch_size, seq_len)

        q_out = model.encoder(input_ids=batch["q_tokens"], attention_mask=batch["q_mask"], position_ids=batch["q_position_ids"])
        q_emb = model.last_token_pool(q_out.last_hidden_state, batch["q_mask"])
        if opt.norm_query:
            q_emb = torch.nn.functional.normalize(q_emb, dim=-1)

        g_emb, n_emb = model.encode_documents(input_document_ids=all_tokens, attention_mask_document=all_mask)  # (batch_size, embedding_dim)
        if opt.norm_doc:
            g_emb = torch.nn.functional.normalize(g_emb, dim=-1)
            n_emb = torch.nn.functional.normalize(n_emb, dim=-1)

        bsz = q_emb.size(0)
        all_docs = torch.cat([g_emb, n_emb], dim=0)
        scores = torch.einsum("id, jd->ij", q_emb, all_docs)

        if is_multi:
            nqe = g_emb.size(0) // bsz
            for qi in range(bsz):
                pos_start = qi * nqe
                pos_end = pos_start + nqe
                pos_indices = set(range(pos_start, pos_end))
                sorted_indices = scores[qi].argsort(descending=True)
                total_correct += int(sorted_indices[0].item() in pos_indices)
                for rank, idx in enumerate(sorted_indices):
                    if idx.item() in pos_indices:
                        total_mrr += 1.0 / (rank + 1)
                        break
                total_queries += 1

            # --- Multi-embedding diagnostics ---
            # Autoregressively generate k embeddings (no teacher forcing)
            multi_embs = model.generate(
                batch["q_tokens"], batch["q_mask"], batch["q_position_ids"],
                max_new_tokens=nqe,
            )  # (bsz, nqe, hidden_dim)
            if opt.norm_query:
                multi_embs = F.normalize(multi_embs, dim=-1)
            _add_geom(inbatch.geometry_stats(multi_embs, g_emb.reshape(bsz, nqe, -1), n_emb))

            # Pairwise cosine similarity within each query's k embeddings
            if nqe > 1:
                emb_norm = F.normalize(multi_embs.float(), dim=-1)  # (bsz, nqe, d)
                sim_mat = torch.bmm(emb_norm, emb_norm.transpose(1, 2))  # (bsz, nqe, nqe)
                eye_mask = torch.eye(nqe, dtype=torch.bool, device=sim_mat.device).unsqueeze(0)
                total_pairwise_sim += sim_mat.masked_fill(eye_mask, 0.0).sum().item()
                total_pairwise_count += bsz * nqe * (nqe - 1)

            # Per-step accuracy: for step j, is top-1 retrieved doc any gold of that query?
            all_top1 = torch.zeros(bsz, nqe, dtype=torch.long, device=batch["q_tokens"].device)
            hit1 = torch.zeros(bsz, nqe, dtype=torch.bool, device=batch["q_tokens"].device)  # [qi, gold]
            hit5 = torch.zeros(bsz, nqe, dtype=torch.bool, device=batch["q_tokens"].device)
            for step_j in range(nqe):
                if step_j not in multi_step_correct:
                    multi_step_correct[step_j] = 0
                    multi_step_count[step_j] = 0
                multi_step_count[step_j] += bsz
                step_emb = multi_embs[:, step_j, :]  # (bsz, d)
                step_scores = torch.einsum("id,jd->ij", step_emb, all_docs)  # (bsz, total_docs)
                top1 = step_scores.argmax(dim=-1)  # (bsz,)
                top5 = step_scores.topk(min(5, step_scores.size(1)), dim=-1).indices  # (bsz, 5)
                all_top1[:, step_j] = top1
                for qi in range(bsz):
                    pos_start = qi * nqe
                    pos_end = pos_start + nqe
                    multi_step_correct[step_j] += int(top1[qi].item() in range(pos_start, pos_end))
                    if pos_start <= top1[qi].item() < pos_end:
                        hit1[qi, top1[qi].item() - pos_start] = True
                    in5 = top5[qi][(top5[qi] >= pos_start) & (top5[qi] < pos_end)] - pos_start
                    hit5[qi, in5] = True
            total_cover1 += hit1.float().mean(dim=1).sum().item()
            total_cover5 += hit5.float().mean(dim=1).sum().item()
            total_all_cover5 += hit5.all(dim=1).sum().item()

            # Mode collapse check: all k embeddings retrieve the same top-1 document
            same_top1 = (all_top1 == all_top1[:, :1]).all(dim=-1)  # (bsz,)
            total_same_top1 += same_top1.sum().item()

            # Repeat rate: (k - num_unique) / (k - 1) per query
            # 0% = all k predictions distinct, 100% = all k predictions identical
            if nqe <= 1:
                raise ValueError(f"repeat rate requires nqe > 1, got nqe={nqe}")
            for qi in range(bsz):
                num_unique = all_top1[qi].unique().numel()
                total_top1_agree_frac += (nqe - num_unique) / (nqe - 1)

            multi_step_total += bsz

        else:
            # one gold per example in single-query eval, so only alignment (cosine to that gold) and gold_neg_cos
            _add_geom(inbatch.geometry_stats(q_emb.unsqueeze(1), g_emb, n_emb))
            labels = torch.arange(0, bsz, device=q_emb.device, dtype=torch.long)
            argmax_idx = torch.argmax(scores, dim=1)
            total_correct += (argmax_idx == labels).sum().item()
            sorted_indices = torch.argsort(scores, dim=1, descending=True)
            for qi in range(bsz):
                rank = (sorted_indices[qi] == labels[qi]).nonzero(as_tuple=True)[0]
                total_mrr += 1.0 / (rank[0].item() + 1) if rank.numel() > 0 else 0.0
            total_queries += bsz

    acc = 100 * total_correct / max(total_queries, 1)
    mrr = total_mrr / max(total_queries, 1)

    message = [f"eval acc: {acc:.2f}%", f"eval mrr: {mrr:.3f}"]
    log_dict = {"eval_acc": acc, "eval_mrr": mrr}

    if is_multi and multi_step_total > 0:
        if total_pairwise_count > 0:
            avg_pairwise_sim = total_pairwise_sim / total_pairwise_count
            log_dict["eval_pairwise_cos_sim"] = avg_pairwise_sim
            message.append(f"pairwise_cos_sim: {avg_pairwise_sim:.4f}")

        same_top1_pct = 100.0 * total_same_top1 / multi_step_total
        log_dict["eval_same_top1_pct"] = same_top1_pct
        message.append(f"same_top1_pct: {same_top1_pct:.1f}%")

        repeat_pct = 100.0 * total_top1_agree_frac / multi_step_total
        log_dict["eval_repeat_pct"] = repeat_pct
        message.append(f"repeat_pct: {repeat_pct:.1f}%")

        # Divided by the queries that have a step j (more than j golds); before 2026-10-13 this divided
        # by all queries, which made accuracy appear to fall after j = 4 (the smallest gold count).
        for j in sorted(multi_step_correct):
            step_acc = 100.0 * multi_step_correct[j] / multi_step_count[j]
            log_dict[f"eval_step_{j}_acc"] = step_acc
            message.append(f"step_{j}_acc: {step_acc:.2f}%")

        cover1 = 100.0 * total_cover1 / multi_step_total
        cover5 = 100.0 * total_cover5 / multi_step_total
        all_cover5 = 100.0 * total_all_cover5 / multi_step_total
        log_dict.update({"eval_cover1": cover1, "eval_cover5": cover5, "eval_all_cover5": all_cover5})
        message += [f"cover1: {cover1:.2f}%", f"cover5: {cover5:.2f}%", f"all_cover5: {all_cover5:.2f}%"]

    for name in sorted(geom):
        v = geom[name][0] / max(geom[name][1], 1)
        log_dict[f"eval_{name}"] = v
        if not name.startswith("step_"):
            message.append(f"{name}: {v:.4f}")

    logger.info(" | ".join(message))
    accelerator.log(log_dict, step=step)

    # evaluate() instantiates a full fresh model every call (line ~483);
    # explicit cleanup reduces GPU memory fragmentation risk from repeated
    # create/destroy cycles over a long run (precautionary -- the more
    # likely root cause of the training crashes was disk quota exhaustion
    # during checkpoint saves, not this, but this is cheap and safe either way).
    del model
    torch.cuda.empty_cache()

    return acc, mrr, log_dict


# GRAD_DIAG_STEPS=N (environment, default 0 = off): for the first N steps, every rank logs one
# "[graddiag]" JSON line before and after optimizer.step(): its local trainable tensors, how many
# have a gradient, the local and global gradient L2 norm, the loss, and how many local trainable
# tensors have optimizer state. Used to check that every rank trains its share of the weights under
# FSDP (frozen doc-encoder classes, 2026-10-09) and to compare backends step by step.
GRAD_DIAG_STEPS = int(os.environ.get("GRAD_DIAG_STEPS", "0"))


def _grad_diag(accelerator, model, optimizer, step, loss, phase):
    import json
    import torch.distributed as dist
    trainable = [p for p in model.parameters() if p.requires_grad and p.numel() > 0]
    with_grad = [p for p in trainable if p.grad is not None]
    local_sq = torch.zeros((), device=accelerator.device, dtype=torch.float64)
    for p in with_grad:
        local_sq += p.grad.detach().double().pow(2).sum()
    global_sq = local_sq.clone()
    sharded = accelerator.distributed_type == DistributedType.FSDP
    if sharded and dist.is_initialized():
        dist.all_reduce(global_sq)  # FSDP: each rank holds a disjoint shard of the gradient
    with_state = sum(1 for p in trainable if len(optimizer.state.get(p, {})) > 0) if hasattr(optimizer, "state") else -1
    rec = {"rank": accelerator.process_index, "step": step, "phase": phase,
           "backend": str(accelerator.distributed_type), "loss": float(loss.detach()),
           "trainable_tensors": len(trainable), "trainable_numel": sum(p.numel() for p in trainable),
           "with_grad": len(with_grad), "local_grad_norm": float(local_sq.sqrt()),
           "global_grad_norm": float(global_sq.sqrt()), "with_opt_state": with_state}
    print("[graddiag] " + json.dumps(rec), flush=True)


def build_accelerator(opt, log_with="wandb", ignored_modules=None):
    """The training Accelerator (also used by tests/test_scheduler_stepping.py).

    mixed_precision="bf16": bf16 autocast compute over the fp32 weights cast in main().
    step_scheduler_with_optimizer=False: step the LR scheduler exactly once per
    training step. accelerate's default steps it num_processes times per call,
    which on 2 GPUs halved warmup and hit lr=0 at total_steps/2.
    gradient_as_bucket_view=True (DDP only): gradients live directly in DDP's
    all-reduce buckets instead of a second fp32 copy (~7 GB saved). Same math.
    FSDP: an explicit MixedPrecision policy keeps bf16 parameters and buffers for the
    forward/backward but reduce-scatters gradients in fp32. accelerate's default for
    mixed_precision="bf16" also reduces in bf16, unlike DDP and 1-GPU, which reduce the
    fp32 gradients (code audit 2026-09-28, L12). The other FSDP settings still come from
    the accelerate config (the plugin reads them from the launcher's environment).
    ignored_modules (FSDP only): modules kept out of FSDP, i.e. replicated on every rank and
    never sharded. Used for the frozen doc-encoder copy (see finetuning()).
    """
    fsdp_plugin = None
    if os.environ.get("ACCELERATE_USE_FSDP", "false") == "true":
        from accelerate import FullyShardedDataParallelPlugin
        from torch.distributed.fsdp import MixedPrecision
        kw = {"ignored_modules": ignored_modules} if ignored_modules else {}
        fsdp_plugin = FullyShardedDataParallelPlugin(mixed_precision_policy=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16), **kw)
    return Accelerator(
        gradient_accumulation_steps=opt.accumulation_steps,
        mixed_precision="bf16",
        step_scheduler_with_optimizer=False,
        fsdp_plugin=fsdp_plugin,
        log_with=log_with,
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(seconds=3000)),
            DistributedDataParallelKwargs(gradient_as_bucket_view=True),
        ],
    )


def finetuning(opt, model, optimizer, scheduler, tokenizer, step):
    run_stats = utils.WeightedAvgStats()

    # prepare data
    train_dataloader, eval_loader = prepare_data(opt, tokenizer)    
    
    epoch = 1
    model.train()
    #########
    # accelerate: multi-gpu training
    #########
    # Frozen doc-encoder copy (EmbeddingModelFrozenDocEnc*): kept out of FSDP. The model is one FSDP
    # unit (accelerate config), so the copy used to be flattened together with the trainable encoder
    # and split in half across the 2 ranks; being the second, equal-sized half, it made up nearly all
    # of rank 1's shard, so rank 1 owned no trainable weights and got no gradients (2026-09-25). As an
    # ignored module it is replicated on each rank in bf16 (it is never updated; under bf16 autocast
    # the compute is the same), and FSDP shards only the trainable encoder, exactly as for the
    # joint-doc-encoder runs.
    frozen_doc = getattr(model, "doc_encoder", None)
    accelerator = build_accelerator(opt, ignored_modules=[frozen_doc] if frozen_doc is not None else None)
    device = accelerator.device
    if frozen_doc is not None:
        frozen_doc.to(device=device, dtype=torch.bfloat16)
    
    wandb_config = {
        "tags": ['finetuning', opt.training_mode],
        "name": opt.run_name
    }
    accelerator.init_trackers(project_name="amer", config=opt, init_kwargs={"wandb": {**wandb_config, "settings": {"init_timeout": 300}}})
    accelerator.log({"startup_check": 1}, step=0)
    
    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, scheduler
    )

    # Precision guard: training must be mixed precision (fp32 trainable weights)
    # on every backend. Fails fast if a config/backend ever changes that silently.
    trainable_dtypes = Counter(str(p.dtype) for p in model.parameters() if p.requires_grad)
    frozen_dtypes = Counter(str(p.dtype) for p in model.parameters() if not p.requires_grad)
    logger.warning(
        f"[setup] rank={accelerator.process_index} distributed_type={accelerator.distributed_type} "
        f"num_processes={accelerator.num_processes} mixed_precision={accelerator.mixed_precision} "
        f"trainable_param_dtypes={dict(trainable_dtypes)} frozen_param_dtypes={dict(frozen_dtypes)}"
    )
    if accelerator.distributed_type == DistributedType.FSDP:
        fp = accelerator.state.fsdp_plugin
        mp = fp.mixed_precision_policy
        logger.warning(f"[setup] FSDP mixed precision policy: {mp}; version={fp.fsdp_version} "
                       f"sharding={fp.sharding_strategy} wrap={fp.auto_wrap_policy} state_dict={fp.state_dict_type} "
                       f"use_orig_params={fp.use_orig_params} sync_module_states={fp.sync_module_states} "
                       f"cpu_ram_efficient_loading={fp.cpu_ram_efficient_loading}")
        if getattr(mp, "reduce_dtype", None) != torch.float32:
            raise RuntimeError(f"FSDP must reduce gradients in fp32 (see build_accelerator); got {mp}")
    if set(trainable_dtypes) != {"torch.float32"}:
        raise RuntimeError(
            f"Expected fp32 trainable weights (mixed precision), got {dict(trainable_dtypes)}"
        )

    # Phase C knob: decoupled L2-SP. Reference = the weights at step 0, captured after
    # prepare() so they have the same (possibly FSDP-sharded) layout as the live params.
    l2sp = getattr(opt, "l2sp_decay", 0.0)
    if l2sp > 0:
        l2sp_params = [p for p in model.parameters() if p.requires_grad]
        l2sp_ref = [p.detach().clone() for p in l2sp_params]
        logger.warning(f"[knobs] l2sp_decay={l2sp} over {sum(p.numel() for p in l2sp_params)} local weights")

    # get the state dict of the main model
    state_dict=accelerator.get_state_dict(model)

    # --no_save_optimizer: checkpoints keep weights/opt/scheduler but not the AdamW state.
    ckpt_optimizer = None if getattr(opt, "no_save_optimizer", False) else optimizer

    # Zero-shot ("untrained") baseline: eval the freshly-loaded model before any
    # optimizer step, and save it as a real checkpoint (step-0) so it can be
    # reloaded later (e.g. for corpus embedding generation) for comparison.
    # The save respects --not_save (a fp32 checkpoint is ~7 GB).
    if accelerator.is_main_process:
        evaluate(opt, state_dict, eval_loader, accelerator, step, device)
        if not opt.not_save:
            utils.save_state_dict(
                state_dict,
                ckpt_optimizer,
                scheduler,
                step,
                opt,
                opt.output_dir + opt.run_name,
                f"step-{step}",
            )

    # Best eval MRR over the whole run (it used to reset every epoch, so
    # best_model meant "best since the start of the current epoch").
    best_eval_metric = 0
    while step < opt.total_steps:
        logger.info(f"Start epoch {epoch}, number of batches: {len(train_dataloader)}")
        for i, batch in enumerate(train_dataloader):
            step += 1
            if i == 0:
                # Data-order fingerprint: differs between ranks (disjoint batches),
                # identical across reruns with the same seed.
                fp = hashlib.sha1(batch["q_tokens"].cpu().numpy().tobytes()).hexdigest()[:12]
                logger.warning(
                    f"[data] rank={accelerator.process_index} epoch={epoch} first_batch "
                    f"size={batch['q_tokens'].shape[0]} q_tokens_sha1={fp}"
                )
            if step % 50 == 0:
                print(f"==> at global step {step}", flush=True)
            with accelerator.accumulate(model):
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor) and key not in ['g_tokens', 'g_mask', 'n_tokens', 'n_mask']:
                        batch[key] = value.to(device)
                        
                # batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

                _sampling_rate = 1.0 if opt.full_sampling else min(1.0, step / (opt.sampling_saturate_frac * opt.total_steps))
                # --doc_grad_until N: after step N the documents are encoded without gradient (E3).
                _doc_grad = opt.doc_grad_until <= 0 or step <= opt.doc_grad_until
                train_loss, iter_stats = model(**batch, stats_prefix="train", sampling_rate=_sampling_rate, doc_grad=_doc_grad)
                accelerator.backward(train_loss)
                if opt.optim == "sam" or opt.optim == "asam":
                    optimizer.first_step(zero_grad=True)
                    sam_loss, _ = model(**batch, stats_prefix="train/sam_opt", sampling_rate=_sampling_rate, doc_grad=_doc_grad)
                    # sam_loss.backward()
                    accelerator.backward(sam_loss)
                    optimizer.second_step(zero_grad=True)
                else:
                    cur_lr = scheduler.get_last_lr()[0]
                    if step <= GRAD_DIAG_STEPS:
                        _grad_diag(accelerator, model, optimizer, step, train_loss, "pre_step")
                    optimizer.step()
                    if step <= GRAD_DIAG_STEPS:
                        _grad_diag(accelerator, model, optimizer, step, train_loss, "post_step")
                    if l2sp > 0:
                        with torch.no_grad():
                            for p, p0 in zip(l2sp_params, l2sp_ref):
                                p.sub_((p - p0) * (cur_lr * l2sp))
                scheduler.step()

                if step == 1:
                    # AdamW state is created on the first step; it must be fp32 too.
                    state_dtypes = Counter(
                        str(v.dtype)
                        for s in optimizer.state.values()
                        for k, v in s.items()
                        if torch.is_tensor(v) and k != "step"
                    )
                    logger.warning(f"[setup] rank={accelerator.process_index} optimizer_state_dtypes={dict(state_dtypes)}")
                    if not state_dtypes:
                        # No trainable parameter on this rank got a gradient, so this
                        # rank updated nothing. Seen with the frozen-doc-encoder class
                        # under FSDP (2026-09-25); train that class on 1 GPU.
                        raise RuntimeError(
                            f"rank {accelerator.process_index} has no optimizer state after the "
                            f"first step: none of its trainable parameters received a gradient"
                        )
                    if set(state_dtypes) != {"torch.float32"}:
                        raise RuntimeError(f"Expected fp32 optimizer state, got {dict(state_dtypes)}")
                optimizer.zero_grad()

                run_stats.update(iter_stats)

                if step % (opt.log_freq * opt.accumulation_steps) == 0:
                    avg = run_stats.average_stats
                    log = f"{step} / {opt.total_steps}"
                    for k, v in sorted(avg.items()):
                        log += f" | {k}: {v:.3f}"

                    log += f" | lr: {scheduler.get_last_lr()[0]:0.3g}"
                    # Decimal GB (1e9 bytes); this was mislabelled "GiB" before. H200 = 150 GB.
                    log += f" | Memory: {torch.cuda.max_memory_allocated()//1e9} GB"
                    log += f" | MemReserved: {torch.cuda.max_memory_reserved()//1e9} GB"

                    logger.info(log)
                    wandb_stats = {k: float(v) for k, v in avg.items()}
                    accelerator.log(wandb_stats, step=step)
                    run_stats.reset()

                if step % (opt.eval_freq * opt.accumulation_steps) == 0:
                    state_dict=accelerator.get_state_dict(model)
                    if accelerator.is_main_process:
                        _, mrr, eval_log = evaluate(opt, state_dict, eval_loader, accelerator, step, device)
                        # --select_metric: the score best_model is gated on. 'mrr' (default) is output 0's
                        # in-batch MRR; for multi runs 'cover5' scores all k embeddings (2026-10-13).
                        select_metric = getattr(opt, "select_metric", "mrr")
                        if select_metric != "mrr" and f"eval_{select_metric}" not in eval_log:
                            raise ValueError(f"--select_metric {select_metric} is not logged for this run")
                        score = mrr if select_metric == "mrr" else eval_log[f"eval_{select_metric}"]
                        if opt.eval_recall:
                            precision_score, mrecall_score, recall_score = evaluate_recall(opt, model, tokenizer, device)
                            accelerator.log({"precision": precision_score, "mrecall": mrecall_score, "recall": recall_score}, step=step)    
                        
                        if score > best_eval_metric:  # save only when gets better performance
                            print(select_metric, score, 'best eval metric', best_eval_metric)
                            best_eval_metric = score
                            if step % (opt.save_freq * opt.accumulation_steps) == 0 and dist_utils.get_rank() == 0:
                                if (not opt.not_save) and (not getattr(opt, "no_save_best_model", False)) and accelerator.is_main_process:
                                    utils.save_state_dict(
                                        state_dict,
                                        ckpt_optimizer,
                                        scheduler,
                                        step,
                                        opt,
                                        opt.output_dir + opt.run_name,
                                        f"best_model",
                                    )

                        # Opt-in, independent of the best-so-far gate above: save
                        # every eval checkpoint so the full trajectory can be
                        # evaluated later, not just whichever eval happened to be
                        # "best" (which resets every run -- see --save_every_eval
                        # help text).
                        should_save_step = opt.save_every_eval or (opt.save_at_steps and step in opt.save_at_steps)
                        if should_save_step and step % (opt.save_freq * opt.accumulation_steps) == 0 and dist_utils.get_rank() == 0:
                            if (not opt.not_save) and accelerator.is_main_process:
                                utils.save_state_dict(
                                    state_dict,
                                    ckpt_optimizer,
                                    scheduler,
                                    step,
                                    opt,
                                    opt.output_dir + opt.run_name,
                                    f"step-{step}",
                                )

                    model.train()

                if step >= (opt.total_steps * opt.accumulation_steps):
                    break
        epoch += 1

    # end training
    accelerator.end_training()



def main():
    # parse arguments 
    logger.info("Start")
    options = Options()
    opt = options.parse()

    # Seed every RNG identically on all ranks. Python `random` drives data
    # sampling (gold shuffles, negatives, the eval subset); it used to be
    # unseeded, so each rank drew different, non-reproducible samples.
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)

    # Flags that are parsed but have no effect in this script must not be set to anything else,
    # or a run would silently do something other than what its command line says (audit L5).
    if opt.continue_training:
        raise ValueError("--continue_training is not implemented in finetuning_multi.py (there is no resume code)")
    base_model = "infly/inf-retriever-v1-1.5b"
    if opt.model_path not in ("none", base_model):
        raise ValueError(f"--model_path {opt.model_path!r} is ignored: training always starts from {base_model}")
    if opt.retriever_model_id not in (options.parser.get_default("retriever_model_id"), base_model):
        raise ValueError(f"--retriever_model_id {opt.retriever_model_id!r} is ignored: the model is always {base_model}")

    # set up output directory; log every option and write it to the run's own directory
    # (output_dir is shared by all runs of a dataset, audit L11)
    os.makedirs(opt.output_dir, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:  # the process group does not exist yet
        options.print_options(opt, out_dir=opt.output_dir + opt.run_name)
    
    # set up logging
    utils.init_logger(opt)
    step = 0

    # load retriever
    # retriever, tokenizer, retriever_model_id = inf_retriever.load_retriever(opt.model_path, opt.pooling, opt.random_init)
    # opt.retriever_model_id = retriever_model_id
    opt.retriever_model_id = "infly/inf-retriever-v1-1.5b"
    
    # # load model to be finetuned
    # if opt.training_mode == 'standard_org_q':
    #     model = inbatch.InBatch(opt, retriever, tokenizer)
    # else:
    #     raise NotImplementedError

    if opt.training_mode == 'standard_org_q':
        if getattr(opt, "freeze_doc_encoder", False):
            model = inbatch.EmbeddingModelFrozenDocEncSingleQuery(opt, None, None)
        else:
            model = inbatch.EmbeddingModelDocEncNoProjSingleQuery(opt, None, None)
    elif opt.training_mode == 'multi':
        if getattr(opt, "freeze_doc_encoder", False):
            model = inbatch.EmbeddingModelFrozenDocEnc(opt, None, None)
        else:
            model = inbatch.EmbeddingModelDocEncNoProj(opt, None, None)
    else:
        raise NotImplementedError
    tokenizer = model.tokenizer

    # Mixed precision on every backend: fp32 master weights + fp32 AdamW state,
    # bf16 autocast compute (Accelerator(mixed_precision="bf16") below). The
    # model loads in bf16, so cast it here -- before the optimizer is built, so
    # the AdamW moments are created in fp32 too. bf16 -> fp32 is exact.
    # Without this cast, DDP/1-GPU silently trained in pure bf16 (most updates
    # rounded away) while FSDP upcast to fp32 -- see RECIPE_FALLBACK_bf16_ddp.md.
    model.to(torch.float32)
    if hasattr(model, "doc_encoder"):
        # The frozen doc-encoder copy is never updated, so bf16 is enough. Under FSDP it is an
        # ignored module (not sharded, see finetuning()), cast to bf16 and moved to the GPU there.
        model.doc_encoder.to(torch.bfloat16)

    # Phase C knobs: freeze parts of the trainable encoder (before the optimizer is built).
    if getattr(opt, "freeze_norms", False) or getattr(opt, "freeze_embeddings", False):
        n_frozen = 0
        for name, p in model.named_parameters():
            if name.startswith("doc_encoder."):
                continue
            is_norm = name.endswith("norm.weight") or "layernorm" in name
            is_emb = "embed_tokens" in name or name.startswith("embedding.")
            if (opt.freeze_norms and is_norm) or (opt.freeze_embeddings and is_emb):
                p.requires_grad_(False); n_frozen += p.numel()
        logger.warning(f"[knobs] freeze_norms={opt.freeze_norms} freeze_embeddings={opt.freeze_embeddings}: froze {n_frozen} weights")

    # set up optimizers
    optimizer, scheduler = utils.set_optim(opt, model)
    logger.info(utils.get_parameters(model))

    # take care of dropout
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = opt.dropout

    # Start Finetuning
    logger.info("Start training")
    finetuning(opt, model, optimizer, scheduler, tokenizer, step)

if __name__ == "__main__":
    main()
    # options = Options()
    # opt = options.parse()
    # dir_path = "/datastor1/hungting/models/diverse_response/checkpoint/org_random_steps20000_warmup500_lr0.00001_nhr0_nctxs2_bz16/checkpoint/step-20000"
    # model, tokenizer, retriever_model_id = contriever.load_retriever("facebook/contriever-msmarco")
    
    # checkpoint_path = os.path.join(dir_path, "checkpoint.pth")
    # checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # opt_checkpoint = checkpoint["opt"]
    # state_dict = checkpoint["model"]
    
    # model.load_state_dict(state_dict, strict=True)
    # # model, optimizer, scheduler, opt_checkpoint, step = utils.load(src.contriever.Contriever, dir_path, opt, reset_params=False)
    # evaluate_recall(opt, model.cuda(), tokenizer)
