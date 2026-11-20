# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# inf_retriever.py
import os
import torch
import transformers
from training.inf_retriever.src import inbatch
import numpy as np


def load_hf(object_class, model_name, trust_remote_code=False):
    try:
        obj = object_class.from_pretrained(model_name, local_files_only=True, trust_remote_code=trust_remote_code)
    except:
        obj = object_class.from_pretrained(model_name, local_files_only=False, trust_remote_code=trust_remote_code)
    return obj


def load_retriever(model_path, pooling="last_token", random_init=False):
    # Check if model exists locally
    path = os.path.join(model_path, "checkpoint.pth")
    if os.path.exists(path):
        pretrained_dict = torch.load(path, map_location="cpu", weights_only=False)
        opt = pretrained_dict["opt"]
        if hasattr(opt, "retriever_model_id"):
            retriever_model_id = opt.retriever_model_id
        else:
            # Default to INF-Retriever model
            retriever_model_id = "infly/inf-retriever-v1-1.5b"
            
        # --retriever (finetuning_multi_nemo.py, session N 2026-11-12); older checkpoints have none = inf-retriever
        retriever_kind = getattr(opt, "retriever", "inf")
        if retriever_kind == "nemotron":
            from training.inf_retriever.src import nemotron
            tokenizer = nemotron.load_tokenizer()
        else:
            tokenizer = load_hf(transformers.AutoTokenizer, retriever_model_id, trust_remote_code=True)
            cfg = load_hf(transformers.AutoConfig, retriever_model_id, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            cfg.pad_token_id = tokenizer.pad_token_id
            tokenizer.padding_side = "right"

        if hasattr(opt, "run_name"):
            if hasattr(opt, "training_mode"):
                print(f"Training mode: {opt.training_mode}")
                freeze_doc_encoder = getattr(opt, "freeze_doc_encoder", False)
                if opt.training_mode == 'standard_org_q':
                    model_class = (
                        inbatch.EmbeddingModelFrozenDocEncSingleQuery
                        if freeze_doc_encoder
                        else inbatch.EmbeddingModelDocEncNoProjSingleQuery
                    )
                    if getattr(opt, "io_proj", False):  # output layer, single query (Session F P3-single, 2026-10-27)
                        from training.inf_retriever.src import inbatch_proj
                        model_class = inbatch_proj.EmbeddingModelFrozenDocEncSingleQueryProj
                elif opt.training_mode == 'multi':
                    model_class = (
                        inbatch.EmbeddingModelFrozenDocEnc
                        if freeze_doc_encoder
                        else inbatch.EmbeddingModelDocEncNoProj
                    )
                    if getattr(opt, "io_proj", False):  # learned input/output layers (finetuning_multi_proj.py)
                        from training.inf_retriever.src import inbatch_proj
                        model_class = (
                            inbatch_proj.EmbeddingModelFrozenDocEncProj
                            if freeze_doc_encoder
                            else inbatch_proj.EmbeddingModelDocEncProj
                        )
            else:
                raise NotImplementedError("training_mode not specified")
        else:
            raise NotImplementedError("run_name not specified")

        if retriever_kind == "nemotron":
            model_class = nemotron.nemotron_class(model_class)
        elif retriever_kind == "qwen3":  # Qwen3-Embedding-0.6B (session N, 2026-11-15): inf path, own model id
            from training.inf_retriever.src import qwen3emb
            model_class = qwen3emb.qwen3_class(model_class)
        print(f"Using model class: {model_class}, retriever_model_id: {retriever_model_id}")
        pretrained_dict = pretrained_dict["model"]
        lora = None
        if getattr(opt, "use_lora", False):  # plain model + peft-free LoRA linears (no peft at retrieval)
            pretrained_dict, lora = split_lora_state_dict(pretrained_dict, opt)
            opt.use_lora = False

        model = model_class(opt, None, None)
        print(f"Using model = {model_class}", flush=True)
        # strict, except that frozen-doc-encoder checkpoints omit the frozen copy (rebuilt from the base model)
        inbatch.load_model_state(model, pretrained_dict)
        if lora:
            apply_lora_modules(model, lora, opt)
        model.eval()
        print('Finished loading model')
        if opt.training_mode == 'standard_org_q':
            retriever = model.encoder
            if hasattr(model, 'doc_encoder'):
                # Expose the frozen document encoder on the returned query-encoder
                # object, so document-embedding callers (e.g. gen_embed_new.py) can
                # find it via hasattr(retriever, 'doc_encoder') even though the
                # query-encoder object itself is what's returned here.
                retriever.doc_encoder = model.doc_encoder
            if hasattr(model, 'out_proj'):
                # P3-single (io_proj, output layer only): the encoder's forward hook calls model.out_proj. Register it
                # on the returned encoder too, so the caller's .cuda()/.half() move it with the encoder.
                retriever.query_out_proj = model.out_proj
        else:
            retriever = model
        retriever._is_multi_query = (opt.training_mode != 'standard_org_q')
        # Training options, so callers can check that inference matches training (code audit
        # 2026-09-28, C4: chunk_length and eval_normalize_text used to be ignored at inference).
        retriever._train_opt = opt
        # --force_causal (query encoder only): multi-query generate() reads it from the model; the
        # single-query path calls the bare encoder, so retrieval_inf.embed_queries_single reads this.
        retriever._force_causal = getattr(opt, "force_causal", False)
        # retriever_kind "nemotron": retrieval_inf.py formats queries as 'query: <q>' and mean-pools (single query);
        # "qwen3": queries 'Instruct: <task>\nQuery:<q>' (no space), bf16
        retriever._retriever = retriever_kind


    else:
        raise NotImplementedError("model_path not specified. If you are loading a pretrained model, do not use this function.")

    return retriever, tokenizer, retriever_model_id



class _LoRALinear(torch.nn.Module):
    """peft-free LoRA linear for inference: base(x) + B(A(x)) * lora_alpha / lora_r, delta kept unmerged (merging it into
    bf16 base weights rounds most of it away)."""

    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base = base
        self.lora_A = torch.nn.Linear(a.shape[1], a.shape[0], bias=False)
        self.lora_B = torch.nn.Linear(b.shape[1], b.shape[0], bias=False)
        with torch.no_grad():
            self.lora_A.weight.copy_(a)
            self.lora_B.weight.copy_(b)
        self.scale = scale

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def split_lora_state_dict(state, opt):
    """A --use_lora checkpoint (peft, session N 2026-11-19) as (plain state dict, {module path: (A, B)}), so retrieval
    needs no peft (the nli env has none): '<m>.base_model.model.<path>.base_layer.weight' -> '<m>.<path>.weight'."""
    plain, lora = {}, {}
    for k, v in state.items():
        if ".lora_A.default.weight" in k:
            pre = k.split(".lora_A.")[0]
            lora[pre.replace(".base_model.model.", ".")] = (v, state[pre + ".lora_B.default.weight"])
        elif ".lora_B." not in k:
            plain[k.replace(".base_layer.", ".").replace(".base_model.model.", ".")] = v
    return plain, lora


def apply_lora_modules(model, lora, opt):
    scale = opt.lora_alpha / opt.lora_r
    for path, (a, b) in lora.items():
        parent, name = path.rsplit(".", 1)
        pm = model.get_submodule(parent)
        setattr(pm, name, _LoRALinear(getattr(pm, name), a.float(), b.float(), scale))
    print(f"[lora] {len(lora)} LoRA linears (scale {scale}) on the query encoder, unmerged", flush=True)


def normalize_np(x, p=2, dim=1, eps=1e-12):
    """
    NumPy implementation of torch.nn.functional.normalize
    """
    norm = np.linalg.norm(x, ord=p, axis=dim, keepdims=True)
    # fp16 sums of squares overflow once a norm reaches ~256: the norm becomes inf and the vector
    # all zeros, silently (code audit 2026-09-28, R2). Redo the whole array in fp32 in that case;
    # otherwise the result is unchanged.
    if not np.all(np.isfinite(norm)):
        x = x.astype(np.float32)
        norm = np.linalg.norm(x, ord=p, axis=dim, keepdims=True)
    norm = np.maximum(norm, eps)  # Avoid division by zero
    return x / norm


@torch.no_grad()
def embed_queries(args, queries, model):
    def add_eos(input_examples, eos_token):
        input_examples = [input_example + eos_token for input_example in input_examples]
        return input_examples

    task_name_to_instruct = {"example": "Given a question, retrieve passages that answer the question",
                             "example_input": "Given a question and some relevant passages, retrieve passages that answer the question but are not in the input set.",}
    query_prefix = "Instruct: "+task_name_to_instruct["example"]+"\nQuery: "
    model.eval()
    embeddings, batch_question = [], []
    batch_size = args.per_gpu_batch_size
    for k, q in enumerate(queries):
        if args.lowercase:
            q = q.lower()
        if args.normalize_text:
            q = src.normalize_text.normalize(q)
        batch_question.append(q)
        # get the embeddings
        max_length = 32768
        
        if len(batch_question) == batch_size:
            embedding = model.encode(batch_question, instruction=query_prefix, max_length=max_length).cpu().numpy()
            embeddings.append(embedding)
            batch_question = []
    if len(batch_question) > 0:
        embedding = model.encode(batch_question, instruction=query_prefix, max_length=max_length).cpu().numpy()
        embeddings.append(embedding)
    embeddings = np.concatenate(embeddings, axis=0)
    embeddings = normalize_np(embeddings, p=2, dim=1)
    print("Questions embeddings shape:", embeddings.shape)
    return embeddings

@torch.no_grad()
def embed_queries_stella(args, queries, model):
    if ('inf-retriever' in args.model_name_or_path) or ('Qwen' in args.model_name_or_path):
        query_prompt_name = "query"
    else:
        query_prompt_name = "s2p_query"

    model.eval()
    embeddings, batch_question = [], []

    for k, q in enumerate(queries):
        if args.lowercase:
            q = q.lower()
        if args.normalize_text:
            q = src.normalize_text.normalize(q)
        batch_question.append(q)

        if len(batch_question) == args.per_gpu_batch_size:
            embeddings.append(model.encode(batch_question, prompt_name=query_prompt_name))
            batch_question = []
    if len(batch_question) > 0:
        embeddings.append(model.encode(batch_question, prompt_name=query_prompt_name))
    embeddings = np.concatenate(embeddings, axis=0)
    embeddings = normalize_np(embeddings, p=2, dim=1)
    print("Questions embeddings shape:", embeddings.shape)
    return embeddings


@torch.no_grad()
def embed_queries_iterative_retrieval(args, queries, model):
    def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


    def get_detailed_instruct(task_description: str, query: str) -> str:
        return f'Instruct: {task_description}\nQuery: {query}'
    
    task = 'Given a web search query, retrieve relevant passages that answer the query'
    model.eval()
    embeddings, batch_question = [], []
    max_length = 1024
    if 'infly' in args.model_name_or_path:
        tokenizer_path = 'infly/inf-retriever-v1-1.5b'
    elif 'qwen3' in args.model_name_or_path:
        tokenizer_path = 'Qwen/Qwen3-Embedding-0.6B'
    elif 'contriever' in args.model_name_or_path:
        tokenizer_path = 'facebook/contriever-msmarco'
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path)
        

    for k, q in enumerate(queries):
        if args.lowercase:
            q = q.lower()
        if args.normalize_text:
            q = src.normalize_text.normalize(q)
        batch_question.append(get_detailed_instruct(task, q))

        if len(batch_question) == args.per_gpu_batch_size:
            batch_dict = tokenizer(batch_question, max_length=max_length, padding=True, truncation=True, return_tensors='pt')
            for k, v in batch_dict.items():
                batch_dict[k] = v.to(model.device)
            outputs = model(**batch_dict)
            docs_vectors = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask']).cpu().numpy()

            embeddings.append(docs_vectors)
            batch_question = []
    if len(batch_question) > 0:
        batch_dict = tokenizer(batch_question, max_length=max_length, padding=True, truncation=True, return_tensors='pt')
        for k, v in batch_dict.items():
            batch_dict[k] = v.to(model.device)
        outputs = model(**batch_dict)
        docs_vectors = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask']).cpu().numpy()

        embeddings.append(docs_vectors)
        
    embeddings = np.concatenate(embeddings, axis=0)
    embeddings = normalize_np(embeddings, p=2, dim=1)
    print("Questions embeddings shape:", embeddings.shape)
    return embeddings