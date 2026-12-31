"""Data helper for the Figure 4 baselines (query expansion, MMR re-ranking) on the Single runs.

  python baseline_data.py questions
      Writes, per dataset, one question file to embed = plain test questions + GPT-expanded test questions + tuning
      questions, and the gold file of the tuning questions. Tuning questions are the 10% of the training set that training
      held out for checkpoint selection (src/dataset.DataHandler: train_test_split(test_size=0.1, seed=42)).
  python baseline_data.py split_emb <lm> <ds>
      Checks the re-embedded plain questions against the saved Single vectors, then splits the rest into __qe / __dev files.
  python baseline_data.py split_pkl <lm> <ds>
      Splits the search output into top500_qe.pkl and top500_dev.pkl (score.py needs one question set per pickle).
"""
import json, os, pickle, sys
import numpy as np

R = '/scratch/hc3337/projects/autoregressive'
D = f'{R}/paper_repro_data'
OUT = f'{D}/raw_data/baseline_questions'
MID = {'llama-1b': 'meta-llama/Llama-3.2-1B-Instruct', 'llama-3b': 'meta-llama/Llama-3.2-3B-Instruct',
       'qwen3-4b': 'Qwen/Qwen3-4B-Instruct-2507', 'llama-8b': 'meta-llama/Llama-3.1-8B-Instruct'}
CFG = {
    'ambiguous_qe': dict(plain=f'{R}/data/questions/ambiguous_qe_dev_question_only_2_to_5_ctxs.jsonl',
                         qe=f'{R}/data/questions/ambiguous_qe_query_exp_2_to_5_ctxs.jsonl', counts=(2, 3, 4, 5), rng='2_to_5'),
    'qampari': dict(plain=f'{R}/data/questions/qampari_dev_question_only_5_to_8_ctxs.jsonl',
                    qe=f'{R}/data/questions/qampari_query_exp_5_to_8_ctxs.jsonl', counts=(5, 6, 7, 8), rng='5_to_8'),
}
SEEDS = (0, 1, 2)


def read(p):
    return [json.loads(l) for l in open(p)]


def text(r):
    return r['question'] if 'question' in r else r['question_text']


def write(p, rows):
    with open(p, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def questions():
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    answers = {}
    for r in read(f'{R}/data/ambiguous/qampari_embeddings_data/ambignq+nqopen-all_multi_answer_evidence_train.jsonl'):
        answers.setdefault(r['question'], r['answers'])
    for ds, c in CFG.items():
        plain, qe = [text(r) for r in read(c['plain'])], [text(r) for r in read(c['qe'])]
        assert len(plain) == len(qe)
        for p, q in zip(plain, qe):
            assert q.startswith(f'Question: {p.strip()} \nRelevant Keywords: ') or q.startswith(f'Question: {p} \nRelevant Keywords: '), (p, q)
        raw = [r for n in c['counts'] for r in read(f'{D}/raw_data/{ds}_train_{n}.jsonl')]
        rows = None
        for lm, mid in MID.items():  # every LM has its own tokenised copy; all must hold out the same questions
            data = load_from_disk(f'{D}/training_datasets/{lm}/{ds}/inf/autoregressive_{ds}_inf_train_dataset_1b_contrastive_{c["rng"]}_ctxs')
            assert len(data) == len(raw), (lm, ds, len(data), len(raw))
            data = data.select_columns(['input_ids']).add_column('row', list(range(len(data))))
            held = data.train_test_split(test_size=0.1, seed=42)['test']
            tok = AutoTokenizer.from_pretrained(mid)
            for i, ids in zip(held['row'], held['input_ids']):
                dec = tok.decode(ids, clean_up_tokenization_spaces=False)  # the default turns ' ?' into '?'
                assert text(raw[i]).strip() in dec, (lm, ds, i, text(raw[i]), dec[:400])
            mine = sorted(held['row'])
            assert rows is None or rows == mine, f'{lm} holds out different questions'
            rows = mine
        dev = [raw[i] for i in rows]
        if ds == 'qampari':
            gold = [{'question_text': text(r), 'ground_truths': [[{'id': g['id']}] for g in r['golds']]} for r in dev]
        else:
            gold = [{'question': text(r), 'answers': answers[text(r)]} for r in dev]
        leak = len({text(r).strip().lower() for r in dev} & {p.strip().lower() for p in plain})
        write(f'{OUT}/{ds}_dev_gold.jsonl', gold)
        write(f'{OUT}/{ds}_dev_questions.jsonl', [{k: g[k]} for g in gold for k in ('question', 'question_text') if k in g])
        write(f'{OUT}/{ds}_embed.jsonl', [{'question': q} for q in plain + qe + [text(r) for r in dev]])
        json.dump({'plain': len(plain), 'qe': len(qe), 'dev': len(dev)}, open(f'{OUT}/{ds}_segments.json', 'w'))
        print(ds, 'test', len(plain), 'expanded', len(qe), 'tuning', len(dev), 'tuning questions also in test:', leak, flush=True)


def split_emb(lm, ds):
    B, seg = f'{D}/eval/{lm}/{ds}/baselines', json.load(open(f'{OUT}/{ds}_segments.json'))
    os.makedirs(f'{B}/qemb', exist_ok=True)
    a, b = seg['plain'], seg['plain'] + seg['qe']
    for s in SEEDS:
        run = f'{lm}_single_{s}'
        x = np.load(f'{B}/qemb_all/{run}.npy').astype('float32')
        assert len(x) == b + seg['dev'], (run, x.shape, seg)
        old = np.load(f'{D}/eval/{lm}/{ds}/qemb/{run}.npy').astype('float32')
        cos = (x[:a] * old).sum(1) / np.linalg.norm(x[:a], axis=1) / np.linalg.norm(old, axis=1)
        print(f'{run}: plain questions vs saved Single vectors, cosine min {cos.min():.6f} mean {cos.mean():.6f}', flush=True)
        assert cos.min() > 0.999, f'{run} does not reproduce the saved Single vectors'
        np.save(f'{B}/qemb/{run}__qe.npy', x[a:b])
        np.save(f'{B}/qemb/{run}__dev.npy', x[b:])


def split_pkl(lm, ds):
    B = f'{D}/eval/{lm}/{ds}/baselines'
    d = pickle.load(open(f'{B}/top500_all.pkl', 'rb'))
    for part in ('qe', 'dev'):
        sub = {k: v for k, v in d.items() if k.endswith(f'__{part}')}
        assert len(sub) == len(SEEDS), (part, list(d))
        pickle.dump(sub, open(f'{B}/top500_{part}.pkl', 'wb'))
        print(part, {k: len(v[0]) for k, v in sub.items()})


if __name__ == '__main__':
    {'questions': questions, 'split_emb': split_emb, 'split_pkl': split_pkl}[sys.argv[1]](*sys.argv[2:])
