"""Training loaders drop incomplete batches only with more than one process (finetuning_multi.train_drop_last, 2026-12-11).

Checks, CPU only (no model):
  1. train_drop_last() is False with WORLD_SIZE unset or 1 and True with WORLD_SIZE=2.
  2. 1 GPU, multi (GoldLengthGroupedBatchSampler, drop_last=False, batch 100, AmbigQA gold counts): every epoch
     covers every training question exactly once, every batch has one gold count, len(sampler) equals the batches
     yielded (41), the 5-gold group appears (it is smaller than one batch), and epochs differ in order.
  3. 1 GPU, single (RandomSampler + DataLoader, drop_last=False, batch 100): 40 batches per epoch, all questions.
  4. 2 GPUs, multi (unchanged): drop_last=True, batch 50, accelerate's BatchSamplerShard -> 38 batches per rank,
     the two ranks disjoint, as before the change.
AmbigQA training gold counts {2: 2630, 3: 931, 4: 299, 5: 98} are the GoldLengthGroupedBatchSampler line of the
clean_v3_hn AmbigQA training logs. Run from the repo root inside the training container:
    python training/inf_retriever/tests/test_train_drop_last.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from accelerate.data_loader import BatchSamplerShard  # noqa: E402
from torch.utils.data import DataLoader, RandomSampler  # noqa: E402

import finetuning_multi  # noqa: E402
from src.finetuning_data import GoldLengthGroupedBatchSampler  # noqa: E402

COUNTS = {2: 2630, 3: 931, 4: 299, 5: 98}
gold = [k for k, n in COUNTS.items() for _ in range(n)]
random.Random(123).shuffle(gold)
N = len(gold)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        fails.append(name)


# 1. the switch
for ws, want in ((None, False), ("1", False), ("2", True)):
    if ws is None:
        os.environ.pop("WORLD_SIZE", None)
    else:
        os.environ["WORLD_SIZE"] = ws
    check(f"train_drop_last WORLD_SIZE={ws}", finetuning_multi.train_drop_last() is want, f"-> {finetuning_multi.train_drop_last()}")

# 2. 1 GPU multi
s = GoldLengthGroupedBatchSampler(gold, 100, drop_last=False, shuffle=True, seed=0)
orders = []
for ep in range(3):
    batches = list(s)
    flat = [i for b in batches for i in b]
    orders.append(flat)
    check(f"1gpu multi epoch {ep}: every question exactly once", sorted(flat) == list(range(N)), f"{len(flat)} / {N}")
    check(f"1gpu multi epoch {ep}: one gold count per batch", all(len({gold[i] for i in b}) == 1 for b in batches))
    check(f"1gpu multi epoch {ep}: len(sampler) == batches yielded == 41", len(s) == len(batches) == 41,
          f"len {len(s)}, yielded {len(batches)}")
    check(f"1gpu multi epoch {ep}: 5-gold questions trained", sum(gold[i] == 5 for i in flat) == 98)
    sizes = sorted(len(b) for b in batches if len(b) < 100)
    check(f"1gpu multi epoch {ep}: partial batches = group remainders", sizes == [30, 31, 98, 99], f"{sizes}")
check("1gpu multi: epoch orders differ", orders[0] != orders[1] != orders[2])

# 3. 1 GPU single
dl = DataLoader(list(range(N)), sampler=RandomSampler(range(N)), batch_size=100, drop_last=False)
flat = [int(i) for b in dl for i in b]
check("1gpu single: 40 batches, every question once", len(dl) == 40 and sorted(flat) == list(range(N)), f"{len(dl)} batches")

# 4. 2 GPUs multi, unchanged path
ranks = []
for r in range(2):
    sm = GoldLengthGroupedBatchSampler(gold, 50, drop_last=True, shuffle=True, seed=0)
    ranks.append(list(BatchSamplerShard(sm, num_processes=2, process_index=r, split_batches=False)))
seen = [i for b in ranks[0] + ranks[1] for i in b]
check("2gpu multi: 38 batches per rank", len(ranks[0]) == len(ranks[1]) == 38, f"{len(ranks[0])}, {len(ranks[1])}")
check("2gpu multi: ranks disjoint, all batches full", len(seen) == len(set(seen)) and all(len(b) == 50 for b in ranks[0] + ranks[1]),
      f"{len(set(seen))} questions this epoch")

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
