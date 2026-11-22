"""Smoke-test entry point for the JF runs (2026-11-20): finetuning_multi_paper.py unchanged, plus a check that
--max_grad_norm really clips.

Installs an optimizer.step hook BEFORE finetuning_multi_paper's hooks, so it is the innermost wrapper: every real
optimizer step (main and --one_label_step update) first measures the gradient norm AFTER the clip hook has run
(accelerator.clip_grad_norm_ with an infinite limit: returns the current global norm, changes nothing; FSDP-aware)
and logs "[postclip] call N: norm X" for the first 60 calls and every 25th after. With --max_grad_norm m every
logged norm must be <= m (up to float error) while the "[grad_norm]" pre-clip norms exceed m.

Run through tools/phaseC_train.sbatch with TRAIN_SCRIPT=tools/jf/jf_cliptest.py. JF_ENTRY (default
finetuning_multi_paper.py) picks the training script it runs, e.g. JF_ENTRY=finetuning_multi_nemo.py for
--one_label_shuffled (nemo = paper + that flag; it skips the seed-mixed sampler, which is the identity at seed 0).
"""
import logging
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # training/inf_retriever
sys.path.insert(0, ROOT)

import finetuning_multi  # noqa: E402

logger = logging.getLogger("jf_cliptest")
_N = {"n": 0}


def _install_postclip_check():
    build = finetuning_multi.build_accelerator

    def build_accelerator(*args, **kwargs):
        acc = build(*args, **kwargs)
        prepare = acc.prepare

        def prepare_and_hook(*objs):
            out = prepare(*objs)
            model, optimizer = out[0], out[1]
            step = optimizer.step

            def checked_step(*a, **kw):
                norm = float(acc.clip_grad_norm_(model.parameters(), float("inf")))
                _N["n"] += 1
                if _N["n"] <= 60 or _N["n"] % 25 == 0:
                    logger.warning(f"[postclip] call {_N['n']}: norm {norm:.4f}")
                return step(*a, **kw)

            optimizer.step = checked_step
            return out

        acc.prepare = prepare_and_hook
        return acc

    finetuning_multi.build_accelerator = build_accelerator


if __name__ == "__main__":
    _install_postclip_check()  # first, so finetuning_multi_paper's clip / one-label hooks wrap around it
    sys.argv[0] = os.path.join(ROOT, os.environ.get("JF_ENTRY", "finetuning_multi_paper.py"))
    logger.warning(f"[jf_cliptest] entry {sys.argv[0]}")
    runpy.run_path(sys.argv[0], run_name="__main__")
