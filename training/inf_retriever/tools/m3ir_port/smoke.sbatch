#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_152_echoi
#SBATCH --gres=gpu:h200:1
#SBATCH --job-name=m3ir_smoke
#SBATCH --output=/scratch/hc3337/projects/autoregressive/results/m3ir_port/logs/%x_%j.out
# ARE port smoke test (before any real run):
#  1. gate: untrained, K = 1, bidirectional (INF native) vs the untrained-INF test query vectors behind 24.48;
#  2. untrained K = 1 causal and K = 5 causal test vectors (kept for the search gate in the first eval job);
#  3. 40-step K = 5 training on 800 questions with scheduled sampling switched on at step 10 (both forward passes);
#  4. 20-step K = 1 training; 5. encode the K = 5 smoke checkpoint (load path, causal flag check).
set -euo pipefail
R=/scratch/hc3337/projects/autoregressive
T=$R/.claude/worktrees/are-port/training/inf_retriever/tools/m3ir_port
O=$R/results/m3ir_port/smoke
C=$R/checkpoints/qampari/are_port_smoke
mkdir -p $O
singularity exec --nv --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif bash -c "
set -euo pipefail; source /ext3/env.sh; cd $R
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch, transformers, scipy; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__, \"scipy\", scipy.__version__)'
echo '== 1. gate: untrained K=1 bidirectional vs base_inf.npy'
python $T/are_port_encode.py --ckpt none --K 1 --bidirectional --data data/amer_data/eval_data/qampari.jsonl \
  --out $O/qv_test/untrained_bidir_k1.npy --check results/ladder/base_inf_qampari/test/qv/base_inf.npy
echo '== 2. untrained causal K=1 and K=5'
python $T/are_port_encode.py --ckpt none --K 1 --data data/amer_data/eval_data/qampari.jsonl --out $O/qv_test/untrained_causal_k1.npy \
  --check results/ladder/base_inf_qampari/test/qv/base_inf.npy
python $T/are_port_encode.py --ckpt none --K 5 --data data/amer_data/eval_data/qampari.jsonl --out $O/qv_test/untrained_causal_k5.npy
echo '== 3. K=5 training smoke'
rm -rf $C/multi; python $T/are_port.py --out $C/multi --K 5 --tau 0.01 --cap 800 --num_steps 40 --ss_warmup 10 --ss_ramp 20 \
  --save_every 20 --log_every 5
echo '== 4. K=1 training smoke'
rm -rf $C/single; python $T/are_port.py --out $C/single --K 1 --tau 0.01 --cap 800 --num_steps 20 --save_every 20 --log_every 5
echo '== 5. encode the smoke checkpoint'
python $T/are_port_encode.py --ckpt $C/multi/step-40/adapter.pt --K 5 --data data/phaseA/qampari_clean_v3_dev_s0.jsonl --out $O/qv_dev/smoke_multi.npy
"
echo SMOKE DONE
