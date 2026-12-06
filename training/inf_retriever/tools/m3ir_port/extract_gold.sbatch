#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_152_echoi
#SBATCH --job-name=m3ir_gold
#SBATCH --output=/scratch/hc3337/projects/autoregressive/results/m3ir_port/logs/%x_%j.out
# Gold passage vectors of the QAMPARI S0 training set (the set F and rung d train on), from the frozen INF index.
#   sbatch training/inf_retriever/tools/m3ir_port/extract_gold.sbatch
set -euo pipefail
R=/scratch/hc3337/projects/autoregressive
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$T/extract_gold_emb.py" ] || T=$R/.claude/worktrees/are-port/training/inf_retriever/tools/m3ir_port  # sbatch copies the script
singularity exec --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  bash -c "source /ext3/env.sh; cd $R; python $T/extract_gold_emb.py \
    --data data/training/clean_v3_hn_s0/qampari/train_data.jsonl --name qampari_s0_train \
    --index_glob 'wikipedia_embeddings/qampari/shared_frozen_base_512/passages_*' --out_dir data/m3ir_port"
