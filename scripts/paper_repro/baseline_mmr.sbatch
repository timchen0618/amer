#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --mem=128GB
#SBATCH --account=torch_pr_152_echoi
#SBATCH --output=/scratch/hc3337/projects/autoregressive/paper_repro_data/logs/%x_%j.out
# MMR re-ranking baseline (CPU). usage: sbatch --job-name=base_mmr_<split>_<ds> baseline_mmr.sbatch <questions|check|test|dev> [ds]
#   questions = build the question files (baseline_data.py); check = compare with the original MMR code; test/dev = re-rank
set -euo pipefail
W=/scratch/hc3337/projects/autoregressive/.claude/worktrees/paper-repro
case $1 in questions) C="baseline_data.py questions";; check) C="test_mmr_rerank.py";; *) C="mmr_rerank.py $1 $2";; esac
singularity exec --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  bash -c "source /ext3/env.sh; cd $W; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; python -u scripts/paper_repro/$C"
