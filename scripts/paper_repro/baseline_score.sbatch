#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --mem=48GB
#SBATCH --account=torch_pr_152_echoi
#SBATCH --output=/scratch/hc3337/projects/autoregressive/paper_repro_data/logs/%x_%j.out
# Scores one baseline list file with the paper's scorer (score.py) -> baselines/scores_<what>.json
# usage: sbatch --job-name=base_score_<what>_<lm>_<ds> baseline_score.sbatch <lm> <ds> <mmr_test|mmr_dev|qe>
W=/scratch/hc3337/projects/autoregressive/.claude/worktrees/paper-repro; B=/scratch/hc3337/projects/autoregressive/paper_repro_data/eval/$1/$2/baselines
case $3 in mmr_test) P=mmr_test.pkl; S=$2;; mmr_dev) P=mmr_dev.pkl; S=${2}_dev;; qe) P=top500_qe.pkl; S=$2;; *) echo "bad arg $3"; exit 1;; esac
singularity exec --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif bash -c \
  "source /ext3/env.sh; export PYTHONDONTWRITEBYTECODE=1; AGGS=rr PAPER_CODE=$W python $W/scripts/paper_repro/score.py $S $B/scores_$3.json $B/$P"
