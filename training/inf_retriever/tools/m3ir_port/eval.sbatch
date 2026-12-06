#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200GB
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_152_echoi
#SBATCH --constraint=h200|l40s|b200
#SBATCH --gres=gpu:1
#SBATCH --comment=preemption=yes;requeue=true
#SBATCH --output=/scratch/hc3337/projects/autoregressive/results/m3ir_port/logs/%x_%j.out
# ARE-port eval = the ladder eval (training/inf_retriever/tools/ladder/qemb_eval.sbatch on branch ladder) with step 1
# replaced: query vectors from are_port_encode.py instead of retrieval_inf.py. Steps 2-3 are the same programs on the same
# index: paper-repro search.py (top 500 per vector, full 25.86M chunks_v5 INF index), then ladder lscore.py (round robin
# and RRF, MRecall / recall @100 and @10) and qsim.py.
#   sbatch --job-name=m3ev_<tag> eval.sbatch <tag> <K> "<splits: dev test>" <ckpt> [<ckpt> ...]
#   ckpt = checkpoints/qampari/are_port_<run>/step-N/adapter.pt  (name <run>__step-N)
#        | none | none_bidir | none_bidir_fp16  (untrained; causal / INF-native bidirectional / the same in fp16;
#          name untrained_{causal,bidir,bidir_fp16}_k<K>)
# Outputs: results/m3ir_port/<tag>/<split>/{qv/<name>.npy, top500.pkl, scores.json, qsim.json}
set -euo pipefail
TAG=$1; K=$2; SPLITS=$3; shift 3
R=/scratch/hc3337/projects/autoregressive
T=$R/.claude/worktrees/are-port/training/inf_retriever/tools/m3ir_port
L=$R/.claude/worktrees/ladder/training/inf_retriever/tools/ladder
PR=$R/.claude/worktrees/paper-repro
IMG=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
O=$R/results/m3ir_port/$TAG
for sp in $SPLITS; do
  case $sp in
    test) DATA=$R/data/amer_data/eval_data/qampari.jsonl;;
    dev)  DATA=$R/data/phaseA/qampari_clean_v3_dev_s0.jsonl;;
    *) echo "unknown split $sp"; exit 1;;
  esac
  mkdir -p $O/$sp/qv
  for ck in "$@"; do
    case $ck in
      none)       name=untrained_causal_k$K; CK=none; BI="";;
      none_bidir) name=untrained_bidir_k$K;  CK=none; BI="--bidirectional";;
      none_bidir_fp16) name=untrained_bidir_fp16_k$K; CK=none; BI="--bidirectional --dtype fp16";;
      *) name=$(basename $(dirname $(dirname $ck)))__$(basename $(dirname $ck)); name=${name#are_port_}; CK=$R/$ck; BI=""
         [ -s $CK ] || { echo "missing $CK"; exit 1; };;
    esac
    [ -s $O/$sp/qv/$name.npy ] && { echo "have $sp $name"; continue; }
    singularity exec --nv --overlay /scratch/hc3337/envs/div.ext3:ro $IMG bash -c "source /ext3/env.sh; cd $R; \
      python $T/are_port_encode.py --ckpt $CK --K $K $BI --data $DATA --out $O/$sp/qv/$name.npy"
  done
  case $sp in test) SDS=qampari; NQ=531;; dev) SDS=qampari_dev; NQ=2459;; esac
  singularity exec --nv --overlay /scratch/hc3337/envs/nli.ext3:ro $IMG bash -c "source /ext3/env.sh; conda activate nli; \
    PAPER_CODE=$PR python $PR/scripts/paper_repro/search.py '$R/wikipedia_embeddings/qampari/shared_frozen_base_512/*' $O/$sp/qv $O/$sp/top500.pkl"
  singularity exec --overlay /scratch/hc3337/envs/div.ext3:ro $IMG bash -c "source /ext3/env.sh; \
    PAPER_CODE=$PR python $L/lscore.py $SDS $O/$sp/scores.json $O/$sp/top500.pkl; \
    python $L/qsim.py $O/$sp/qv $O/$sp/qsim.json $NQ"
done
echo "DONE $TAG"
