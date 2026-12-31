#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --mem=160GB
#SBATCH --account=torch_pr_152_echoi
#SBATCH --gres=gpu:h200:1
#SBATCH --output=/scratch/hc3337/projects/autoregressive/paper_repro_data/logs/%x_%j.out
# Figure 4 baselines, GPU part for one LM x dataset, Single seeds 0-2: embed the plain test questions (check), the GPT-expanded
# test questions (query expansion) and the tuning questions (to pick the MMR lambda), then top-500 search on the full 25.86M index.
# Same embedding command and search as eval_embed_search.sbatch. Needs the Single checkpoints under paper_repro_data/results/.
# usage: sbatch --job-name=base_embed_<lm>_<ds> baseline_embed_search.sbatch <lm> <ds: qampari|ambiguous_qe>
set -euo pipefail
LM=$1; DS=$2
W=/scratch/hc3337/projects/autoregressive/.claude/worktrees/paper-repro
D=/scratch/hc3337/projects/autoregressive/paper_repro_data
R=/scratch/hc3337/projects/autoregressive
IMG=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
case $LM in llama-1b) MID=meta-llama/Llama-3.2-1B-Instruct;; llama-3b) MID=meta-llama/Llama-3.2-3B-Instruct;;
  llama-8b) MID=meta-llama/Llama-3.1-8B-Instruct;; qwen3-4b) MID=Qwen/Qwen3-4B-Instruct-2507;; esac
[ $DS = qampari ] && DN=qampari_5_to_8 || DN=ambiguous_qe
B=$D/eval/$LM/$DS/baselines; mkdir -p $B/qemb_all
div() { singularity exec --nv --overlay /scratch/hc3337/envs/div.ext3:ro $IMG bash -c "source /ext3/env.sh; export PYTHONDONTWRITEBYTECODE=1; cd $W; $1"; }
for s in 0 1 2; do
  run=${LM}_single_$s; RD=$D/results/$LM/${DS}_inf/$run
  div "python gen_ret_and_eval.py --data_name $DN --training_data_name $DS --split dev --retriever inf \
    --dev_data_path $D/raw_data/baseline_questions/${DS}_embed.jsonl --use_gpu --num_shards 16 \
    --base_model_id $MID --adapter_path $RD/best_model --linear_checkpoint_path $RD/best_model_linear.pt --base_model_type $LM \
    --max_new_tokens 1 --round_robin_percentage 1.0 --top_k_per_query 500 --top_k 500 --inference_modes all \
    --output_path $B/qemb_all/$run.jsonl --save_embeddings"
  echo "embedded $run $(date +%T)"
done
div "python scripts/paper_repro/baseline_data.py split_emb $LM $DS"
singularity exec --nv --overlay /scratch/hc3337/envs/nli.ext3:ro $IMG bash -c "source /ext3/env.sh; conda activate nli; export PYTHONDONTWRITEBYTECODE=1; \
  PAPER_CODE=$W python $W/scripts/paper_repro/search.py '$R/wikipedia_embeddings/qampari/shared_frozen_base_512/*' $B/qemb $B/top500_all.pkl"
div "python scripts/paper_repro/baseline_data.py split_pkl $LM $DS"
rm -r $B/qemb_all $B/top500_all.pkl   # both are split into qemb/ and top500_{qe,dev}.pkl above
echo "done $LM $DS $(date +%T)"
