#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:30:00
#SBATCH --mem=96GB
#SBATCH --account=torch_pr_152_echoi
#SBATCH --constraint=h200|l40s
#SBATCH --gres=gpu:1
#SBATCH --job-name=jf_loadtest
#SBATCH --output=sbatch_outputs/%x.out
# JF smoke (2026-11-20): a joint finetuning_multi_paper.py checkpoint must load in the eval pipeline. Embeds 1/2000 of the
# corpus with CKPT (gen_embed_new.py, as gen_embed_ckpt_jf.sbatch) and retrieves for 20 dev queries over it
# (retrieval_inf.py, as retrieve_ckpt.sbatch, --num_shards 1). Scores are meaningless; only loading and shapes matter.
: "${CKPT:?}" "${OUT:?}"; K_ARG=""; [ -n "${K:-}" ] && K_ARG="--max_new_tokens $K"
mkdir -p $OUT/emb
singularity exec --nv --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -c "source /ext3/env.sh; cd /scratch/hc3337/projects/autoregressive; python gen_embed_new.py --passages /scratch/hc3337/wikipedia_chunks/chunks_v5.tsv --output_dir $OUT/emb --shard_id 0 --num_shards 2000 --model_name_or_path $CKPT --per_gpu_batch_size 256 --passage_maxlength 512" || exit 1
singularity exec --nv --overlay /scratch/hc3337/envs/nli.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -c "source /ext3/env.sh; conda activate nli; cd /scratch/hc3337/projects/autoregressive; python retrieval_inf.py --model_name_or_path $CKPT --passages /scratch/hc3337/wikipedia_chunks/chunks_v5.tsv --passages_embeddings '$OUT/emb/*' --data $DATA --output_dir $OUT --projection_size 1536 --per_gpu_batch_size 4 --n_docs 50 --num_shards 1 --use_gpu --output_file loadtest.jsonl $K_ARG" || exit 1
echo LOADTEST OK
