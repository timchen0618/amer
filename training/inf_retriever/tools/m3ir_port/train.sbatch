#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_152_echoi
#SBATCH --gres=gpu:h200:1
#SBATCH --output=/scratch/hc3337/projects/autoregressive/results/m3ir_port/logs/%x_%j.out
# One ARE-port training run (are_port.py, Multi3IR recipe; 1 GPU, as theirs). Checkpoints (LoRA + in_proj, ~22 MB each)
# every 500 optimizer steps to checkpoints/qampari/are_port_<RUN>/step-N/adapter.pt.
#   sbatch --job-name=m3ir_<RUN> --export=ALL,RUN=<RUN>,K=5,TAU=0.01,SEED=0[,EXTRA="--flag ..."] train.sbatch
set -euo pipefail
: "${RUN:?}" "${K:?}" "${TAU:?}" "${SEED:?}"
EXTRA=${EXTRA:-}
R=/scratch/hc3337/projects/autoregressive
W=$R/.claude/worktrees/are-port
T=$W/training/inf_retriever/tools/m3ir_port
C=$R/checkpoints/qampari/are_port_$RUN
if [ -e $C/step-5000/adapter.pt ]; then echo "$C already finished"; exit 0; fi
[ -e $C ] && mv $C $C.dead_$(date +%m%d%H%M)
singularity exec --nv --overlay /scratch/hc3337/envs/div.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif bash -c "
set -euo pipefail; source /ext3/env.sh; cd $R
echo \"code: $W \$(git -C $W rev-parse --short HEAD) \$(git -C $W status --porcelain -- training/inf_retriever/tools/m3ir_port | wc -l) uncommitted\"
python $T/are_port.py --out $C --K $K --tau $TAU --seed $SEED $EXTRA
"
echo "TRAIN DONE $RUN"
