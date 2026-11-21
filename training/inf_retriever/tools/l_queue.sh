#!/bin/bash
# Session N (2026-11-19): LoRA study. F's frozen QAMPARI recipe with --use_lora (r 64, alpha 16, dropout 0.1, all
# attention + MLP projections of the query encoder; paper Appendix A.6) on the unified recipe of
# N_qwen3_final_report_2026-11-19.md: linear multi + each retriever's own mined hard negatives; inf causal
# (--force_causal), Nemotron bidirectional, Qwen3 causal by design.
#   wave 1: 6 settings x lr {1e-5, 5e-5}
#   wave 2: + input / output layers (single: output layer only), at the lr that won wave 1 for that retriever (by the
#           multi run's dev score). The chosen lr is written by hand to results/phaseC/lora_lr_<inf|nemo|qw3>
#           (e.g. "5e-5"); an entry's env "N_LR=@<name>" is read from that file, which must exist first.
# 2026-11-20: inf and Nemotron singles moved to 1 GPU (N_1GPU=1, per-GPU batch 100) after both 2-GPU inf LoRA singles
# were cancelled by Torch's low-GPU-utilization policy at ~2.5 h (jobs 23790276, 23790704).
# 2026-11-21: Qwen3 multi lr5e5 (2 GPUs) cancelled for low utilization at 2.3 h (job 23878480); rerun on 1 GPU, and the
# Qwen3 io_proj multi moved to 1 GPU too. Qwen3 multi lr1e5 (2 GPUs) then cancelled too at 7.5 h (job 23865645): rerun on 1 GPU.
# Each entry: <suffix>|<flags>|<env for n_launch.sh>|<file that must exist first, or empty>|<inf|nemotron|qwen3>.
# A run is launched once (marker: results/phaseC/clean_v3_n_qampari_<suffix>.driver.out). At most MAXGPU training
# GPUs of N at once. Pause launching: touch results/phaseC/l_queue_pause. Detached:
#   setsid nohup bash .claude/worktrees/n-nemotron/training/inf_retriever/tools/l_queue.sh >> results/phaseC/l_queue.out 2>&1 &
cd /scratch/hc3337/projects/autoregressive
WT=/scratch/hc3337/projects/autoregressive/.claude/worktrees/n-nemotron/training/inf_retriever/tools
MAXGPU=${MAXGPU:-8}
LIN="--loss_fn hungarian --one_label_step --use_lora"
SGL="--one_label_step --use_lora"
NHN="N_DATA_ROOT=data/training/clean_v3_hn_s0_nemo"
QHN="N_DATA_ROOT=data/training/clean_v3_hn_s0_qwen3"
READY=results/phaseC/lora_smoke_ok   # written by hand after the 30-step LoRA smokes pass
QUEUE=(
  # wave 1 (lr pairs next to each other)
  "S0_single_10k_2step_1gpu_causal_lora_lr1e5|$SGL --force_causal|N_LR=1e-5 N_1GPU=1|$READY|inf"
  "S0_single_10k_2step_1gpu_causal_lora_lr5e5|$SGL --force_causal|N_LR=5e-5 N_1GPU=1|$READY|inf"
  "S0_10k_onelabel_causal_lora_lr1e5|$LIN --force_causal|N_LR=1e-5|$READY|inf"
  "S0_10k_onelabel_causal_lora_lr5e5|$LIN --force_causal|N_LR=5e-5|$READY|inf"
  "nemo_S0nhn_single_10k_2step_1gpu_lora_lr1e5|$SGL|N_LR=1e-5 $NHN N_1GPU=1|$READY|nemotron"
  "nemo_S0nhn_single_10k_2step_1gpu_lora_lr5e5|$SGL|N_LR=5e-5 $NHN N_1GPU=1|$READY|nemotron"
  "nemo_S0nhn_10k_onelabel_lora_lr1e5|$LIN|N_LR=1e-5 $NHN|$READY|nemotron"
  "nemo_S0nhn_10k_onelabel_lora_lr5e5|$LIN|N_LR=5e-5 $NHN|$READY|nemotron"
  "qw3_S0qhn_single_10k_2step_1gpu_lora_lr1e5|$SGL|N_LR=1e-5 $QHN N_1GPU=1|$READY|qwen3"
  "qw3_S0qhn_single_10k_2step_1gpu_lora_lr5e5|$SGL|N_LR=5e-5 $QHN N_1GPU=1|$READY|qwen3"
  "qw3_S0qhn_10k_onelabel_lora_lr1e5|$LIN|N_LR=1e-5 $QHN|$READY|qwen3"
  "qw3_S0qhn_10k_onelabel_lora_lr5e5|$LIN|N_LR=5e-5 $QHN|$READY|qwen3"
  "qw3_S0qhn_10k_onelabel_1gpu_lora_lr1e5|$LIN|N_LR=1e-5 $QHN N_1GPU=1|$READY|qwen3"
  "qw3_S0qhn_10k_onelabel_1gpu_lora_lr5e5|$LIN|N_LR=5e-5 $QHN N_1GPU=1|$READY|qwen3"
  # wave 2: + input / output layers at the wave-1 lr
  "S0_single_10k_2step_1gpu_causal_ioproj_out_lora|$SGL --force_causal --io_proj --io_proj_mode out|N_LR=@inf N_1GPU=1|results/phaseC/lora_lr_inf|inf"
  "S0_10k_onelabel_causal_ioproj_lora|$LIN --force_causal --io_proj|N_LR=@inf|results/phaseC/lora_lr_inf|inf"
  "nemo_S0nhn_single_10k_2step_1gpu_ioproj_out_lora|$SGL --io_proj --io_proj_mode out|N_LR=@nemo $NHN N_1GPU=1|results/phaseC/lora_lr_nemo|nemotron"
  "nemo_S0nhn_10k_onelabel_ioproj_lora|$LIN --io_proj|N_LR=@nemo $NHN|results/phaseC/lora_lr_nemo|nemotron"
  "qw3_S0qhn_single_10k_2step_1gpu_ioproj_out_lora|$SGL --io_proj --io_proj_mode out|N_LR=@qw3 $QHN N_1GPU=1|results/phaseC/lora_lr_qw3|qwen3"
  "qw3_S0qhn_10k_onelabel_1gpu_ioproj_lora|$LIN --io_proj|N_LR=@qw3 $QHN N_1GPU=1|results/phaseC/lora_lr_qw3|qwen3"
)
log() { echo "[$(date '+%F %T')] $*"; }
while true; do
  left=0
  for e in "${QUEUE[@]}"; do
    IFS='|' read -r suf flags envs req ret <<< "$e"
    [ -f results/phaseC/clean_v3_n_qampari_$suf.driver.out ] && continue
    left=$((left + 1))
    [ -e results/phaseC/l_queue_pause ] && break
    [ -n "$req" ] && [ ! -e "$req" ] && continue
    case "$envs" in *N_LR=@*)  # wave 2: lr chosen after wave 1
      n=$(echo "$envs" | sed -E 's/.*N_LR=@([a-z0-9]+).*/\1/'); lr=$(tr -d ' \n' < results/phaseC/lora_lr_$n)
      envs=$(echo "$envs" | sed -E "s/N_LR=@[a-z0-9]+/N_LR=$lr/") ;;
    esac
    active=$(squeue -u $USER -h -o "%j %b" | awk '$1 ~ /^phaseC_clean_v3_n_qampari_/ {n=split($2,a,":"); g+=a[n]} END {print g+0}')
    need=2; case "$envs" in *N_1GPU=1*) need=1 ;; esac
    [ $((active + need)) -gt "$MAXGPU" ] && continue   # a later 1-GPU entry may still fit
    log "launch $suf ($envs) [$active GPUs active]"
    env $envs bash $WT/n_launch.sh $suf $ret "$flags"
    left=$((left - 1)); sleep 90   # let the driver submit its training job before counting again
  done
  [ $left -eq 0 ] && { log "queue empty"; exit 0; }
  sleep 300
done
