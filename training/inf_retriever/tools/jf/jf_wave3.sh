#!/bin/bash
# JF wave 3 (2026-11-26): seeds 1 and 2 of the joint pair (joint multi + joint single), same recipe as wave 1, with a
# full evaluation of step 5000 (SANITY_STEP=5000). User 2026-11-26: start only after wave 2 finishes.
# SEED reaches phaseC_train.sbatch (--seed $SEED) through jf_run.sh's --export=ALL. Usage: setsid nohup bash jf_wave3.sh &
cd /scratch/hc3337/projects/autoregressive
R=training/inf_retriever/tools/jf/jf_run.sh
BASE="--negative_hard_ratio 0.5 --one_label_step --force_causal --max_grad_norm 5.0 --log_grad_norm"
MX="--negative_hard_ratio 0.5 --loss_fn hungarian --one_label_step --force_causal --max_grad_norm 5.0 --log_grad_norm"
P=clean_v3_jf_qampari_S0
go() {  # go <multi|single> <run> <extra> <seed>
  SEED=$4 SANITY_STEP=5000 setsid nohup bash $R $1 $2 joint "$3" >> results/phaseC/$2.driver.out 2>&1 < /dev/null &
  echo "[$(date '+%F %T')] wave3 launched $2 (SEED=$4, SANITY_STEP=5000)" >> results/jf/wave2.log; sleep 60
}
W2="${P}_10k_onelabel_causal_seq_clip ${P}_10k_onelabel_causal_ioproj_clip ${P}_10k_onelabel_causal_docstop5k_clip ${P}_10k_onelabel_causal_olshuf_clip"
while true; do
  n=0; for r in $W2; do grep -q "\[$r\] RUN DONE" results/phaseC/phaseC.log && n=$((n + 1)); done
  [ $n -eq 4 ] && break; sleep 600
done
for s in 1 2; do
  go multi  ${P}_10k_onelabel_causal_clip_seed$s "$MX" $s
  go single ${P}_single_10k_2step_causal_clip_seed$s "$BASE" $s
done
