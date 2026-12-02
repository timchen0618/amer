#!/bin/bash
# Resume JF wave 3 after login node torch-login-a-5 rebooted (2026-12-02 ~15:41) and killed the drivers + disk watcher.
# Slurm jobs survived. jf_run.sh is idempotent, but a driver restarted while its step's embedding array is still running
# would see the unfinished shards as missing and submit a duplicate array, so those drivers start only after the array ends.
# Usage: setsid nohup bash training/inf_retriever/tools/jf/jf_resume_wave3.sh >> results/jf/wave3.out 2>&1 < /dev/null &
cd /scratch/hc3337/projects/autoregressive
source training/inf_retriever/tools/jf/jf_lib.sh
R=training/inf_retriever/tools/jf/jf_run.sh
BASE="--negative_hard_ratio 0.5 --one_label_step --force_causal --max_grad_norm 5.0 --log_grad_norm"
MX="--negative_hard_ratio 0.5 --loss_fn hungarian --one_label_step --force_causal --max_grad_norm 5.0 --log_grad_norm"
P=clean_v3_jf_qampari_S0
note() { echo "[$(date '+%F %T')] $*" >> results/jf/wave2.log; }
go() {  # go <multi|single> <run> <extra> <seed>
  SEED=$4 SANITY_STEP=5000 setsid nohup bash $R $1 $2 joint "$3" >> results/phaseC/$2.driver.out 2>&1 < /dev/null &
  note "resume: driver restarted for $2 (SEED=$4) on $(hostname -s)"
}
after() {  # after <array job> <go args...>: start the driver once the running embedding array has ended
  local j=$1; shift
  while jf_active $j; do sleep 300; done
  go "$@"
}
rm -f results/jf/disk.stop
setsid nohup bash training/inf_retriever/tools/jf/jf_disk.sh >> results/jf/disk.out 2>&1 < /dev/null &
note "resume: a-5 rebooted ~15:41; disk watcher restarted on $(hostname -s)"
go multi  ${P}_10k_onelabel_causal_clip_seed1 "$MX" 1          # was waiting to submit step 6000's embedding
go single ${P}_single_10k_2step_causal_clip_seed2 "$BASE" 2    # was waiting to submit step 2000's embedding
after 25411364 multi  ${P}_10k_onelabel_causal_clip_seed2 "$MX" 2 &          # step 7000 embedding running
after 25457253 single ${P}_single_10k_2step_causal_clip_seed1 "$BASE" 1 &    # step 10000 embedding running
wait
note "resume: all four wave 3 drivers restarted"
