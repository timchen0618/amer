#!/bin/bash
# JF wave 2 (2026-11-22): four single changes on top of JF_multi (joint, causal, clip 5.0, one-label step).
# Half A starts now; half B starts once all four wave-1 runs have logged RUN DONE, so that training never takes
# all 8 JF GPUs while wave-1 evaluations are still running.  Usage: setsid nohup bash jf_wave2.sh &
cd /scratch/hc3337/projects/autoregressive
R=training/inf_retriever/tools/jf/jf_run.sh
MX="--negative_hard_ratio 0.5 --loss_fn hungarian --one_label_step --force_causal --max_grad_norm 5.0 --log_grad_norm"
P=clean_v3_jf_qampari_S0_10k_onelabel_causal
go() {  # go <run> <extra> [JF_ENTRY]
  JF_ENTRY=${3:-finetuning_multi_paper.py} setsid nohup bash $R multi $1 joint "$2" >> results/phaseC/$1.driver.out 2>&1 < /dev/null &
  echo "[$(date '+%F %T')] wave2 launched $1" >> results/jf/wave2.log; sleep 60
}
go ${P}_seq_clip "${MX/--loss_fn hungarian/--loss_fn hungarian_seq}"
go ${P}_ioproj_clip "$MX --io_proj"
W1="clean_v3_jf_qampari_S0_10k_onelabel_causal_clip clean_v3_jf_qampari_S0_single_10k_2step_causal_clip clean_v3_f_qampari_S0_10k_onelabel_causal_clip clean_v3_f_qampari_S0_single_10k_2step_causal_clip"
while true; do
  done_n=0; for r in $W1; do grep -q "\[$r\] RUN DONE" results/phaseC/phaseC.log && done_n=$((done_n + 1)); done
  [ $done_n -eq 4 ] && break; sleep 600
done
go ${P}_docstop5k_clip "$MX --doc_grad_until 5000"
go ${P}_olshuf_clip "$MX --one_label_shuffled" finetuning_multi_nemo.py
