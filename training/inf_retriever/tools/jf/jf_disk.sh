#!/bin/bash
# JF disk watcher (2026-11-20): every 30 min log /scratch quota free space and the JF embeddings on disk to
# results/jf/disk.log; "ALERT" when free < 300 GB (the user wants to be told). Stops when results/jf/disk.stop exists.
cd /scratch/hc3337/projects/autoregressive
source training/inf_retriever/tools/jf/jf_lib.sh
while [ ! -e results/jf/disk.stop ]; do
  f=$(jf_quota_free_gb); e=$(ls -d $JF_EMB_ROOT/*/ 2>/dev/null | xargs -r -n1 basename | paste -sd, -)
  msg="[$(date '+%F %T')] free ${f:-?} GB; JF embeddings: ${e:-none}; JF GPUs in use: $(jf_used_gpus)"
  [ -n "$f" ] && [ "$f" -lt 300 ] && msg="$msg ALERT free < 300 GB"
  echo "$msg" >> results/jf/disk.log
  sleep 1800
done
