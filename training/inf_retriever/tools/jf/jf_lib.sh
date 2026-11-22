# JF helpers (2026-11-20), sourced by tools/jf/jf_run.sh. Repo root is the working directory.
#
# GPU gate: every GPU job the JF drivers submit goes through jf_submit / jf_submit_embed, which hold a lock, sum the
# GPUs of the JF jobs in results/jf/gpu_ledger.tsv that are still queued or running, and submit only if the total stays
# <= JF_MAXGPU (user rule 2026-11-20: at most 8 GPUs at a time). An embedding array is counted at its throttle (%T).
# If squeue fails, the gate counts as full.
#
# Disk guard (user rule 2026-11-20: never exceed the /scratch quota): a corpus embedding (~75 GB) is submitted only if
# myquota's free space minus 75 GB for every JF embedding already on disk is >= 75 + JF_DISK_MARGIN_GB, and at most
# JF_MAX_EMB embeddings exist at once. myquota lags behind writes and deletions, so this double-counts on purpose.

JF_MAXGPU=${JF_MAXGPU:-8}
JF_MAX_EMB=${JF_MAX_EMB:-2}
JF_DISK_MARGIN_GB=${JF_DISK_MARGIN_GB:-150}
JF_EMB_ROOT=wikipedia_embeddings/jf
LEDGER=results/jf/gpu_ledger.tsv
GLOCK=results/jf/gpu.lock
JT=training/inf_retriever/tools
IMG=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
mkdir -p results/jf $JF_EMB_ROOT; touch $LEDGER

jf_active() {  # job (or array) still queued / running? squeue failure counts as active
  local out; out=$(timeout 120 squeue -h -j "$1" -o %i 2>&1) || { echo "$out" | grep -q "Invalid job id" && return 1; return 0; }
  [ -n "$out" ]
}

jf_used_gpus() {  # sum over active ledger jobs; prints 999 if squeue is unavailable
  local q tot=0 jid g tag
  q=$(timeout 120 squeue -h -u $USER -o %F 2>/dev/null) || { echo 999; return; }
  while IFS=$'\t' read -r jid g tag; do
    [ -z "$jid" ] && continue
    echo "$q" | grep -qx "$jid" && tot=$((tot + g))
  done < $LEDGER
  echo $tot
}

jf_quota_free_gb() {  # /scratch quota free space in GB (limit - used), from myquota; empty on failure
  myquota 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk '/\/scratch/ {
      split($4, a, "/"); lim=a[1]; split($5, b, "("); used=b[1];
      l = lim + 0; u = used + 0;
      if (lim ~ /TB/) l *= 1000; if (used ~ /TB/) u *= 1000; if (used ~ /MB/) u /= 1000;
      printf "%d\n", l - u; exit }'
}

jf_live_embs() { ls -d $JF_EMB_ROOT/*/ 2>/dev/null | wc -l; }

jf_disk_ok_for_embed() {  # 0 if one more embedding fits under the rules above
  local free live; free=$(jf_quota_free_gb); live=$(jf_live_embs)
  [ -n "$free" ] || return 1
  [ "$live" -lt "$JF_MAX_EMB" ] || return 1
  [ $((free - 75 * live)) -ge $((75 + JF_DISK_MARGIN_GB)) ]
}

jf_submit() {  # jf_submit <gpus> <tag> <sbatch args...> ; prints the job id once submitted (waits for a slot)
  local g=$1 tag=$2; shift 2; local jid used
  while true; do
    exec 9>$GLOCK; flock 9
    used=$(jf_used_gpus)
    if [ $((used + g)) -le $JF_MAXGPU ]; then
      jid=$(sbatch --parsable "$@") || { flock -u 9; sleep 120; continue; }
      jid=${jid%%;*}; printf '%s\t%s\t%s\n' "$jid" "$g" "$tag" >> $LEDGER
      flock -u 9; echo "$jid"; return 0
    fi
    flock -u 9; sleep 180
  done
}

jf_submit_embed() {  # jf_submit_embed <tag> <ckpt> <emb_dir> [array spec, default 0-31] ; waits for GPUs + disk
  local tag=$1 ck=$2 emb=$3 arr=${4:-0-31} jid used avail T
  while true; do
    exec 9>$GLOCK; flock 9
    used=$(jf_used_gpus); avail=$((JF_MAXGPU - used))
    if [ $avail -ge 1 ] && { [ -d "$emb" ] || jf_disk_ok_for_embed; }; then
      T=$avail; [ $T -gt 6 ] && T=6
      mkdir -p "$emb"
      jid=$(sbatch --parsable --array=${arr}%$T --job-name=jf_embed_$tag --export=ALL,CKPT=$ck,EMB_DIR=$emb \
            $JT/jf/gen_embed_ckpt_jf.sbatch) || { flock -u 9; sleep 120; continue; }
      jid=${jid%%;*}; printf '%s\t%s\t%s\n' "$jid" "$T" "embed_$tag" >> $LEDGER
      flock -u 9; echo "$jid"; return 0
    fi
    flock -u 9; sleep 300
  done
}

jf_wait() { while jf_active "$1"; do sleep 120; done; }
