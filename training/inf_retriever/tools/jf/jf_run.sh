#!/bin/bash
# JF run driver (2026-11-20, reports/joint_doc_encoder_runs_2026-11-20.md): one QAMPARI run on F's S0 recipe with
# gradient clipping, joint (trainable) or frozen document encoder, selected by DEV LOSS instead of full-dev retrieval.
#   1. train with phaseC_train.sbatch + tools/jf/jf_cliptest.py (= finetuning_multi_paper.py, plus "[postclip]" log
#      lines proving the clip: the global grad norm after clipping, measured without changing anything);
#   2. while training: keep only the 2 lowest "[eval_loss_sr1]" checkpoints, the latest one and SANITY_STEP (if set);
#      SANITY_STEP is evaluated as soon as it is saved;
#   3. after training: full dev + test on the 2 lowest-dev-loss steps + the final step (+ SANITY_STEP). Joint runs embed
#      the corpus per checkpoint (gen_embed_ckpt_jf.sbatch, ~75 GB), retrieve, run geometry, then DELETE the embedding;
#      frozen runs reuse the shared base embedding. One checkpoint is evaluated at a time per run.
#   4. keep only the loss-selected checkpoint; slim the retrieval outputs.
# Every GPU job goes through the 8-GPU gate and every embedding through the disk guard (tools/jf/jf_lib.sh).
# Results: results/phaseC/full/qampari/<run>_s<step>/ (same layout as f_run.sh). Log: results/phaseC/phaseC.log.
# Usage (repo root, detached): setsid nohup bash training/inf_retriever/tools/jf/jf_run.sh <multi|single> <run> <joint|frozen> "<extra>" &
# Env: TRAIN_TIME (default 36:00:00 joint, 20:00:00 frozen), SANITY_STEP (wave 1: 5000). Restarting resumes.
set -u
cd /scratch/hc3337/projects/autoregressive
source training/inf_retriever/tools/jf/jf_lib.sh
MODE=$1; RUN=$2; ENC=$3; EXTRA=${4:-}
DS=qampari; T=training/inf_retriever/tools
STEPS="1000 2000 3000 4000 5000 6000 7000 8000 9000 10000"; FINAL=10000
SANITY=${SANITY_STEP:-}
DEV=data/phaseA/qampari_clean_v3_dev_s0.jsonl; TEST=data/amer_data/eval_data/qampari.jsonl
SHARED_EMB=wikipedia_embeddings/qampari/shared_frozen_base_512
TLOG=sbatch_outputs/phaseC_$RUN.out
LOG=results/phaseC/phaseC.log
K=""; [ "$MODE" = multi ] && K=5
case $ENC in
  joint) TRAIN_TIME=${TRAIN_TIME:-36:00:00} ;;
  frozen) TRAIN_TIME=${TRAIN_TIME:-20:00:00}; EXTRA="--freeze_doc_encoder $EXTRA" ;;
  *) echo "ENC must be joint or frozen"; exit 1 ;;
esac
ck() { echo checkpoints/$DS/$RUN/checkpoint/step-$1; }
base() { echo results/phaseC/full/$DS/${RUN}_s$1; }
embdir() { if [ $ENC = joint ]; then echo $JF_EMB_ROOT/${RUN}_s$1; else echo $SHARED_EMB; fi; }
log() { echo "[$(date '+%F %T')] [$RUN] $*" | tee -a "$LOG" >&2; }
trap 'rc=$?; [ $rc -ne 0 ] && log "RUN FAILED (exit $rc); restart this driver to resume"' EXIT

# ---------- scoring (as tools/f_run.sh) ----------
srun_py() {  # $1 log file, rest: python command (CPU job in the nli env)
  local out=$1; shift
  srun --account=torch_pr_152_echoi --time=01:00:00 --mem=48G --cpus-per-task=4 singularity exec --overlay /scratch/hc3337/envs/nli.ext3:ro $IMG \
    bash -c "source /ext3/env.sh; conda activate nli; cd /scratch/hc3337/projects/autoregressive; $*" > $out 2>&1
}
score() {  # $1 step $2 dev|test ; 0 when the score is on disk
  local s=$1 set=$2 b data try; b=$(base $s); data=$DEV; [ $set = test ] && data=$TEST
  [ -s $b/$set/$DS.jsonl ] || { log "ERROR: s$s $set retrieval has no output"; return 1; }
  for try in 1 2 3; do
    srun --account=torch_pr_152_echoi --time=00:30:00 --mem=32G --cpus-per-task=4 singularity exec --overlay /scratch/hc3337/envs/div.ext3:ro $IMG \
      bash -c "source /ext3/env.sh; cd /scratch/hc3337/projects/autoregressive; python eval.py --data_path $data --topk 100 10 --input-file $b/$set/$DS.jsonl" > $b/$set/eval_metrics.txt 2>&1
    grep -q MRecall $b/$set/eval_metrics.txt && break; sleep 60
  done
  grep -q MRecall $b/$set/eval_metrics.txt || { log "ERROR: s$s $set scoring failed"; return 1; }
  if [ -n "$K" ]; then
    for try in 1 2 3; do
      srun_py $b/${set}_kagg.log python $T/kagg_eval.py --ds $DS --per_step $b/${set}_steps.jsonl --data $data --ks 1 2 3 4 5 --aggs round_robin rrf --out $b/${set}_kagg.json
      python3 -c "import json,sys; sys.exit(len(json.load(open('$b/${set}_kagg.json'))['results']) != 10)" 2>/dev/null && break; sleep 60
    done
    python3 -c "import json,sys; sys.exit(len(json.load(open('$b/${set}_kagg.json'))['results']) != 10)" 2>/dev/null \
      || { log "ERROR: s$s $set k/aggregation scoring failed"; return 1; }
    rm -f $b/${set}_steps.jsonl.passages.jsonl
  fi
  return 0
}
getscore() {  # $1 step $2 dev|test: headline score or empty
  local b; b=$(base $1)
  if [ -n "$K" ]; then python3 -c "import json; print([r['mrecall@100'] for r in json.load(open('$b/$2_kagg.json'))['results'] if r['agg']=='rrf' and r['k']==5][0])" 2>/dev/null
  else grep -m1 -o 'MRecall: [0-9.]*' $b/$2/eval_metrics.txt 2>/dev/null | cut -d' ' -f2; fi
}
losses() {  # "step loss" for saved steps with a dev-loss line, lowest first
  grep -oE "\[eval_loss_sr1\] step [0-9]+: [0-9.]+" "$TLOG" 2>/dev/null | awk -v steps=" $STEPS " \
    '{s=$3; sub(":","",s); if (index(steps, " " s " ")) print s, $4}' | sort -k1,1n -u | sort -k2,2g -k1,1n
}
saved() { local s; for s in $STEPS; do grep -q "Saving model to $(ck $s)\$" "$TLOG" 2>/dev/null && [ -f $(ck $s)/checkpoint.pth ] && echo $s; done; }

# ---------- evaluation of one checkpoint (idempotent) ----------
eval_step() {
  local s=$1 b emb set data jd jt ps ej missing i
  b=$(base $s); emb=$(embdir $s)
  if [ -n "$(getscore $s dev)" ] && [ -n "$(getscore $s test)" ]; then return 0; fi
  [ -f $(ck $s)/checkpoint.pth ] || { log "ERROR: step $s checkpoint missing; cannot evaluate"; return 1; }
  mkdir -p $b
  if [ $ENC = joint ]; then  # some set still unscored: (re)build any missing shards of this step's embedding
    for try in 1 2; do
      missing=$(for i in $(seq 0 31); do [ -s $emb/passages_$(printf %02d $i) ] || echo $i; done | paste -sd, -)
      [ -z "$missing" ] && break
      [ "$missing" = "$(seq -s, 0 31)" ] && missing=0-31
      log "step $s: corpus embedding (shards $missing) -> $emb (waiting for GPUs/disk if needed; free $(jf_quota_free_gb) GB)"
      ej=$(jf_submit_embed ${RUN#clean_v3_}_s$s $(ck $s) $emb $missing); log "step $s: embedding job $ej"
      jf_wait $ej
    done
    [ -z "$missing" ] || { log "ERROR: step $s embedding incomplete (shards $missing)"; return 1; }
  fi
  for set in dev test; do
    [ -n "$(getscore $s $set)" ] && continue
    data=$DEV; [ $set = test ] && data=$TEST
    mkdir -p $b/$set; rm -f $b/$set/$DS.jsonl $b/$set/eval_metrics.txt
    ps=""; [ -n "$K" ] && ps=$b/${set}_steps.jsonl
    eval "j_$set=\$(jf_submit 1 ret_${RUN#clean_v3_}_s${s}_$set --job-name=jf_ret_${RUN#clean_v3_}_s${s}_$set \
      --export=ALL,CKPT=$(ck $s),EMB_DIR=$emb,DATA_NAME=$DS,DATA=$data,OUT_DIR=$b/$set,K=$K,SAVE_PER_STEP=$ps,SAVE_QEMB=$b/${set}_qemb.npy \
      $T/retrieve_ckpt.sbatch)"
  done
  for set in dev test; do
    [ -n "$(getscore $s $set)" ] && continue
    eval "jf_wait \$j_$set"; score $s $set || return 1
  done
  for set in dev test; do
    data=$DEV; [ $set = test ] && data=$TEST
    [ -s $b/${set}_geom.json ] || srun --account=torch_pr_152_echoi --time=03:00:00 --mem=96G --cpus-per-task=16 \
      singularity exec --overlay /scratch/hc3337/envs/nli.ext3:ro $IMG bash -c "source /ext3/env.sh; conda activate nli; cd /scratch/hc3337/projects/autoregressive; python $T/geometry_eval.py --qemb $b/${set}_qemb.npy --emb_glob '$emb/passages_*' --data $data --out $b/${set}_geom.json" > $b/${set}_geom.log 2>&1 \
      || log "ERROR: s$s $set geometry failed (see $b/${set}_geom.log); continuing"
  done
  if [ $ENC = joint ]; then rm -rf -- "$emb" && log "step $s: deleted corpus embedding $emb (results kept)"; fi
  [ -n "$K" ] && { srun_py $b/perstep.log python $T/perstep_eval.py $b || log "ERROR: s$s per-embedding scoring failed; continuing"; }
  log "RESULT ${RUN}_s$s: DEV $(getscore $s dev) | TEST $(getscore $s test) ($( [ -n "$K" ] && echo 'RRF k=5' || echo 'MRecall@100'))"
}

# ---------- 1. training ----------
state=results/phaseC/$RUN.trainjob
if [ -s "$state" ]; then TJ=$(cat "$state"); else
  export DS MODE LR=1e-5 RUN_NAME=$RUN EXTRA DATA_ROOT=data/training/clean_v3_hn_s0 STEPS_OVERRIDE=10000 WARMUP_OVERRIDE=400 \
         SAVE_AT_OVERRIDE="$STEPS" TRAIN_SCRIPT=tools/jf/jf_cliptest.py
  TJ=$(jf_submit 2 train_${RUN#clean_v3_} --export=ALL --time=$TRAIN_TIME --job-name=phaseC_$RUN $T/phaseC_train.sbatch)
  echo "$TJ" > "$state"; log "submitted training job $TJ (JF $ENC; mode=$MODE extra='$EXTRA'; code $(git rev-parse --short HEAD))"
fi

# ---------- 2. while training: rolling checkpoint pruning + sanity eval ----------
SPID=""
prune() {
  local keep s l latest
  latest=$(saved | tail -1)
  keep=" $(losses | head -2 | cut -d' ' -f1 | xargs) $latest $SANITY $FINAL "
  for s in $(saved); do
    case "$keep" in *" $s "*) continue ;; esac
    l=$(losses | awk -v s=$s '$1==s{print $2}')
    [ -n "$l" ] || continue   # no dev loss logged for it: keep
    rm -rf -- $(ck $s) && log "pruned step $s (dev loss $l; kept:$keep)"
  done
  [ -d $(ck 0) ] && rm -rf -- $(ck 0) && log "deleted step-0"
  return 0
}
while jf_active $TJ; do
  prune
  if [ -n "$SANITY" ] && [ -z "$SPID" ] && saved | grep -qx "$SANITY"; then
    log "step $SANITY saved; sanity evaluation starts"; eval_step $SANITY & SPID=$!
  fi
  sleep 300
done
prune
[ -f $(ck $FINAL)/checkpoint.pth ] || { log "ERROR: training job $TJ ended ($(sacct -j $TJ -X -n -o State | head -1 | tr -d ' ')) without step $FINAL"; exit 1; }
log "TRAINED: dev loss ranking $(losses | tr '\n' ' ')"
[ -n "$SPID" ] && wait $SPID

# ---------- 3. full dev + test on the 2 lowest-loss + final (+ sanity) ----------
ESTEPS=$(echo $(losses | head -2 | cut -d' ' -f1) $FINAL $SANITY | tr ' ' '\n' | awk 'NF && !seen[$0]++' | xargs)
LOSSSEL=$(losses | head -1 | cut -d' ' -f1)
log "evaluating steps $ESTEPS (loss-selected $LOSSSEL)"
for s in $ESTEPS; do eval_step $s || exit 1; done

# ---------- 4. cleanup ----------
for s in $(saved); do
  [ "$s" = "$LOSSSEL" ] && continue
  rm -rf -- $(ck $s) && log "deleted step $s (kept loss-selected $LOSSSEL)"
done
SLIM_CMD="python3 -I $T/slim_all.py --shard 0 --nshards 1 --runs $RUN --min_age_h 0"
srun --account=torch_pr_152_echoi --time=02:00:00 --mem=48G --cpus-per-task=2 $SLIM_CMD > results/phaseC/$RUN.slim.log 2>&1 \
  && log "SLIM: $(grep -o 'DONE.*' results/phaseC/$RUN.slim.log)" || log "ERROR: slimming failed (results/phaseC/$RUN.slim.log)"
log "RUN DONE (loss-selected $LOSSSEL: DEV $(getscore $LOSSSEL dev) | TEST $(getscore $LOSSSEL test); evaluated $ESTEPS)"
