#!/bin/bash
# submit_all.sh — five-seed pySCENIC runs on the Vascular EC pools (3 cohorts x 5 seeds, serial)
# (Supplemental Table S3; Expanded Methods S2.4)
#
# Runs Nb05c_multiseed_{human,PAB,TAC}_vascular.py, which sit in the same folder as this
# script, one cohort after another. Before running:
#   - set PY below to the python of the scenic environment;
#   - put pyscenic_common.py and pyscenic_common_multiseed.py (02_pyscenic/) on PYTHONPATH
#     (see README);
#   - place human_RVF_EC_for_scenic.h5ad, mouse_PAB_EC_for_scenic.h5ad and
#     mouse_TAC_EC_for_scenic.h5ad in h5ad/ next to this script.
# Results (results_scenic_{human,PAB,TAC}_vascular_seed{N}/) and logs are written next to
# this script. Requires the cisTarget ranking databases and motif annotation described in
# README (External inputs). Requires bash 4 or later (associative array for the summary).
#
# Serial run: about 100-135 h (4-5.5 days) in total.
# Cohorts and seeds run one after another, with a moderate number of workers, to limit
# memory use.
#
# Environment variables:
#   WORKERS=8 ./submit_all.sh        # n_workers per seed (default 16)
#   SKIP_HUMAN=1 ./submit_all.sh     # skip human (run PAB and TAC only)
#   SKIP_PAB=1 ./submit_all.sh       # skip PAB
#   SKIP_TAC=1 ./submit_all.sh       # skip TAC
#   SEEDS="0 1" ./submit_all.sh      # run only these seeds (e.g. to resume)
#
# If one cohort fails, the others still run (set -e is not used); the exit status of each
# cohort is summarised at the end.
#
# Progress while running:
#   tail -f scenic_human_vascular_multiseed.log
#   tail -f scenic_PAB_vascular_multiseed.log
#   tail -f scenic_TAC_vascular_multiseed.log
#   tail -f submit_all.log    # output of this script, if redirected to submit_all.log

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$(dirname "$0")"

PY=/path/to/server_home/miniforge3/envs/scenic/bin/python
BASE=$(pwd)
SEEDS=${SEEDS:-"0 1 2 3 4"}
WORKERS=${WORKERS:-16}

log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*"; }

mem_snapshot() {
  if command -v free >/dev/null 2>&1; then
    log "[memory]"
    free -h | sed 's/^/    /'
  fi
}

run_cohort() {
  local name="$1"; local script="$2"; local h5ad="$3"; local logfile="$4"
  log "=========================================="
  log "  $name START  (seeds=$SEEDS  workers=$WORKERS)"
  log "=========================================="
  mem_snapshot
  "$PY" "$SCRIPT_DIR/$script" \
      --seeds $SEEDS --n_workers $WORKERS \
      --h5ad "$BASE/h5ad/$h5ad" \
      --base "$BASE" \
      > "$logfile" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    log "  $name END  exit=0  ✓"
  else
    log "  $name END  exit=$rc  ✗  (continuing; check: tail -50 $logfile)"
  fi
  mem_snapshot
  return $rc
}

log "=========================================="
log "  pySCENIC 2026May2nd Vascular EC multi-seed (serial)"
log "  Base: $BASE"
log "  Seeds: $SEEDS    Workers per seed: $WORKERS"
log "  Skips: HUMAN=${SKIP_HUMAN:-no}  PAB=${SKIP_PAB:-no}  TAC=${SKIP_TAC:-no}"
log "=========================================="

declare -A status
total_start=$(date +%s)

# 1. Human Vascular EC (7,220 cells; ~7-10 hr/seed)
if [ -z "${SKIP_HUMAN:-}" ]; then
  run_cohort "Human Vascular EC" \
    Nb05c_multiseed_human_vascular.py \
    human_RVF_EC_for_scenic.h5ad \
    scenic_human_vascular_multiseed.log
  status[human]=$?
else
  log "Human Vascular EC SKIPPED"
  status[human]=skip
fi

# 2. Mouse PAB Vascular EC (11,446 cells; ~6.5-9 hr/seed)
if [ -z "${SKIP_PAB:-}" ]; then
  run_cohort "Mouse PAB Vascular EC" \
    Nb05c_multiseed_PAB_vascular.py \
    mouse_PAB_EC_for_scenic.h5ad \
    scenic_PAB_vascular_multiseed.log
  status[PAB]=$?
else
  log "Mouse PAB Vascular EC SKIPPED"
  status[PAB]=skip
fi

# 3. Mouse TAC Vascular EC (10,776 cells; ~6-8 hr/seed)
if [ -z "${SKIP_TAC:-}" ]; then
  run_cohort "Mouse TAC Vascular EC" \
    Nb05c_multiseed_TAC_vascular.py \
    mouse_TAC_EC_for_scenic.h5ad \
    scenic_TAC_vascular_multiseed.log
  status[TAC]=$?
else
  log "Mouse TAC Vascular EC SKIPPED"
  status[TAC]=skip
fi

total_end=$(date +%s)
elapsed=$(( (total_end - total_start) / 3600 ))

log "=========================================="
log "  SUMMARY (elapsed: ${elapsed} hr)"
log "    Human Vascular EC: ${status[human]}"
log "    Mouse PAB Vascular EC: ${status[PAB]}"
log "    Mouse TAC Vascular EC: ${status[TAC]}"
log "=========================================="
log "  (exit codes: 0=ok, non-zero=fail, 'skip'=skipped via SKIP_* env)"
log "  Results: $BASE/results_scenic_*_vascular_seed*/"
