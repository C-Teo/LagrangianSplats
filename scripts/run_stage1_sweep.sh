#!/usr/bin/env bash
#
# Plan 1, section 2.4: lambda_nse sweep for the three momentum priors on ScalarSyn.
#
#   bash scripts/run_stage1_sweep.sh                 # seed 0, all 9 runs (~7 h on an RTX 4070 laptop)
#   SEEDS="0 1 2" bash scripts/run_stage1_sweep.sh   # more seeds
#   MODES="orig_fixed boussinesq" LAMBDAS="0.1" bash scripts/run_stage1_sweep.sh
#   # Test view held out (fair reconstruction comparison), runs named <mode>_lam<lambda>_heldout:
#   MODES=orig LAMBDAS="0.1" SEEDS="0 1" SUFFIX=_heldout \
#     EXTRA_SET="use_test_in_training=False" bash scripts/run_stage1_sweep.sh
#
# CONFIG: scene config (default configs/scenes/scalarsyn_stage1.py).
# EXTRA_SET: space-separated KEY=VALUE overrides passed as extra --set arguments (values
# without spaces). SUFFIX: appended to <mode>_lam<lambda> in the run name.
#
# Each run writes log/stage1/<mode>_lam<lambda>/seed<seed>_<timestamp>/ with args.json
# (fully resolved settings), momentum_prior.json (beta/nu per window) and metrics.txt.
# Runs execute one after another; a failed run is reported and the sweep continues.
#
# Disk: a full run writes ~12 GB, mostly intermediate Gaussian snapshots. After each run
# that finishes cleanly, scripts/prune_run.py deletes those (~5 GB left per run; see its
# docstring for exactly what is kept). Failed runs are left untouched. PRUNE=0 disables it.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODES=${MODES:-"orig orig_fixed boussinesq"}
LAMBDAS=${LAMBDAS:-"0.01 0.1 1.0"}
SEEDS=${SEEDS:-"0"}
PRUNE=${PRUNE:-1}
EXTRA_SET=${EXTRA_SET:-""}
SUFFIX=${SUFFIX:-""}
[[ "$SUFFIX" =~ ^[A-Za-z0-9_.-]*$ ]] || { echo "SUFFIX may only use letters, digits, _ . -" >&2; exit 2; }
extra_args=()
read -ra extra_items <<< "$EXTRA_SET"   # split on whitespace only, no globbing
for kv in "${extra_items[@]}"; do
  [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*=[^[:space:]]+$ ]] || { echo "Bad EXTRA_SET item: $kv" >&2; exit 2; }
  extra_args+=(--set "$kv")
done
CONFIG=${CONFIG:-configs/scenes/scalarsyn_stage1.py}   # e.g. configs/scenes/scalarreal_stage1.py
[[ -f "$CONFIG" && "$CONFIG" == configs/scenes/*.py ]] || { echo "CONFIG must be a file under configs/scenes/" >&2; exit 2; }
mkdir -p log/stage1
SUMMARY=log/stage1/sweep_$(date +%Y-%m-%d_%H-%M-%S).txt

for seed in $SEEDS; do
  for mode in $MODES; do
    for lam in $LAMBDAS; do
      name="stage1/${mode}_lam${lam}${SUFFIX}/seed${seed}"
      echo "=== $name ($(date +%H:%M:%S))" | tee -a "$SUMMARY"
      start=$(date +%s)
      # boussinesq_fixbeta: Boussinesq loss with beta held at beta_init (the GT fit), not learned.
      case "$mode" in
        boussinesq_fixbeta) mode_args=(--set "momentum_mode='boussinesq'" --set "fit_beta=False") ;;
        *)                  mode_args=(--set "momentum_mode='$mode'") ;;
      esac
      uv run --no-sync python main.py --configs "$CONFIG" \
        "${mode_args[@]}" --set "lambda_nse=$lam" --set "fix_seed=$seed" "${extra_args[@]}" \
        --set "expname='$name'" > "log/stage1/$(echo "$name" | tr / _).log" 2>&1
      rc=$?
      echo "    exit $rc after $(( $(date +%s) - start ))s" | tee -a "$SUMMARY"
      if [[ "$PRUNE" == 1 && $rc -eq 0 ]]; then
        run_dir=$(ls -dt "log/${name}"_* 2>/dev/null | head -1)
        if [[ -n "$run_dir" ]]; then
          .venv/bin/python -I scripts/prune_run.py "$run_dir" --apply 2>&1 | sed 's/^/    /' | tee -a "$SUMMARY"
        fi
      fi
    done
  done
done
echo "Summary: $SUMMARY"
