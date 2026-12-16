#!/usr/bin/env bash
#
# Stage 2 on one held-out Biplume baseline: the runs of ref plan step 4, with the recommended
# settings (README, "Stage 2") and the GT-free beta range of that scene.
#
#   bash scripts/run_biplume_stage2.sh <stage1 run dir> <tag> <beta lo> <beta hi>
#   ARMS="chain" bash scripts/run_biplume_stage2.sh log/stage1/orig_lam0.1_heldout_biplume/seed0_<ts> s0 0.005 0.045
#   BETA_GT=0.01 ARMS=betagt bash scripts/run_biplume_stage2.sh ...
#
# ARMS (default "chain forecast beta0", plus betagt when BETA_GT is set):
#   chain      whole sequence, frames 0-28 in chained 10-frame windows   (velocity + images)
#   forecast   fit frames 0-10, predict 11-28 without their images, beta learned in the range
#   beta0      the forecast with beta fixed at 0 (is buoyancy needed?)
#   betagt     the forecast with beta fixed at BETA_GT (the GT fit, in Stage 2 density units)
#
# The initial beta is the geometric mean of the range. Outputs go to
# results/biplume/stage2_<arm>_heldout_<tag>/. Biplume's Stage 1 adds no inflow smoke
# (inflow_ratio 0), so --fill-missing-inflow has nothing to fill; it is kept for the common flags.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[[ $# -eq 4 ]] || { sed -n '4,6p' "$0" >&2; exit 2; }
BASELINE=$1 TAG=$2 LO=$3 HI=$4
[[ -f "$BASELINE/args.json" ]] || { echo "no args.json in $BASELINE" >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "TAG may only use letters, digits, _ . -" >&2; exit 2; }
num='^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$'
[[ "$LO" =~ $num && "$HI" =~ $num ]] || { echo "beta range must be two positive numbers" >&2; exit 2; }
# Top-level keys are the resolved settings the code reads (OptimizationParams holds the config's
# own default, which --set does not change), so parse the JSON rather than grep it.
uv run --no-sync python -I -c '
import json, sys
a = json.load(open(sys.argv[1]))
if a.get("datadir") != "data/smoke/biplume":
    sys.exit(sys.argv[1] + " is not a Biplume run (datadir " + str(a.get("datadir")) + ")")
if a.get("use_test_in_training") is not False:
    sys.exit(sys.argv[1] + " saw the test camera in training (need a held-out baseline)")
' "$BASELINE/args.json" || exit 2
MID=$(uv run --no-sync python -I -c 'import math, sys; lo, hi = map(float, sys.argv[1:]); 0 < lo < hi or sys.exit("need 0 < beta lo < beta hi"); print(f"{math.sqrt(lo * hi):.6g}")' "$LO" "$HI") || exit 2

BETA_GT=${BETA_GT:-}
if [[ -n "$BETA_GT" ]]; then
  [[ "$BETA_GT" =~ $num ]] || { echo "BETA_GT must be a positive number" >&2; exit 2; }
  ARMS=${ARMS:-"chain forecast beta0 betagt"}
else
  ARMS=${ARMS:-"chain forecast beta0"}
fi
COMMON=(--baseline "$BASELINE" --start 0 --epochs 120 --substeps 6 --max-cfl 0.5 --lr 0.2
        --torque-inside-only --stretch-rate-max 1.0 --gamma-clip 85
        --init-circulation zero --learn-initial --initial-lr 0.01 --initial-decay 3.0
        --fill-missing-inflow --appearance-drift 100)
mkdir -p results/biplume
for arm in $ARMS; do
  case "$arm" in
    chain)    extra=(--frames 28 --chain 10 --beta "$MID" --beta-range "$LO" "$HI") ;;
    forecast) extra=(--frames 10 --predict 18 --beta "$MID" --beta-range "$LO" "$HI") ;;
    beta0)    extra=(--frames 10 --predict 18 --beta 0 --fix-beta) ;;
    betagt)   [[ -n "$BETA_GT" ]] || { echo "betagt needs BETA_GT" >&2; exit 2; }
              extra=(--frames 10 --predict 18 --beta "$BETA_GT" --fix-beta) ;;
    *) echo "unknown arm: $arm" >&2; exit 2 ;;
  esac
  out=results/biplume/stage2_${arm}_heldout_${TAG}
  echo "=== $arm $TAG -> $out ($(date +%T))"
  uv run --no-sync python -m vortex_gaussians.train_vortex "${COMMON[@]}" "${extra[@]}" --out "$out" \
    > "$out.log" 2>&1 || { echo "    $arm failed, see $out.log" >&2; exit 1; }
  tail -n 2 "$out.log" | sed 's/^/    /'
done
echo "=== done $(date +%T)"
