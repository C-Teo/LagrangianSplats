#!/usr/bin/env bash
#
# Stage 2 on one held-out ScalarReal baseline: the three runs of ref plan step 4, with the
# recommended settings (README, "Stage 2") and the GT-free beta range of that scene.
#
#   bash scripts/run_scalarreal_stage2.sh <stage1 run dir> <tag> <beta lo> <beta hi>
#   ARMS="chain" bash scripts/run_scalarreal_stage2.sh log/stage1/orig_lam0.1_heldout_sreal/seed0_<ts> s0 0.005 0.045
#
# ARMS (default all three, in this order):
#   chain      whole sequence, frames 0-28 in chained 10-frame windows   (reconstruction, images)
#   forecast   fit frames 0-10, predict 11-28 without their images, beta learned in the range
#   beta0      the forecast with beta fixed at 0 (is buoyancy needed?)
# There is no "beta = GT" arm: ScalarReal has no GT.
#
# The initial beta is the geometric mean of the range. Outputs go to
# results/scalarreal/stage2_<arm>_heldout_<tag>/. The density scale stays ScalarSyn's (1.3e7, the
# trainer default): without GT it cannot be calibrated, so beta is in ScalarSyn's density units.
#
# Two views (analysis/sparse_views.py builds data/smoke/scalarreal_2v_<pair>/):
#   real   a Stage 1 baseline trained on the 2-view folder (configs/scenes/scalarreal_2v_*_stage1.py);
#          Stage 2 reads that folder from its args.json, nothing else to set.
#   cheap  a 4-view baseline with DATA_DIR=data/smoke/scalarreal_2v_<pair>: Stage 2 fits only those
#          two views (Stage 1's Gaussians still saw all four). Use a tag that says so, e.g. s0_cheap_c00c02.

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
import json, re, sys
a = json.load(open(sys.argv[1]))
if re.fullmatch(r"data/smoke/scalarreal(_2v_c\d\dc\d\d)?", str(a.get("datadir"))) is None:
    sys.exit(sys.argv[1] + " is not a ScalarReal run (datadir " + str(a.get("datadir")) + ")")
if a.get("use_test_in_training") is not False:
    sys.exit(sys.argv[1] + " saw the test camera in training (need a held-out baseline)")
' "$BASELINE/args.json" || exit 2
DATA_ARGS=()
if [[ -n "${DATA_DIR:-}" ]]; then
  [[ "$DATA_DIR" =~ ^data/smoke/scalarreal_2v_c[0-9]{2}c[0-9]{2}$ && -f "$DATA_DIR/sparse_views.json" ]] \
    || { echo "DATA_DIR must be a folder made by analysis/sparse_views.py (data/smoke/scalarreal_2v_cNNcNN)" >&2; exit 2; }
  DATA_ARGS=(--data-dir "$DATA_DIR")
fi
MID=$(uv run --no-sync python -I -c 'import math, sys; lo, hi = map(float, sys.argv[1:]); 0 < lo < hi or sys.exit("need 0 < beta lo < beta hi"); print(f"{math.sqrt(lo * hi):.6g}")' "$LO" "$HI") || exit 2

ARMS=${ARMS:-"chain forecast beta0"}
COMMON=(--baseline "$BASELINE" --start 0 --epochs 120 --substeps 6 --max-cfl 0.5 --lr 0.2
        --torque-inside-only --stretch-rate-max 1.0 --gamma-clip 85
        --init-circulation zero --learn-initial --initial-lr 0.01 --initial-decay 3.0
        --fill-missing-inflow --appearance-drift 100)
mkdir -p results/scalarreal
for arm in $ARMS; do
  case "$arm" in
    chain)    extra=(--frames 28 --chain 10 --beta "$MID" --beta-range "$LO" "$HI") ;;
    forecast) extra=(--frames 10 --predict 18 --beta "$MID" --beta-range "$LO" "$HI") ;;
    beta0)    extra=(--frames 10 --predict 18 --beta 0 --fix-beta) ;;
    *) echo "unknown arm: $arm" >&2; exit 2 ;;
  esac
  out=results/scalarreal/stage2_${arm}_heldout_${TAG}
  echo "=== $arm $TAG -> $out ($(date +%T))"
  uv run --no-sync python -m vortex_gaussians.train_vortex "${COMMON[@]}" "${DATA_ARGS[@]}" "${extra[@]}" --out "$out" \
    > "$out.log" 2>&1 || { echo "    $arm failed, see $out.log" >&2; exit 1; }
  tail -n 2 "$out.log" | sed 's/^/    /'
done
echo "=== done $(date +%T)"
