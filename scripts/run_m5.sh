#!/usr/bin/env bash
# End-to-end run on Apple silicon:
#   data -> memory/speed probe -> zero-shot baseline -> LoRA training -> calibration -> benchmark.
#   PROFILE=quick    ./scripts/run_m5.sh     (pipeline check, ~2 h on an M5 Max with a shared GPU)
#   PROFILE=medium   ./scripts/run_m5.sh     (Spanish-focused overnight run, ~6M tokens)
#   PROFILE=standard ./scripts/run_m5.sh     (full mix, ~18M tokens)
# Interrupted? Run the same command again: training continues from the newest checkpoint in $RUN
# (RESUME=0 starts over). Finished steps are not repeated: the baseline is reused when its
# results.json exists, and a finished adapter is not retrained.
# Memory: every step aborts if MLX peak memory passes 60% of RAM (override with WDM_MAX_GB=<GB>).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
PROFILE="${PROFILE:-quick}"
RUN="${RUN:-runs/wdm-4b-${PROFILE}}"
DATA="${DATA:-data-${PROFILE}}"
BENCH="${BENCH:-bench-data}"
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-1.0}"
BATCH_TOKENS="${BATCH_TOKENS:-4096}"
SAVE_EVERY="${SAVE_EVERY:-250}"
RESUME="${RESUME:-1}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
BASE_OUT="runs/baseline-$(basename "$MODEL")"
mkdir -p "$RUN"
T0=$(date +%s)
stamp() { echo "[$(date '+%H:%M:%S')] $*"; }

# Keep the Mac awake for as long as this script runs (macOS only; display may still sleep).
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -ims -w $$ &
  stamp "caffeinate active: the Mac will not idle-sleep during this run (keep it on power)"
fi
RESUME_FLAG=""
if [ "$RESUME" = "1" ]; then RESUME_FLAG="--resume"; fi

stamp "== 1/6 build data (profile=$PROFILE)"
python -m wdm.data.build --profile "$PROFILE" --out "$DATA" --bench "$BENCH" --cache .cache | tee "$RUN/build.log"

stamp "== 2/6 memory and speed probe (a few training steps on the longest and the widest batches; downloads $MODEL on first use)"
python -m wdm.train_mlx --model "$MODEL" --data "$DATA" --batch-tokens "$BATCH_TOKENS" --probe 3 | tee "$RUN/probe.log"

if [ "$SKIP_BASELINE" != "1" ] && [ ! -f "$BASE_OUT/results.json" ]; then
  stamp "== 3/6 zero-shot baseline of $MODEL"
  python -m wdm.evaluate --bench "$BENCH" --model "$MODEL" --out "$BASE_OUT" | tee "$RUN/baseline.log"
fi

stamp "== 4/6 LoRA training"
python -m wdm.train_mlx --model "$MODEL" --data "$DATA" --out "$RUN" --lr "$LR" --epochs "$EPOCHS" \
  --batch-tokens "$BATCH_TOKENS" --save-every "$SAVE_EVERY" $RESUME_FLAG | tee -a "$RUN/train.log"

stamp "== 5/6 calibration"
python -m wdm.calibrate --model "$MODEL" --adapter "$RUN" --data "$DATA/calib.jsonl" | tee "$RUN/calibrate.log"

stamp "== 6/6 benchmark"
python -m wdm.evaluate --bench "$BENCH" --model "$MODEL" --adapter "$RUN" --out "$RUN/eval" | tee "$RUN/eval.log"

echo
stamp "total $(( ($(date +%s) - T0) / 60 )) min"
echo "Done. Results: $RUN/eval/results.md   Baseline: $BASE_OUT/results.md"
echo "Serve:  python -m wdm.server --model $MODEL --adapter $RUN --port 8017"
