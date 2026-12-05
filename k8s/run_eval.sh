#!/bin/sh
# Entry point for the Kubernetes Job. Each pod of the Indexed Job picks one model from $MODELS
# by its completion index, runs the single-turn and multi-turn evals, and compares both against
# the committed baselines. A regression makes compare_baseline.py exit 1, which fails the pod,
# so `kubectl get jobs` shows which model regressed.
set -u
INDEX="${JOB_COMPLETION_INDEX:-0}"
MODEL=$(echo "$MODELS" | tr ' ' '\n' | sed -n "$((INDEX + 1))p")
if [ -z "$MODEL" ]; then
  echo "No model at index $INDEX in MODELS='$MODELS'"; exit 2
fi
NAME=$(echo "$MODEL" | sed 's#/#__#g; s#:#_#g')
BASE=$(echo "${BASELINE:-$MODEL}" | sed 's#/#__#g; s#:#_#g')
echo "=== pod $INDEX: model=$MODEL baseline=$BASE ==="

python scripts/run_evals.py --models "$MODEL" --delay "${DELAY:-0}" || exit 3
python scripts/run_conversations.py --models "$MODEL" --delay "${DELAY:-0}" || exit 3

STATUS=0
echo; echo "--- single-turn vs baseline ---"
python scripts/compare_baseline.py "baselines/$BASE.json" "results/$NAME.json" \
  --report /tmp/single.md || STATUS=1
echo; echo "--- multi-turn vs baseline ---"
if [ -f "baselines/conversations/$BASE.json" ]; then
  python scripts/compare_baseline.py "baselines/conversations/$BASE.json" \
    "results/conversations/$NAME.json" --report /tmp/conv.md || STATUS=1
else
  echo "(no conversation baseline for $BASE, skipped)"
fi
exit $STATUS
