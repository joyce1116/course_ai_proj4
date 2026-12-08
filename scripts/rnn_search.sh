#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"

export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"
SEARCH_DIR="${SEARCH_DIR:-outputs/rnn_search}"

learning_rates=(3e-4 5e-4 1e-3 2e-3)
dropouts=(0.1 0.2 0.3 0.4)
batch_sizes=(64 128 256)
weight_decays=(0 1e-6 1e-5 1e-4)

group_id=0
failed_groups=0
for learning_rate in "${learning_rates[@]}"; do
    for dropout in "${dropouts[@]}"; do
        for batch_size in "${batch_sizes[@]}"; do
            for weight_decay in "${weight_decays[@]}"; do
                group_id=$((group_id + 1))
                printf '\n[%03d/192] lr=%s dropout=%s batch_size=%s weight_decay=%s\n' \
                    "$group_id" "$learning_rate" "$dropout" "$batch_size" "$weight_decay"
                # Foreground process only: one group at a time, always on GPU 0.
                # FP32 is enforced by the shared PyTorch training code.
                if "$PYTHON_BIN" -m seq2seq.search \
                    --config configs/rnn.json \
                    --group-id "$group_id" \
                    --search-dir "$SEARCH_DIR" \
                    --learning-rate "$learning_rate" \
                    --dropout "$dropout" \
                    --batch-size "$batch_size" \
                    --weight-decay "$weight_decay" \
                    --model rnn \
                    --embedding-dim 256 \
                    --hidden-size 256 \
                    --num-layers 2 \
                    --seed 42 \
                    --teacher-forcing-ratio 1.0 \
                    --max-grad-norm 1.0 \
                    --epochs 50 \
                    --patience 8 \
                    --eval-batch-size 128 \
                    --max-new-tokens 100 \
                    --min-freq 2 \
                    --adam-beta1 0.9 \
                    --adam-beta2 0.999 \
                    --adam-eps 1e-8 \
                    --num-workers 0 \
                    --fixed-sample-count 0 \
                    --deterministic \
                    --gpus 0 \
                    --data-source local \
                    --data-dir "$DATA_DIR" \
                    --cache-dir "$CACHE_DIR"; then
                    :
                else
                    code=$?
                    case "$code" in
                        130|143) exit "$code" ;;
                        2) printf 'Search stopped: shared setup or existing-result conflict.\n' >&2; exit 2 ;;
                        *) failed_groups=$((failed_groups + 1)); printf 'Group %04d failed; continuing.\n' "$group_id" >&2 ;;
                    esac
                fi
            done
        done
    done
done
printf '\nSearch finished: %d groups; failed this invocation: %d. Results: %s\n' \
    "$group_id" "$failed_groups" "$SEARCH_DIR"
if ((failed_groups > 0)); then
    exit 1
fi
