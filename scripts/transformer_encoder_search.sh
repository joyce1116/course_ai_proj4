#!/usr/bin/env bash
# Sequential local/relative grids; each group is a fresh GPU-0 process.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"
learning_rates=(0.0003 0.0005 0.001)
dropouts=(0.2 0.3)
weight_decays=(0.0001 0.0003)
processed_groups=0
failed_groups=0
for variant in local relative; do
    search_dir="outputs/transformer_${variant}_search"
    group_id=0
    for learning_rate in "${learning_rates[@]}"; do
        for dropout in "${dropouts[@]}"; do
            for weight_decay in "${weight_decays[@]}"; do
                group_id=$((group_id + 1))
                processed_groups=$((processed_groups + 1))
                printf '\n[%02d/24] %s group=%02d lr=%s dropout=%s decay=%s\n' \
                    "$processed_groups" "$variant" "$group_id" "$learning_rate" "$dropout" "$weight_decay"
                if "$PYTHON_BIN" -m seq2seq.search \
                    --config "configs/transformer_${variant}.json" --model transformer \
                    --encoder-variant "$variant" --lean-search --group-id "$group_id" \
                    --search-dir "$search_dir" --output-root "$search_dir" \
                    --learning-rate "$learning_rate" --dropout "$dropout" --weight-decay "$weight_decay" \
                    --batch-size 64 --eval-batch-size 128 --epochs 80 --patience 8 --seed 42 \
                    --embedding-dim 256 --num-layers 2 --nhead 4 --dim-feedforward 256 \
                    --activation relu --no-norm-first --bias \
                    --local-dim 128 --local-num-heads 4 --local-kernel-sizes '3,5' --relative-max-distance 16 \
                    --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 \
                    --teacher-forcing-ratio 1.0 --max-grad-norm 1.0 --max-new-tokens 100 \
                    --fixed-sample-count 0 --deterministic --gpus 0 \
                    --data-source local --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR"; then
                    :
                else
                    code=$?
                    case "$code" in
                        130|143) exit "$code" ;;
                        2) printf 'Stopped: incompatible configuration or results in %s.\n' "$search_dir" >&2; exit 2 ;;
                        *) failed_groups=$((failed_groups + 1)); printf '%s group %04d failed; continuing.\n' "$variant" "$group_id" >&2 ;;
                    esac
                fi
            done
        done
    done
done
printf '\nSearch finished: %d groups; failures: %d.\n' "$processed_groups" "$failed_groups"
if ((failed_groups > 0)); then
    exit 1
fi
