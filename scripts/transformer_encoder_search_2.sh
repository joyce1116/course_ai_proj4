#!/usr/bin/env bash
# Supplementary paired grid: local 10 groups, then relative 10 groups, GPU 0.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"

# learning_rate dropout weight_decay; group IDs are array indices + 1.
# 1-8: lr -> dropout -> weight_decay. 9-10: low/high-dropout probes.
configurations=(
    "0.0003 0.2 0"
    "0.0003 0.2 3e-5"
    "0.0003 0.3 0"
    "0.0003 0.3 3e-5"
    "0.0005 0.2 0"
    "0.0005 0.2 3e-5"
    "0.0005 0.3 0"
    "0.0005 0.3 3e-5"
    "0.0005 0.1 0.0001"
    "0.0005 0.4 0.0001"
)
total_groups=$((${#configurations[@]} * 2))
processed_groups=0
failed_groups=0
for variant in local relative; do
    search_dir="outputs/transformer_${variant}_search_2"
    for index in "${!configurations[@]}"; do
        group_id=$((index + 1))
        processed_groups=$((processed_groups + 1))
        read -r learning_rate dropout weight_decay <<< "${configurations[$index]}"
        printf '\n[%02d/%02d] %s group=%02d lr=%s dropout=%s decay=%s\n' \
            "$processed_groups" "$total_groups" "$variant" "$group_id" "$learning_rate" "$dropout" "$weight_decay"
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
printf '\nSupplementary search finished: %d groups; failures: %d.\n' "$processed_groups" "$failed_groups"
if ((failed_groups > 0)); then
    exit 1
fi
