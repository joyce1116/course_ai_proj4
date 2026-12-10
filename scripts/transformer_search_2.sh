#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"

export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"
SEARCH_DIR="outputs/transformer_search_2"

learning_rates=(0.0005 0.001 0.002)
weight_decays=(0.0001 0.0003 0.001)
batch_sizes=(32 64)
dropout=0.2
total_groups=$((${#learning_rates[@]} * ${#weight_decays[@]} * ${#batch_sizes[@]}))

group_id=0
failed_groups=0
for learning_rate in "${learning_rates[@]}"; do
    for weight_decay in "${weight_decays[@]}"; do
        for batch_size in "${batch_sizes[@]}"; do
            group_id=$((group_id + 1))
            printf '\n[%02d/%02d] lr=%s weight_decay=%s batch_size=%s dropout=%s\n' \
                "$group_id" "$total_groups" "$learning_rate" "$weight_decay" "$batch_size" "$dropout"
            if "$PYTHON_BIN" -m seq2seq.search \
                --config configs/transformer.json \
                --model transformer \
                --group-id "$group_id" \
                --search-dir "$SEARCH_DIR" \
                --record-epochs \
                --learning-rate "$learning_rate" \
                --weight-decay "$weight_decay" \
                --batch-size "$batch_size" \
                --dropout "$dropout" \
                --epochs 80 \
                --patience 8 \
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
printf '\nSearch finished: %d groups; failed this invocation: %d. Results: %s\n' \
    "$group_id" "$failed_groups" "$SEARCH_DIR"
if ((failed_groups > 0)); then
    exit 1
fi
