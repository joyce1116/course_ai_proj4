#!/usr/bin/env bash
# Shared paired grid; one foreground Python process per group, always GPU 0.
set -euo pipefail
MODEL="${1:?Pass rnn_attention or rnn_coverage}"
case "$MODEL" in
    rnn_attention|rnn_coverage) ;;
    *) printf 'Unsupported model: %s\n' "$MODEL" >&2; exit 2 ;;
esac
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"
SEARCH_DIR="outputs/${MODEL}_search"

learning_rates=(0.0005 0.001 0.002)
dropouts=(0.3 0.4 0.5)
batch_sizes=(32 64)
weight_decays=(1e-6 1e-5 1e-4)
total_groups=$((${#learning_rates[@]} * ${#dropouts[@]} * ${#batch_sizes[@]} * ${#weight_decays[@]}))
group_id=0
failed_groups=0
for learning_rate in "${learning_rates[@]}"; do
    for dropout in "${dropouts[@]}"; do
        for batch_size in "${batch_sizes[@]}"; do
            for weight_decay in "${weight_decays[@]}"; do
                group_id=$((group_id + 1))
                printf '\n[%02d/%02d] %s lr=%s dropout=%s batch=%s decay=%s\n' \
                    "$group_id" "$total_groups" "$MODEL" "$learning_rate" "$dropout" "$batch_size" "$weight_decay"
                if "$PYTHON_BIN" -m seq2seq.search \
                    --config "configs/${MODEL}.json" --model "$MODEL" --lean-search \
                    --group-id "$group_id" --search-dir "$SEARCH_DIR" \
                    --learning-rate "$learning_rate" --dropout "$dropout" \
                    --batch-size "$batch_size" --weight-decay "$weight_decay" \
                    --embedding-dim 256 --hidden-size 256 --num-layers 2 --attention-dim 128 \
                    --epochs 80 --patience 8 --seed 42 --teacher-forcing-ratio 1.0 \
                    --max-grad-norm 1.0 --eval-batch-size 128 --max-new-tokens 100 \
                    --fixed-sample-count 0 --gpus 0 --data-source local \
                    --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR"; then
                    :
                else
                    code=$?
                    case "$code" in
                        130|143) exit "$code" ;;
                        2) printf 'Search stopped: incompatible configuration or output directory.\n' >&2; exit 2 ;;
                        *) failed_groups=$((failed_groups + 1)); printf 'Group %04d failed; continuing.\n' "$group_id" >&2 ;;
                    esac
                fi
            done
        done
    done
done
printf '\nSearch finished: %d groups; failures: %d. Results: %s\n' "$group_id" "$failed_groups" "$SEARCH_DIR"
if ((failed_groups > 0)); then
    exit 1
fi
