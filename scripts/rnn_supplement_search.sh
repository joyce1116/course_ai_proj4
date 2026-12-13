#!/usr/bin/env bash
# Round 2: Attention 10 groups, Coverage the same 10 groups, then RNN 1 group.
# One fresh Python process per group; the shared engine handles resume/selection.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"

export CUDA_VISIBLE_DEVICES=0
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/multi30k}"
CACHE_DIR="${CACHE_DIR:-.cache/huggingface}"

# Ordered rows: learning_rate dropout batch_size. Array index + 1 is group_id.
# Excluded: (0.002, 0.4, 64) and (0.002, 0.5, 64).
configurations=(
    "0.002 0.4 128"
    "0.002 0.5 128"
    "0.002 0.6 64"
    "0.002 0.6 128"
    "0.003 0.4 64"
    "0.003 0.4 128"
    "0.003 0.5 64"
    "0.003 0.5 128"
    "0.003 0.6 64"
    "0.003 0.6 128"
)

total_groups=$((${#configurations[@]} * 2 + 1))
processed_groups=0
failed_groups=0

run_group() {
    local model="$1" search_dir="$2" group_id="$3"
    local learning_rate="$4" dropout="$5" batch_size="$6"
    processed_groups=$((processed_groups + 1))
    printf '\n[%02d/%02d] %s group=%02d lr=%s dropout=%s batch=%s decay=1e-5\n' \
        "$processed_groups" "$total_groups" "$model" "$group_id" "$learning_rate" "$dropout" "$batch_size"

    if "$PYTHON_BIN" -m seq2seq.search \
        --config "configs/${model}.json" --model "$model" --lean-search \
        --group-id "$group_id" --search-dir "$search_dir" --output-root "$search_dir" \
        --learning-rate "$learning_rate" --dropout "$dropout" --batch-size "$batch_size" \
        --weight-decay 1e-5 --embedding-dim 256 --hidden-size 256 \
        --num-layers 2 --attention-dim 128 --epochs 80 --patience 8 --seed 42 \
        --teacher-forcing-ratio 1.0 --max-grad-norm 1.0 \
        --eval-batch-size 128 --max-new-tokens 100 \
        --min-freq 2 --num-workers 0 --fixed-sample-count 0 --deterministic \
        --gpus 0 --data-source local --data-dir "$DATA_DIR" --cache-dir "$CACHE_DIR"; then
        :
    else
        local code=$?
        case "$code" in
            130|143) exit "$code" ;;
            2) printf 'Stopped: incompatible configuration or existing results in %s.\n' "$search_dir" >&2; exit 2 ;;
            *)
                failed_groups=$((failed_groups + 1))
                printf '%s group %04d failed; continuing.\n' "$model" "$group_id" >&2
                ;;
        esac
    fi
}

for model in rnn_attention rnn_coverage; do
    search_dir="outputs/${model}_search_2"
    for index in "${!configurations[@]}"; do
        read -r learning_rate dropout batch_size <<< "${configurations[$index]}"
        run_group "$model" "$search_dir" "$((index + 1))" "$learning_rate" "$dropout" "$batch_size"
    done
done

# Existing rnn_search and rnn_search_2 results stay separate from this one trial.
run_group rnn "outputs/rnn_search_3" 1 0.002 0.4 16

printf '\nSupplementary search finished: %d groups; failures: %d.\n' "$processed_groups" "$failed_groups"
if ((failed_groups > 0)); then
    exit 1
fi
