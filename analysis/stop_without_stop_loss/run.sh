#!/usr/bin/env bash
# Run from the repository root with the BayesianBrain environment active.
set -euo pipefail
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_fit() {
    local monkey=$1 group=$2 seed=$3
    local dir="data/fits/belief_search_no_stop/${monkey}_${group}/seed_${seed}"
    mkdir -p "$dir"
    echo "$(date -Is) $dir"
    python -u -m analysis.stop_without_stop_loss.fit "$monkey" "$group" --seed "$seed" >> "$dir/training.log" 2>&1
}
export -f run_fit
case "${1:-primary}" in
primary) seeds=(1234); groups=(low c1 no_mask);;
replicate) seeds=(1235 1236); groups=(low c1);;
*) echo "usage: bash $0 [primary|replicate]" >&2; exit 2;;
esac
for seed in "${seeds[@]}"; do
    for group in "${groups[@]}"; do
        for monkey in xixi yaya; do echo "$monkey $group $seed"; done
    done
done | xargs -P3 -n3 bash -ec 'run_fit "$@"' _
