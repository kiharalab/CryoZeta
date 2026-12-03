#!/usr/bin/env bash
# Run both contemporary inference arms on one allocated GPU.
set -euo pipefail

run=${1:?benchmark run directory}
entry=${2:?panel entry ID}
input=${3:-$run/inputs/$entry/input.json}
detected=${4:-$run/detected}
source_dir=$run/source
export PATH="$HOME/.pixi/bin:$PATH"
export CRYOZETA_ASSETS_DIR=${CRYOZETA_ASSETS_DIR:?checkpoint directory}
export TRITON_CACHE_DIR="$run/triton"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$source_dir"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
printf 'Revision: %s\n' "$(git rev-parse HEAD)"

flock "$run/install.lock" pixi install --locked -e default
if [[ ! -s "$input" ]]; then
    pdb=${entry#*_}
    pixi run --locked --as-is -e default python scripts/prepare_support_points_panel.py \
        "$run" "${CRYOASTRA_PROJECT_DIR:?project MSA directory}" "${pdb^^}"
fi
test -s "$input"
if [[ ! -s "$detected/$entry/CryoZeta-Detection/$entry.pt" ]]; then
    pixi run --locked --as-is -e default cryozeta-detection json-run "$input" "$detected" \
        --device cuda --checkpoint-path "$CRYOZETA_ASSETS_DIR/cryozeta-detection-v0.0.1.safetensors"
fi
test -s "$detected/$entry/CryoZeta-Detection/$entry.pt"
read -r -a arms <<< "${CRYOZETA_BENCH_ARMS:-optimized pytorch}"
for arm in "${arms[@]}"; do
    output=$run/results/$entry/$arm
    mkdir -p "$output"
    status=0
    pixi run --locked --as-is -e default python -u scripts/benchmark_support_points.py "$arm" \
        --seeds 101 --model.N_cycle 1 --sample_diffusion.N_sample 5 \
        --sample_diffusion.N_step 20 --data.num_dl_workers 0 \
        --load_checkpoint_path "$CRYOZETA_ASSETS_DIR/cryozeta-v0.0.1.safetensors" \
        --dump_dir "$output" --em_file_dir "$detected" --input_json_path "$input" \
        --use_interpolation false --infer_setting.use_confidence_head false \
        --support_point_ratio 0.9 --overwrite true > "$output/inference.log" 2>&1 || status=$?
    prediction=$output/$entry/CryoZeta
    if [[ ! -s "$prediction/saved_data/scores.csv" ]] ||
        [[ ! -d "$prediction/seed_101/predictions" ]] ||
        [[ $(find "$prediction/seed_101/predictions" -type f -name '*.cif' | wc -l) -lt 5 ]]; then
        if grep -qiE 'cuda out of memory|CUDA error: out of memory|OutOfMemoryError' "$output/inference.log" "$prediction/ERR/$entry.txt" 2>/dev/null; then
            echo CUDA_OOM > "$output/status"
        else
            echo "FAILED process_exit=$status" > "$output/status"
        fi
    elif [[ $status -ne 0 ]]; then
        echo "FAILED process_exit=$status" > "$output/status"
    else
        echo COMPLETED > "$output/status"
    fi
    printf '%s %s %s\n' "$entry" "$arm" "$(<"$output/status")"
done
