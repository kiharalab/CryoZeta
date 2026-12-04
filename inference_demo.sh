#!/usr/bin/env bash
# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Modifications Copyright 2026 KiharaLab, Purdue University.
#
# This file is included in a GPLv3-licensed project. The original
# code remains under Apache 2.0; the combined work is distributed
# under GPLv3.
set -e

# ── Usage ─────────────────────────────────────────────────────────────────────
usage() {
    cat <<'USAGE'
Usage: inference_demo.sh [OPTIONS]

Run CryoZeta inference pipeline (detection → structure prediction → combine).

Options:
  -e, --env ENV       Pixi environment name (default, cu12, dev, dev-cu12)
                      or CUDA major version (12 or 13).
                      Overrides auto-detection and PIXI_ENV / CRYOZETA_CUDA.
  -g, --gpu IDS       Comma-separated GPU device IDs (e.g. "0", "0,1").
                      Default: 0
  -i, --input-json    Input JSON file. Default: CryoZeta example JSON.
  -o, --output-dir    Output directory. Default: PROJECT_ROOT/output/example
  -m, --mode MODE     One of: combined, cryozeta, cryozeta-interpolate.
  --checkpoint PATH   CryoZeta checkpoint path.
  --interp-checkpoint PATH
                      CryoZeta-Interpolate checkpoint path.
  --mask-filter       Filter predicted structures with a density-support mask:
                      voxels at the author-recommended contour level are
                      Gaussian-blurred and re-thresholded (Li) to build the
                      mask; predicted residues outside it are removed from
                      the output structures.
  --seeds SEEDS       Inference seed (default: 101).
  --n-sample N        Diffusion samples (default: 5).
  --n-step N          Diffusion steps (default: 20).
  --n-cycle N         Model cycles (default: 10).
  --support-point-ratio R
                      Target EM support points per model token (default: 0.9).
  --num-select N      Number of results to combine (default: number of samples).
  --skip-detection    Reuse existing detection results.
  --skip-inference    Reuse existing inference results.
  --combine           Also combine results in single-model mode.
  --skip-combine      Skip result combination.
  --export-support-points
                      Opt-in export of detected and selected EM support points
                      as non-pickle mmCIF files for UI visualization.
  --save-map-predictions
                      Opt-in export of detection predicted probability maps
                      as MRC files for UI visualization.
  --overwrite         Re-run even if outputs already exist.
  -h, --help          Show this help message and exit.

Environment variables (lower priority than flags):
  PIXI_ENV            Pixi environment name (set by env_setup.sh activation).
  CRYOZETA_CUDA       CUDA major version shorthand (12 or 13).
  CRYOZETA_ASSETS_DIR Override the runtime assets directory.
  PIXI_PROJECT_ROOT   Override the project root used for defaults.
  CRYOZETA_PROGRESS   Set to 1 to emit machine-readable CZ_PROGRESS JSON lines.

Examples:
  sh inference_demo.sh                        # auto-detect everything
  sh inference_demo.sh -e cu12 -g 0           # CUDA 12, GPU 0
  sh inference_demo.sh --env 13 --gpu 2       # CUDA 13, GPU 2
  CRYOZETA_CUDA=12 sh inference_demo.sh -g 1  # CUDA 12 via env var, GPU 1
USAGE
}


# ── Parse command-line arguments ──────────────────────────────────────────────
cli_env=""
cli_gpu=""
cli_input_json=""
cli_output_dir=""
cli_mode=""
cli_checkpoint=""
cli_interp_checkpoint=""
cli_overwrite="false"
cli_mask_filter="false"
cli_export_support_points="false"
cli_save_map_predictions="false"
N_sample=5
N_step=20
N_cycle=10
support_point_ratio=0.9
seed=101
num_select=""
skip_detection=false
skip_inference=false
combine=""

while [ $# -gt 0 ]; do
    case "$1" in
        -e|--env)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_env="$2"; shift 2 ;;
        -g|--gpu)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_gpu="$2"; shift 2 ;;
        -i|--input-json)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_input_json="$2"; shift 2 ;;
        -o|--output-dir)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_output_dir="$2"; shift 2 ;;
        -m|--mode)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_mode="$2"; shift 2 ;;
        --checkpoint)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_checkpoint="$2"; shift 2 ;;
        --interp-checkpoint)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; usage; exit 1; }
            cli_interp_checkpoint="$2"; shift 2 ;;
        --seeds|--n-sample|--n-step|--n-cycle|--num-select|--support-point-ratio)
            [ -z "${2:-}" ] && { echo "ERROR: $1 requires an argument" >&2; exit 1; }
            case "$1" in
                --seeds) seed="$2" ;;
                --n-sample) N_sample="$2" ;;
                --n-step) N_step="$2" ;;
                --n-cycle) N_cycle="$2" ;;
                --support-point-ratio) support_point_ratio="$2" ;;
                --num-select) num_select="$2" ;;
            esac
            shift 2 ;;
        --skip-detection)
            skip_detection=true; shift ;;
        --skip-inference)
            skip_inference=true; shift ;;
        --combine)
            combine=true; shift ;;
        --skip-combine)
            combine=false; shift ;;
        --overwrite)
            cli_overwrite="true"; shift ;;
        --mask-filter)
            cli_mask_filter="true"; shift ;;
        --export-support-points)
            cli_export_support_points="true"; shift ;;
        --save-map-predictions)
            cli_save_map_predictions="true"; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "ERROR: unknown option '$1'" >&2; usage; exit 1 ;;
    esac
done

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PIXI_PROJECT_ROOT:-${SCRIPT_DIR}}"
. "$SCRIPT_DIR/scripts/detect_pixi_env.sh"
gpu_ids="${cli_gpu:-0}"
ASSETS_DIR="${CRYOZETA_ASSETS_DIR:-${PROJECT_ROOT}/assets}"

# ── Resolve pixi environment ─────────────────────────────────────────────────
# Priority: CLI flag > PIXI_ENV (from activation) > CRYOZETA_CUDA > auto-detect
if [ -n "$cli_env" ]; then
    PIXI_ENV="$(cuda_version_to_env "$cli_env")"
elif [ -n "${PIXI_ENV:-}" ]; then
    PIXI_ENV="$(cuda_version_to_env "$PIXI_ENV")"
elif [ -n "${CRYOZETA_CUDA:-}" ]; then
    PIXI_ENV="$(cuda_version_to_env "$CRYOZETA_CUDA")"
else
    PIXI_ENV="$(detect_pixi_env "$gpu_ids")"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Triton needs ptxas on PATH; Blackwell (sm_100+) requires CUDA 13+ ptxas
CONDA_PREFIX="${PROJECT_ROOT}/.pixi/envs/${PIXI_ENV}"
if [ -x "${CONDA_PREFIX}/bin/ptxas" ]; then
    export TRITON_PTXAS_PATH="${CONDA_PREFIX}/bin/ptxas"
    export TRITON_PTXAS_BLACKWELL_PATH="${CONDA_PREFIX}/bin/ptxas"
fi

PIXI_RUN=(pixi run --manifest-path "${PROJECT_ROOT}" --no-install --frozen -e "${PIXI_ENV}")

# Use the CUDA toolkit from the selected Pixi environment.
# shellcheck disable=SC2016 # Expand CONDA_PREFIX inside the selected environment.
PIXI_PREFIX="$("${PIXI_RUN[@]}" bash -c 'echo $CONDA_PREFIX')"
export CUDA_HOME="${PIXI_PREFIX}"

# ── Inference parameters ──────────────────────────────────────────────────────
mode="${cli_mode:-combined}"  # cryozeta, cryozeta-interpolate, or combined
num_select="${num_select:-$N_sample}"
overwrite="${cli_overwrite}"
use_mask_filter="${cli_mask_filter}"
export_support_points="${cli_export_support_points}"
if [ "$export_support_points" = "false" ]; then
    case "${CRYOZETA_EXPORT_SUPPORT_POINTS:-}" in
        1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) export_support_points="true" ;;
    esac
fi
save_map_predictions="${cli_save_map_predictions}"
if [ "$save_map_predictions" = "false" ]; then
    case "${CRYOZETA_SAVE_MAP_PREDICTIONS:-}" in
        1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) save_map_predictions="true" ;;
    esac
fi
checkpoint_path="${cli_checkpoint:-${ASSETS_DIR}/cryozeta-v0.0.1.safetensors}"
checkpoint_interpolation_path="${cli_interp_checkpoint:-${ASSETS_DIR}/cryozeta-interpolate-v0.0.1.safetensors}"
detection_checkpoint_path="${ASSETS_DIR}/cryozeta-detection-v0.0.1.safetensors"
input_json_path="${cli_input_json:-${ASSETS_DIR}/examples/example.json}"
dump_dir="${cli_output_dir:-${PROJECT_ROOT}/output/example}"

echo "==> Using pixi environment: ${PIXI_ENV}"
echo "==> Project root: ${PROJECT_ROOT}"
echo "==> Assets dir: ${ASSETS_DIR}"
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${gpu_ids}" 2>/dev/null | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || echo "unknown")
gpu_cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${gpu_ids}" 2>/dev/null | tr -d '[:space:]' || echo "unknown")
cuda_driver_ver=$(nvidia-smi 2>/dev/null | sed -n -E 's/.*CUDA (UMD )?Version: *([0-9.]+).*/\2/p' | head -1)
echo "==> GPU ${gpu_ids}: ${gpu_name} (compute capability ${gpu_cc})"
echo "==> CUDA driver version: ${cuda_driver_ver}"

case "${mode}" in
    combined|cryozeta|cryozeta-interpolate) ;;
    *)
        echo "ERROR: invalid mode '${mode}'" >&2
        exit 1
        ;;
esac

if [ ! -f "${input_json_path}" ]; then
    echo "ERROR: Input JSON not found: ${input_json_path}" >&2
    exit 1
fi

if [ "$skip_detection" = false ] && [ ! -f "${detection_checkpoint_path}" ]; then
    echo "ERROR: Detection checkpoint not found: ${detection_checkpoint_path}" >&2
    exit 1
fi

if [ "$skip_inference" = false ] && [ "$mode" != "cryozeta-interpolate" ] && [ ! -f "${checkpoint_path}" ]; then
    echo "ERROR: CryoZeta checkpoint not found: ${checkpoint_path}" >&2
    exit 1
fi

if [ "$skip_inference" = false ] && [ "$mode" != "cryozeta" ] && [ ! -f "${checkpoint_interpolation_path}" ]; then
    echo "ERROR: CryoZeta-Interpolate checkpoint not found: ${checkpoint_interpolation_path}" >&2
    exit 1
fi

# Build flags for typer-based CLIs (cryozeta-detection)
em_overwrite_flag=""
[ "$overwrite" = "true" ] && em_overwrite_flag="--overwrite"
em_support_points_flag=""
[ "$export_support_points" = "true" ] && em_support_points_flag="--export-support-points"
em_save_map_predictions_flag=""
[ "$save_map_predictions" = "true" ] && em_save_map_predictions_flag="--save-map-predictions"

progress_enabled() {
    case "${CRYOZETA_PROGRESS:-}" in
        1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) return 0 ;;
        *) return 1 ;;
    esac
}

emit_progress() {
    progress_enabled || return 0
    local stage="$1"
    local label="$2"
    local completed="$3"
    local total="$4"
    local unit="$5"
    local eta="${6:-null}"
    local ts
    ts="$(date +%s.%N 2>/dev/null || date +%s)"
    case "$ts" in
        *[!0-9.]*|""|*.*.*) ts="$(date +%s)" ;;
    esac
    label="${label//\\/\\\\}"
    label="${label//\"/\\\"}"
    unit="${unit//\\/\\\\}"
    unit="${unit//\"/\\\"}"
    printf 'CZ_PROGRESS {"stage":"%s","label":"%s","completed":%s,"total":%s,"unit":"%s","eta_seconds":%s,"timestamp":%s}\n' \
        "$stage" "$label" "$completed" "$total" "$unit" "$eta" "$ts"
}

# ── Step 1: Atom detection (single GPU) ──────────────────────────────────────
# Outputs to: ${dump_dir}/<name>/CryoZeta-Detection/
if [ "$skip_detection" = false ]; then
    emit_progress "detection" "Starting atom detection" 0 null "ROIs" null
    CUDA_VISIBLE_DEVICES=${gpu_ids} "${PIXI_RUN[@]}" cryozeta-detection json-run \
        "${input_json_path}" "${dump_dir}" --device cuda --checkpoint-path "${detection_checkpoint_path}" ${em_overwrite_flag} ${em_support_points_flag} ${em_save_map_predictions_flag}
else
    emit_progress "detection" "Skipped atom detection (reusing existing)" 1 1 "entries" 0.0
fi

# ── Step 2: CryoZeta inference (single GPU) ──────────────────────────────────
# Outputs to: ${dump_dir}/<name>/CryoZeta/seed_<seed>/
if [ "$skip_inference" = false ] && [ "$mode" != "cryozeta-interpolate" ]; then
    emit_progress "trunk" "Starting CryoZeta inference" 0 null "blocks" null
    CUDA_VISIBLE_DEVICES=${gpu_ids} "${PIXI_RUN[@]}" cryozeta-inference \
    --seeds "${seed}" \
    --load_checkpoint_path "${checkpoint_path}" \
    --em_file_dir "${dump_dir}" \
    --dump_dir "${dump_dir}" \
    --input_json_path "${input_json_path}" \
    --model.N_cycle "${N_cycle}" \
    --sample_diffusion.N_sample "${N_sample}" \
    --sample_diffusion.N_step "${N_step}" \
    --data.num_dl_workers 1 \
    --support_point_ratio "${support_point_ratio}" \
    --use_interpolation false \
    --use_mask_filter "${use_mask_filter}" \
    --export_support_points "${export_support_points}" \
    --overwrite "${overwrite}"
fi

# Outputs to: ${dump_dir}/<name>/CryoZeta-Interpolate/seed_<seed>/
if [ "$skip_inference" = false ] && [ "$mode" != "cryozeta" ]; then
    allow_empty_interpolation=false
    if [ "$mode" = combined ]; then
        allow_empty_interpolation=true
    fi
    emit_progress "trunk" "Starting CryoZeta-Interpolate inference" 0 null "blocks" null
    CUDA_VISIBLE_DEVICES=${gpu_ids} "${PIXI_RUN[@]}" cryozeta-inference \
    --seeds "${seed}" \
    --load_checkpoint_path "${checkpoint_interpolation_path}" \
    --dump_dir "${dump_dir}" \
    --em_file_dir "${dump_dir}" \
    --input_json_path "${input_json_path}" \
    --model.N_cycle "${N_cycle}" \
    --sample_diffusion.N_sample "${N_sample}" \
    --sample_diffusion.N_step "${N_step}" \
    --data.num_dl_workers 1 \
    --support_point_ratio "${support_point_ratio}" \
    --use_interpolation true \
    --allow_empty_interpolation "${allow_empty_interpolation}" \
    --use_mask_filter "${use_mask_filter}" \
    --export_support_points "${export_support_points}" \
    --overwrite "${overwrite}"
fi

if [ "$skip_inference" = true ]; then
    emit_progress "trunk" "Skipped inference (reusing existing)" 1 1 "blocks" 0.0
    emit_progress "diffusion" "Skipped inference (reusing existing)" 1 1 "steps" 0.0
    emit_progress "fitting" "Skipped inference (reusing existing)" 1 1 "methods" 0.0
fi

# ── Step 3: Combine best results (CPU only) ──────────────────────────────────
# Outputs to: ${dump_dir}/<name>/CryoZeta-Final/
if [ "$combine" = true ] || { [ -z "$combine" ] && [ "$mode" = combined ]; }; then
    emit_progress "export" "Combining best structures" 0 null "entries" null
    "${PIXI_RUN[@]}" cryozeta-combine \
    --dump-dir "${dump_dir}" \
    --input-json-path "${input_json_path}" \
    --seeds "${seed}" \
    --num-select "${num_select}"
fi
