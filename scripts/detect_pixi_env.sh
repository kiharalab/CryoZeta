# shellcheck shell=sh

# Resolve an explicit CUDA version or Pixi environment.
cuda_version_to_env() {
    case "$1" in
        12) echo cu12 ;;
        13) echo default ;;
        cu12|cu13|default|dev|dev-cu12|dev-cu13) echo "$1" ;;
        *)
            printf "Unsupported CUDA version or Pixi environment '%s'. Use 12, 13, or a CUDA 12/13 environment name.\n" "$1" >&2
            return 1
            ;;
    esac
}

# Select a locked toolkit for the requested nvidia-smi indices or UUIDs.
detect_pixi_env() (
    command -v nvidia-smi >/dev/null 2>&1 || { echo default; return; }
    driver=$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA (UMD )?Version: *([0-9]+)\.([0-9]+).*/\2 \3/p' | head -1)
    [ -n "$driver" ] || { echo default; return; }
    caps=$(nvidia-smi -i "$1" --query-gpu=compute_cap --format=csv,noheader) || return 1
    driver_major=${driver%% *}
    driver_minor=${driver#* }
    version=$((driver_major * 100 + driver_minor))
    min=$(printf '%s\n' "$caps" | sort -n | head -1 | cut -d. -f1)
    case "$min" in
        ''|*[!0-9]*)
            echo "Could not detect GPU compute capability: $caps" >&2
            return 1
            ;;
    esac
    if [ "$min" -ge 8 ] && [ "$version" -ge 1302 ]; then
        echo default
    elif [ "$min" -ge 8 ] && [ "$version" -ge 1208 ]; then
        echo cu12
    else
        echo "No compatible locked CUDA toolkit for compute capability $caps and driver CUDA $driver_major.$driver_minor" >&2
        return 1
    fi
)
