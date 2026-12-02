# shellcheck shell=sh

# Resolve an explicit CUDA version or Pixi environment.
cuda_version_to_env() (
    case "$1" in
        12|cu12) env=cu12 ;;
        13|default|cu13|cu13-arm64) env=default ;;
        dev|dev-cu13|dev-cu13-arm64) env=dev ;;
        dev-cu12) env=dev-cu12 ;;
        *)
            printf "Unsupported CUDA version or Pixi environment '%s'. Use 12, 13, or a CUDA 12/13 environment name.\n" "$1" >&2
            return 1
            ;;
    esac
    case "$env" in
        cu12|dev-cu12)
            if [ "$(uname -m)" = aarch64 ]; then
                printf "Pixi environment '%s' is unavailable on ARM64. Use default or dev.\n" "$1" >&2
                return 1
            fi
            ;;
    esac
    echo "$env"
)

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
    if [ "$(uname -m)" = aarch64 ]; then
        if [ "$min" -ge 8 ] && [ "$version" -ge 1300 ]; then
            echo default
        else
            echo "ARM64 needs compute capability >= 8.0 and a CUDA 13 driver (found $caps, driver CUDA $driver_major.$driver_minor)" >&2
            return 1
        fi
    elif [ "$min" -ge 8 ] && [ "$version" -ge 1302 ]; then
        echo default
    elif [ "$min" -ge 8 ] && [ "$version" -ge 1208 ]; then
        echo cu12
    else
        echo "No compatible locked CUDA toolkit for compute capability $caps and driver CUDA $driver_major.$driver_minor" >&2
        return 1
    fi
)
