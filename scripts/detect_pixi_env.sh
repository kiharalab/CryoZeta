# shellcheck shell=sh

# Resolve an explicit CUDA version or Pixi environment.
cuda_version_to_env() (
    case "$1" in
        12|cu12) set -- "$1" cu12 - ;;
        default) set -- "$1" default - ;;
        13) set -- "$1" default cu13-arm64 ;;
        cu13|cu13-arm64) set -- "$1" cu13 cu13-arm64 ;;
        dev|dev-cu12) set -- "$1" "$1" - ;;
        dev-cu13|dev-cu13-arm64) set -- "$1" dev-cu13 dev-cu13-arm64 ;;
        *)
            printf "Unsupported CUDA version or Pixi environment '%s'. Use 12, 13, or a CUDA 12/13 environment name.\n" "$1" >&2
            return 1
            ;;
    esac
    if [ "$(uname -m)" = aarch64 ]; then
        if [ "$3" = - ]; then
            printf "Pixi environment '%s' is unavailable on ARM64. Use cu13-arm64 or dev-cu13-arm64.\n" "$1" >&2
            return 1
        fi
        echo "$3"
    else
        echo "$2"
    fi
)

# Select a locked toolkit for the requested nvidia-smi indices or UUIDs.
detect_pixi_env() (
    fallback=default
    [ "$(uname -m)" = aarch64 ] && fallback=cu13-arm64
    command -v nvidia-smi >/dev/null 2>&1 || { echo "$fallback"; return; }
    driver=$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA (UMD )?Version: *([0-9]+)\.([0-9]+).*/\2 \3/p' | head -1)
    [ -n "$driver" ] || { echo "$fallback"; return; }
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
    if [ "$fallback" = cu13-arm64 ]; then
        if [ "$min" -ge 8 ] && [ "$version" -ge 1300 ]; then
            echo cu13-arm64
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
