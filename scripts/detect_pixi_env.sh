# Map a CUDA major version or pixi env name to the env built for this host's
# architecture. "-" marks an env with no ARM64 build.
resolve_pixi_env() (
    case "$1" in
        11|cu11)                 set -- "$1" cu11 - ;;
        12|default)              set -- "$1" default - ;;
        dev)                     set -- "$1" dev - ;;
        dev-cu11)                set -- "$1" dev-cu11 - ;;
        13|cu13|cu13-arm64)      set -- "$1" cu13 cu13-arm64 ;;
        dev-cu13|dev-cu13-arm64) set -- "$1" dev-cu13 dev-cu13-arm64 ;;
        *)
            echo "ERROR: unrecognised environment/CUDA version '$1'" >&2
            echo "       Use 11, 12, 13 or a pixi env name (cu11, cu13, cu13-arm64, default, …)" >&2
            return 1
            ;;
    esac
    if [ "$(uname -m)" = aarch64 ]; then picked=$3; else picked=$2; fi
    if [ "$picked" = - ]; then
        echo "ERROR: '$1' has no ARM64 build. Use 13 (cu13-arm64) or dev-cu13-arm64." >&2
        return 1
    fi
    echo "$picked"
)

# Select a locked toolkit for the requested nvidia-smi indices or UUIDs.
detect_pixi_env() (
    fallback=default
    [ "$(uname -m)" = aarch64 ] && fallback=cu13-arm64
    command -v nvidia-smi >/dev/null 2>&1 || { echo "$fallback"; return; }
    driver=$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA (UMD )?Version: *([0-9]+)\.([0-9]+).*/\2 \3/p' | head -1)
    [ -n "$driver" ] || { echo "$fallback"; return; }
    caps=$(nvidia-smi -i "$1" --query-gpu=compute_cap --format=csv,noheader) || return 1
    set -- $driver
    version=$(($1 * 100 + $2))
    min=$(printf '%s\n' "$caps" | sort -n | head -1 | cut -d. -f1)
    max=$(printf '%s\n' "$caps" | sort -n | tail -1 | cut -d. -f1)
    # ARM64 (e.g. DGX Spark GB10, GH200/GB200 Grace) only has the cu13-arm64 env.
    # CUDA minor-version compatibility lets the 13.2 runtime run on any
    # CUDA 13.x driver (R580+); DGX OS ships a CUDA 13.0 driver.
    if [ "$(uname -m)" = aarch64 ]; then
        if [ "$min" -ge 8 ] && [ "$version" -ge 1300 ]; then
            echo cu13-arm64
        else
            echo "ARM64 needs compute capability >= 8.0 and a CUDA 13 driver (found $caps, driver CUDA $1.$2)" >&2
            return 1
        fi
    elif [ "$min" -ge 10 ] && [ "$version" -ge 1302 ]; then
        echo cu13
    elif [ "$min" -ge 8 ] && [ "$version" -ge 1208 ]; then
        echo default
    elif [ "$max" -lt 10 ] && [ "$version" -ge 1108 ]; then
        echo cu11
    else
        echo "No compatible locked CUDA toolkit for compute capability $caps and driver CUDA $1.$2" >&2
        return 1
    fi
)
