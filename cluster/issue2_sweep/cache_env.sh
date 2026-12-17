# shellcheck shell=bash
# =============================================================================
# atrium-keyword-extract#2 sweep — where every cache goes (sourced by setup.sh and job.sh)
# =============================================================================
# The model weights, and every cache a run compiles or downloads into, go under CACHE_ROOT on the
# project disk, never $HOME. The sweep of 16 December wrote Triton's kernel cache to
# ~/.triton/cache: the home quota filled up, and from then on every run failed with
# `Disk quota exceeded` (64 of 79). The layout is that of the other ATRIUM cluster jobs.
#
#   CACHE_ROOT                default /lnet/work/projects/atrium/cache
#   HF_HOME, TORCH_HOME       CACHE_ROOT itself (an HF_HOME already exported is kept)
#   XDG_CACHE_HOME            CACHE_ROOT/xdg            (~/.cache of everything else)
#   TRITON_HOME               CACHE_ROOT/triton         (TRITON_CACHE_DIR: its cache/)
#   TORCHINDUCTOR_CACHE_DIR   CACHE_ROOT/torchinductor
#   VLLM_CACHE_ROOT           CACHE_ROOT/vllm
#   VLLM_CONFIG_ROOT          CACHE_ROOT/vllm-config
#   FLASHINFER_WORKSPACE_BASE CACHE_ROOT/flashinfer
#   CUDA_CACHE_PATH           CACHE_ROOT/nv/ComputeCache
#   NUMBA_CACHE_DIR           CACHE_ROOT/numba
#   MPLCONFIGDIR              CACHE_ROOT/matplotlib
#
# Refuses a cache under $HOME, and one it cannot write, before anything runs.
# =============================================================================

CACHE_ROOT=${CACHE_ROOT:-/lnet/work/projects/atrium/cache}
CACHE_ROOT=$(readlink -m "$CACHE_ROOT")
export CACHE_ROOT
export HF_HOME=${HF_HOME:-$CACHE_ROOT}
export TORCH_HOME=$CACHE_ROOT
export XDG_CACHE_HOME=$CACHE_ROOT/xdg
export TRITON_HOME=$CACHE_ROOT/triton
export TRITON_CACHE_DIR=$CACHE_ROOT/triton/cache
export TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor
export VLLM_CACHE_ROOT=$CACHE_ROOT/vllm
export VLLM_CONFIG_ROOT=$CACHE_ROOT/vllm-config
export FLASHINFER_WORKSPACE_BASE=$CACHE_ROOT/flashinfer
export CUDA_CACHE_PATH=$CACHE_ROOT/nv/ComputeCache
export NUMBA_CACHE_DIR=$CACHE_ROOT/numba
export MPLCONFIGDIR=$CACHE_ROOT/matplotlib

CACHE_VARS=(HF_HOME TORCH_HOME XDG_CACHE_HOME TRITON_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR
    VLLM_CACHE_ROOT VLLM_CONFIG_ROOT FLASHINFER_WORKSPACE_BASE CUDA_CACHE_PATH NUMBA_CACHE_DIR MPLCONFIGDIR)

check_cache_env() {  # returns non-zero, with the reason on stderr, if a cache is unusable
    local home var dir
    home=$(readlink -m "$HOME")
    for var in "${CACHE_VARS[@]}"; do
        dir=$(readlink -m "${!var}")
        case "$dir/" in
            "$home"/*)
                echo "$var=$dir is under \$HOME ($home): caches go to the project disk (CACHE_ROOT)" >&2
                return 1
                ;;
        esac
        mkdir -p "$dir" 2>/dev/null || { echo "$var=$dir cannot be created" >&2; return 1; }
        [ -w "$dir" ] || { echo "$var=$dir is not writable" >&2; return 1; }
    done
}
