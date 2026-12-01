#!/usr/bin/env bash
# Check the Linux/WSL2 prerequisites without building or creating output.
set -eu

case ${1:-} in
  cpu|cuda)
    if [[ $1 == cuda ]]; then
      cuda=${CUDA:-/usr/local/cuda-12.6}
      nvcc=$cuda/bin/nvcc
      if [[ ! -x $nvcc ]]; then
        if found=$(command -v nvcc); then
          printf 'Wrong CUDA path: no executable at %s. Found %s on PATH. Set CUDA to its toolkit root.\n' "$nvcc" "$found" >&2
        elif [[ -d $cuda ]]; then
          printf 'Incomplete CUDA toolkit or wrong CUDA path: expected executable %s. Check the toolkit install and CUDA.\n' "$nvcc" >&2
        else
          printf 'CUDA toolkit not found: checked %s and PATH. Install CUDA 12.x with cuBLAS or set CUDA to its toolkit root.\n' "$nvcc" >&2
        fi
        exit 127
      fi
      printf 'CUDA compiler: %s\n' "$nvcc"
    fi
    if ! compiler=$(command -v g++); then
      echo 'g++ not found on PATH. Install a C++17 compiler (for example, Ubuntu build-essential) or load the compiler module.' >&2
      exit 127
    fi
    printf 'Host compiler: %s\n' "$compiler"
    if [[ $1 == cpu ]]; then
      python=${PYTHON:-python3}
      if ! command -v "$python" >/dev/null 2>&1; then
        printf 'Python interpreter not found: %s. Install Python 3 or set PYTHON to its executable.\n' "$python" >&2
        exit 127
      fi
      printf 'CPU checks use Python: %s\n' "$python"
      "$python" -c 'import numpy' || {
        printf 'Install NumPy for %s before running the CPU checks.\n' "$python" >&2
        exit 2
      }
    fi
    ;;
  gpu)
    if ! devices=$(nvidia-smi -L 2>/dev/null) || [[ $devices != GPU\ * ]]; then
      echo 'No NVIDIA GPU reported by nvidia-smi -L. Check the driver and device visibility, or use the CPU thin-film path in docs/install.md.' >&2
      exit 2
    fi
    printf '%s\n' "$devices"
    ;;
  *)
    echo 'Usage: tools/preflight.sh {cpu|cuda|gpu}' >&2
    exit 2
    ;;
esac
