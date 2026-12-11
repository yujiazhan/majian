#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cuda_root=${CUDA_HOME:-/usr/local/cuda}
export PATH="$cuda_root/bin:$PATH"
export CPATH="$cuda_root/include"${CPATH:+:$CPATH}
if [[ -x "$cuda_root/bin/ptxas" ]]; then
    export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-$cuda_root/bin/ptxas}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
interpreter=${PYTHON:-python}
if [[ -z "${PYTHON:-}" && -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && -x .conda/bin/python ]]; then
    interpreter=.conda/bin/python
fi
exec "$interpreter" -m app.serve "$@"
