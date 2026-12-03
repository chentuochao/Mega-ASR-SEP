#!/usr/bin/env bash
# Run Python from a virtual environment that was created inside an Apptainer
# CUDA container. The container supplies the CUDA toolchain and the Python
# development headers (Python.h) that vLLM needs while it runs.
#
# Use the absolute path of this script as --qa-python or --local-grader-python.
#
# Required:
#   QA_CONTAINER    Apptainer image (.sif) whose python3 created the environment.
#   QA_ENV_PREFIX   Absolute path where the environment was created. Virtual
#                   environments store absolute paths, so the environment must
#                   appear at exactly this path inside the container.
# Optional:
#   QA_ENV_ARCHIVE  tar.gz of the environment's contents. It is extracted once
#                   per job to node-local scratch and mounted at QA_ENV_PREFIX.
#                   A "<archive>.sha256" file (sha256sum format) is verified
#                   before extraction when present.
#   QA_SCRATCH      Node-local directory for the extracted copy and caches.
#                   Default: ${TMPDIR:-/tmp}/qa-python-$USER-${SLURM_JOB_ID:-local}
#   QA_BINDS        Comma-separated host paths that must be visible, such as the
#                   repository, models and data. On Hyak: /mmfs1,/gscratch,/scr
#   QA_PASS_ENV     Comma-separated extra environment variable names to pass in.
set -euo pipefail
: "${QA_CONTAINER:?Set QA_CONTAINER to the Apptainer image}"
: "${QA_ENV_PREFIX:?Set QA_ENV_PREFIX to the absolute environment path}"
case "$QA_ENV_PREFIX" in /*) ;; *) echo 'QA_ENV_PREFIX must be absolute' >&2; exit 2 ;; esac
command -v apptainer >/dev/null || { echo 'apptainer is not available on this node' >&2; exit 2; }

SCRATCH=${QA_SCRATCH:-${TMPDIR:-/tmp}/qa-python-${USER:-user}-${SLURM_JOB_ID:-local}}
mkdir -p "$SCRATCH"

binds=()
IFS=',' read -ra extra_binds <<< "${QA_BINDS:-}"
for path in ${extra_binds[@]+"${extra_binds[@]}"}; do
  if [[ -n "$path" ]]; then binds+=(--bind "$path:$path"); fi
done

if [[ -n "${QA_ENV_ARCHIVE:-}" ]]; then
  runtime="$SCRATCH/env"
  if [[ -f "$QA_ENV_ARCHIVE.sha256" ]]; then
    expected=$(awk '{print $1; exit}' "$QA_ENV_ARCHIVE.sha256")
  else
    expected=$(stat -c '%s-%Y' "$QA_ENV_ARCHIVE")
  fi
  exec 9>"$SCRATCH/.extract.lock"
  flock 9
  if [[ ! -f "$runtime/.qa-env-ready" || "$(cat "$runtime/.qa-env-ready")" != "$expected" ]]; then
    if [[ -f "$QA_ENV_ARCHIVE.sha256" ]]; then
      echo "Verifying $QA_ENV_ARCHIVE" >&2
      actual=$(sha256sum "$QA_ENV_ARCHIVE" | awk '{print $1}')
      [[ "$actual" == "$expected" ]] || { echo "Checksum mismatch: $QA_ENV_ARCHIVE" >&2; exit 2; }
    fi
    echo "Extracting $QA_ENV_ARCHIVE to $runtime" >&2
    rm -rf -- "$runtime" "$runtime.partial"
    mkdir -p "$runtime.partial"
    tar -xzf "$QA_ENV_ARCHIVE" -C "$runtime.partial"
    printf '%s\n' "$expected" > "$runtime.partial/.qa-env-ready"
    mv "$runtime.partial" "$runtime"
  fi
  exec 9>&-
  binds+=(--bind "$runtime:$QA_ENV_PREFIX")
else
  [[ -x "$QA_ENV_PREFIX/bin/python" ]] || { echo "No environment at $QA_ENV_PREFIX" >&2; exit 2; }
  binds+=(--bind "$QA_ENV_PREFIX:$QA_ENV_PREFIX")
fi

# Keep compiler, model and library caches on node-local scratch unless set.
cache_vars=(TMPDIR XDG_CACHE_HOME XDG_CONFIG_HOME HF_HOME TORCH_HOME TRITON_CACHE_DIR CUDA_CACHE_PATH
            VLLM_CACHE_ROOT VLLM_CONFIG_ROOT TORCHINDUCTOR_CACHE_DIR FLASHINFER_WORKSPACE_BASE
            TVM_FFI_CACHE_DIR NUMBA_CACHE_DIR MPLCONFIGDIR)
env_args=(--env PYTHONPATH= --env PYTHONNOUSERSITE=1)
for name in "${cache_vars[@]}"; do
  value=${!name:-}
  if [[ -z "$value" ]]; then
    value="$SCRATCH/cache/$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')"
  fi
  mkdir -p "$value"
  env_args+=(--env "$name=$value")
done
pass_vars=(CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE TOKENIZERS_PARALLELISM OMP_NUM_THREADS
           VLLM_WORKER_MULTIPROC_METHOD VLLM_USE_FLASHINFER_SAMPLER TVM_FFI_DISABLE_TORCH_C_DLPACK
           PYTHONDONTWRITEBYTECODE)
IFS=',' read -ra extra_vars <<< "${QA_PASS_ENV:-}"
for name in "${pass_vars[@]}" ${extra_vars[@]+"${extra_vars[@]}"}; do
  if [[ -n "$name" && -n "${!name:-}" ]]; then env_args+=(--env "$name=${!name}"); fi
done

exec apptainer exec --nv --cleanenv --no-home ${binds[@]+"${binds[@]}"} "${env_args[@]}" \
  "$QA_CONTAINER" "$QA_ENV_PREFIX/bin/python" "$@"
