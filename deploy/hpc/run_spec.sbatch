#!/bin/bash
# Batch execution of one or many job specs on a Slurm cluster (no API/DB required).
#   sbatch --array=0-$(($(ls specs/*.json | wc -l)-1)) deploy/hpc/run_spec.sbatch specs/
#SBATCH --job-name=dbcm-run
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

SPEC_DIR=${1:?usage: sbatch run_spec.sbatch <spec-dir>}
mapfile -t SPECS < <(ls "${SPEC_DIR}"/*.json | sort)
SPEC=${SPECS[${SLURM_ARRAY_TASK_ID:-0}]}
OUT="results/$(basename "${SPEC}" .json)-${SLURM_JOB_ID}"

# One process per task; let BLAS use the allocated cores.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
IMAGE=${DBCM_IMAGE:-dbcm-platform.sif}   # apptainer build dbcm-platform.sif docker://ghcr.io/<org>/dbcm-platform:<tag>

mkdir -p logs results
if command -v apptainer >/dev/null 2>&1 && [ -f "${IMAGE}" ]; then
  apptainer exec --cleanenv --env "OMP_NUM_THREADS=${OMP_NUM_THREADS}" "${IMAGE}" dbcm run "${SPEC}" -o "${OUT}" -q
else
  dbcm run "${SPEC}" -o "${OUT}" -q          # requires: pip install dbcm
fi
echo "result: ${OUT}/result.json"
