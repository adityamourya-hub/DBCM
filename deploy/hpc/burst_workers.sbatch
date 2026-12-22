#!/bin/bash
# Burst capacity: attach HPC nodes as extra workers to the central job queue.
# Workers claim jobs with FOR UPDATE SKIP LOCKED, so cloud and HPC workers can share a queue.
#   sbatch --array=1-16 deploy/hpc/burst_workers.sbatch
#SBATCH --job-name=dbcm-burst-worker
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@600          # SIGTERM 10 min before walltime → finish current job, exit
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
: "${DBCM_DATABASE_URL:?export DBCM_DATABASE_URL (use a network path the cluster can reach, TLS required)}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
mkdir -p logs
exec apptainer exec --cleanenv \
  --env "DBCM_DATABASE_URL=${DBCM_DATABASE_URL},OMP_NUM_THREADS=${OMP_NUM_THREADS},DBCM_LOG_JSON=true" \
  "${DBCM_IMAGE:-dbcm-platform.sif}" dbcm worker
