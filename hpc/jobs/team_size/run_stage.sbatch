#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@180

set -euo pipefail
REPOSITORY="${1:?repository required}"
shift
cd "$REPOSITORY"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/explore-team-size-${SLURM_JOB_ID}"
exec "$REPOSITORY/.conda-env/bin/python" hpc/jobs/team_size/suite.py run "$@"
