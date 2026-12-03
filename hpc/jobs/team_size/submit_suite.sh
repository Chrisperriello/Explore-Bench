#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
PYTHON="$PWD/.conda-env/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo 'Missing Ada Python. Run source ./setup.sh --hpc inside a compute allocation.' >&2
    exit 1
fi
exec "$PYTHON" hpc/jobs/team_size/suite.py submit "$@"
