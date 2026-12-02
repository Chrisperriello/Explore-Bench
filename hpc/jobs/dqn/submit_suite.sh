#!/bin/bash
# Queue the complete 360-degree and four-beam DQN baselines from the Ada login shell.
set -euo pipefail

TAG="${1:?usage: bash hpc/jobs/dqn/submit_suite.sh COLLECTION_TAG}"
if [[ $# -ne 1 || ! "$TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Provide one new collection tag using letters, digits, underscores, or hyphens.' >&2
    exit 2
fi
cd "$(git rev-parse --show-toplevel)"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo 'The tracked checkout must be clean before submitting DQN training.' >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
PYTHON="$PWD/.conda-env/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo 'Missing project Python. Run bash setup.sh --hpc inside a compute allocation first.' >&2
    exit 1
fi

DATA="$PWD/../slurm/data/dqn"
STAGES=hpc/jobs/mappo/submit.sh
SHARDS=hpc/jobs/mappo/submit_baselines.sh
for SENSOR in omni four_beam; do
    RUN="dqn_${SENSOR}_${TAG}"
    if [[ -e "$DATA/$RUN" ]]; then
        echo "Collection already exists: $DATA/$RUN. Use a fresh tag for a new suite." >&2
        exit 1
    fi
    "$PYTHON" -c 'import sys; from explore_bench.config import configuration; configuration(sys.argv[1])' \
        "experiments/dqn_${SENSOR}_3p5_baseline_v1.json"
done

SUBMISSION="$DATA/dqn_suite_${TAG}"
mkdir -p "$DATA"
mkdir "$SUBMISSION"
JOBS="$SUBMISSION/jobs.tsv"
printf 'sensor\tstage\tjob_id\n' > "$JOBS"
echo "Job IDs will be recorded in $JOBS"

queue() {
    local stage="$1" output job
    shift
    if ! output=$("$@"); then
        printf '%s\n' "$output" >&2
        echo "Submission stopped at $SENSOR/$stage. Previously submitted jobs are listed in $JOBS." >&2
        return 1
    fi
    # The shard wrapper prints its shard count before Slurm's parsable ID.
    job="${output##*$'\n'}"
    job="${job%%;*}"
    if [[ ! "$job" =~ ^[0-9]+$ ]]; then
        echo "Expected a Slurm job ID for $SENSOR/$stage, got: $output" >&2
        return 1
    fi
    printf '%s\t%s\t%s\n' "$SENSOR" "$stage" "$job" >> "$JOBS"
    printf '%-10s %-10s %s\n' "$SENSOR" "$stage" "$job" >&2
    printf '%s\n' "$job"
}

COMMON=(--partition=ada --parsable)
DEPENDENT=(--kill-on-invalid-dep=yes)
for SENSOR in omni four_beam; do
    RUN="dqn_${SENSOR}_${TAG}"
    CONFIG="experiments/dqn_${SENSOR}_3p5_baseline_v1.json"
    TRAIN=$(queue train bash "$STAGES" train "$RUN" "$CONFIG" "${COMMON[@]}")
    VALIDATE=$(queue validate bash "$STAGES" validate "$RUN" "$CONFIG" "${COMMON[@]}" \
        "${DEPENDENT[@]}" "--dependency=afterok:$TRAIN" --cpus-per-task=1 --mem=8G)
    SELECT=$(queue select bash "$STAGES" select "$RUN" "$CONFIG" "${COMMON[@]}" \
        "${DEPENDENT[@]}" "--dependency=afterok:$VALIDATE" --cpus-per-task=1 --mem=8G)
    EVALUATE=$(EXPLORE_MAPPO_CONTROLLERS=dqn EXPLORE_MAPPO_SUITES='familiar unseen' \
        EXPLORE_MAPPO_SHARD_BY=map EXPLORE_MAPPO_CONCURRENCY="${EXPLORE_DQN_EVAL_CONCURRENCY:-8}" \
        EXPLORE_MAPPO_SELECTIONS="$DATA/$RUN/selections" EXPLORE_DQN_SELECTION_JOB="$SELECT" \
        queue evaluate bash "$SHARDS" "$RUN" "$CONFIG" "${COMMON[@]}" --time=04:00:00)
    queue score bash "$STAGES" score "$RUN" "$CONFIG" "${COMMON[@]}" \
        "${DEPENDENT[@]}" "--dependency=afterok:$EVALUATE" --cpus-per-task=1 --mem=8G >/dev/null
done
