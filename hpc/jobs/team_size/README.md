# HouseExpo team-size suite on Ada

The suite runs Cost, MMPF, MAPPO, and DQN for three and four robots with both
360° and four-beam sensing at 3.5 m. Each condition uses belief routing,
perfect sharing, and its own score output. The submission queues every stage
before the shared map preparation job completes. All workers use CPU PyTorch.

## Submit from Ada

Use a clean checkout containing the suite commit and a working `.conda-env`.
The scheduler records the source revision at submission and each worker checks
it, so keep that checkout at the same revision through scoring. If an older
suite is still running from your usual checkout, use a separate Git worktree
for the new suite with its own installed environment.

```bash
cd ~/Explore-Bench
bash hpc/jobs/team_size/submit_suite.sh pilot_01 --profile pilot
```

The pilot uses 3 training maps, 1 validation map, and 1 unseen test map.
It runs one training seed per learner and condition with short training and
episode limits. Use it to check the dependency chain, source/archive access,
and artifact compatibility. A full-length four-robot four-beam timing check is
still useful for sizing the production wall times.

```bash
bash hpc/jobs/team_size/submit_suite.sh full_01 --profile full
```

The full profile samples 200 training, 20 validation, and 40 unseen maps from
HouseExpo. It sets the episode horizon to 2,000 team decisions and uses five
training seeds per learner. MAPPO gets 2,048,000 training environment decisions
with checkpoints every 409,600. DQN gets 262,144 with checkpoints every 65,536.
Test and validation use ten starts per map. The two methods have different
training budgets, and the three- and four-robot runs within each method have
equal environment-decision budgets. Training draws maps with replacement, so
the training count is the pool size. Check episode records to see actual map
exposure.

The first job fetches the pinned HouseExpo archive if the shared cache lacks
it. If compute nodes lack GitHub access, provide a copy from the login node
with `--archive /absolute/path/to/json.tar.gz`. The worker verifies the SHA-256
in either case. The freezer keeps the archive and generated maps outside Git,
and builds one verified map set for all four conditions. A failing preparation
stops the downstream jobs. The small pilot uses the same source and selection
rules as the full suite. Each run freezes its own artifact directory.

## Parallel execution

- The preparation job freezes the HouseExpo files, validates the exact map
  lists, checks matching starts across methods and sensors at each robot count,
  and runs a short Cost smoke check for every condition and split.
- Cost and MMPF start as soon as preparation succeeds. Cost uses one job per map.
  MMPF uses one job per episode. The full MMPF array has 400 tasks per condition.
- MAPPO and DQN train by seed. One full MAPPO seed requests nine CPUs for eight
  simulator workers plus the learner. DQN requests five for four workers plus
  the learner. Validation and selection use `aftercorr` so a completed seed can
  advance independently. The existing validator visits that seed's saved
  checkpoints serially.
- Learned test arrays use one job per selected seed and held-out map. Each
  condition waits for its own selections. Its score job then waits for Cost,
  MMPF, MAPPO, and DQN test arrays and checks that every expected shard exists.
- The default limits sum to at most 126 concurrently allocated CPUs for the
  full suite, excluding other work. `--mmpf-concurrency N` changes the cap by
  up to four CPUs per increment, since each condition gets its own MMPF array.
  The worker uses CPU nodes outside `ada17` and `ada18`.

## Outputs and monitoring

```text
../slurm/data/level0/team_size_<tag>/submission.json
../slurm/data/level0/team_size_<tag>/jobs.tsv
../slurm/data/level0/team_size_<tag>/maps/houseexpo_team_size_v1/
../slurm/data/level0/team_size_<tag>/prepared/<collection>/config.json
../slurm/data/level0/team_size_<tag>/prepared/<collection>/tasks.json
../slurm/data/level0/team_size_<tag>/mappo/<collection>/train/seed_<N>/
../slurm/data/level0/team_size_<tag>/mappo/<collection>/baselines/<controller>/
../slurm/data/level0/team_size_<tag>/dqn/<collection>/evaluation/seed_<N>/
../slurm/data/level0/team_size_<tag>/scores/<condition>/
../slurm/logs/level0/team_size_<tag>/
```

The receipt lists each job ID, dependency, array cap, CPUs, memory, and wall
time. If a submission fails after accepting some jobs, use `jobs.tsv` and
`squeue -u "$USER"` to see what is already queued before taking further action.
If a run fails after starting, its raw files are available for inspection.
Use a fresh tag for a repeat. A failed seed can cancel its dependent stages.
DQN currently requires a fresh run after a training timeout. Keep the frozen
maps with the saved task tables and checkpoints for reproducibility.
