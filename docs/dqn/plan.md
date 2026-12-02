# DQN plan (step 3 of [research-plan.md](../research-plan.md))

The goal is to compare a value-based learner with MAPPO under the same session,
actor observation fields, rewards, movement clock, and evaluation protocol.
The methods differ in the learning rule, network, action representation, and
training recipe. The pilot tests whether DQN runs through that protocol.

See the [Ada commands](#start-the-ada-jobs) and the [code walkthrough](walkthrough.md).

## What it builds on

- **Clock.** Every controller chooses a goal for each robot every step; the
  robot then moves one cell (0.1 m, or 0.14 m diagonally) along the A* path
  to that goal (`route(...)[:2]` in [Session.step_request](../../explore_bench/session.py#L257)) and senses.
  The goal is a heading for one step, not a commitment.
- **MAPPO's action.** A 2-D Gaussian per robot, squashed to [0, 1] by a
  sigmoid (`requests`, explore_bench/mappo.py:43), then snapped to the
  nearest reachable frontier of the robot's belief (`decode_coordinates`,
  session.py:210). It already chooses frontiers, indirectly.
- **Reused unchanged.** `Session.step_request` (no learning code), the
  controller protocol (explore_bench/controllers.py), `evaluate()` and
  scoring (keyed by controller name), `WorldBatch` training worlds.
- **Method-specific pieces.** `config.py` resolves DQN settings from the
  optional `dqn` block. `training.py` dispatches to `dqn_training.py`.
  `evaluation.py` loads the controller suited to the training configuration,
  and the `evaluate` command can infer the method from the selection record.
  `checkpoints.py` still owns MAPPO's actor/critic and resume state. DQN uses
  its own weight export with the same `actor.pt` filename for evaluation.
- **Provenance side effect.** Every `.py` under explore_bench/ and
  onpolicy/onpolicy/ is hashed into each run (explore_bench/artifacts.py:58)
  and resuming requires equal hashes, so MAPPO training runs made before the
  DQN code cannot be resumed. All are complete; evaluating their checkpoints
  is unaffected.

## Stages

1. **Actions (done).** Q-map indexing, the legal-action mask, the stay
   action, and `masked_argmax` / `request` in explore_bench/dqn.py.
   Decisions D1, D1b. Communication action is always 0 (SILENCE): valid for
   the `perfect` and `none` modes only; `parallel` and `shared_collision`
   need a communication head later (research-plan step 5).
2. **Q-network (done).** `actor_inputs` prepares the complete actor inputs;
   `QNetwork` implements the selected wider, separate-branch encoder-decoder
   with fixed resizing, skips, and two-convolution blocks (D2a-D2g).
3. **Replay buffer (implemented and tested).** One transition per robot, with
   uniform sampling and a packed next-action mask. D3a selects float16 map
   storage for v1. The first Ada pilot is configured for 10,000 slots.
4. **Learning loop (D4, implemented).** Collect transitions from `WorldBatch`. For each
   robot, choose a random legal action with probability epsilon and otherwise
   take the highest-scoring legal action. After a replay warm-up, sample
   batches and update the Q-value of each action taken using its reward and
   a discounted estimate from legal next actions. Use a target network to
   keep future-value estimates stable between updates. Bootstrap from the
   final observation at a time cap, and use reward alone at true termination.
   The first Ada pilot below records the initial hyperparameters.
5. **Pipeline wiring (implemented for the pilot).** Add validated DQN settings under the optional `dqn`
   key, keeping existing MAPPO config digests. Save DQN checkpoints with
   method and run provenance. Load the checkpoint through a greedy legal-action
   controller for validation and evaluation. Select a checkpoint per training
   seed using validation tasks, then evaluate it on held-out tasks and score
   through the shared pipeline.
6. **Local checks and Ada pilot.** The local DQN/MAPPO regression run passed
   41 tests, including an end-to-end DQN CLI test on tiny fixtures. The first
   Ada pilot completed training, validation, selection, evaluation, and scoring.
   Assess policy improvement separately against random legal actions and
   across independent training runs.

## Decision log

| ID | Question | Choice | Why | Date |
|---|---|---|---|---|
| D0 | Score frontier locations, or rank a fixed list? | Q-map over a 64 x 64 grid, illegal cells masked | One action index keeps its spatial meaning across observations. When several frontier representatives project to the same cell, D1 keeps one target. | 2026-11-12 |
| D1 | Which cells are legal, where the mask comes from, what request is sent | Legal = Q-map cells holding a reachable frontier target; the session computes the mask from the full-resolution belief; the action is sent as that target's exact cell (`motion_goals`) | One action per real choice; the blurred 64 x 64 channels would allow cells with no frontier; Q-learning must credit the executed action, and snapping to a neighbour's frontier would break that | 2026-11-12 |
| D1b | What a robot does when it has no reachable frontier | A "stay" action (its own Q-map cell, goal = its position), legal only then | Keeps the learning target's max over legal next actions defined; waiting still earns the teammate's team reward, so treating it as worth 0 is wrong; MAPPO and the classical planners also stay; an always-legal stay would give DQN an option the others lack | 2026-11-12 |
| D2a | Q-network inputs | Complete MAPPO actor inputs: `global_obs` and `global_merge_obs` (8 map channels total), `vector` (robot identity), `comm_candidates`, and `comm_status`. The legal mask is applied to the output only | Matches the information available to MAPPO; giving the mask as an input channel is a later ablation if DQN struggles. Original choice 2026-11-13; complete input list confirmed 2026-11-16 | 2026-11-16 |
| D2b | Q-network architecture | b1: fully convolutional encoder-decoder with skip connections, producing a 64 x 64 Q-map | The same learned scoring rule applies across locations; spatial detail is preserved while gathering wider context. This encourages transfer to new maps without guaranteeing it. | 2026-11-16 |
| D2c | One network per robot or shared | One network shared by all robots, each robot feeding its own observation | Same as MAPPO (`share_policy=True`); doubles the data; works for any team size | 2026-11-13 |
| D2d | Where the non-map inputs join the spatial features | Separate map and non-map branches; broadcast the learned non-map summary over the compressed map and concatenate before decoding | Keeps the initial map processing smaller while allowing location scores to depend on the complete actor inputs | 2026-11-16 |
| D2e | Network widths | Wider version: encoder channels 32, 64, 128, 128, 128 at grids 64, 32, 16, 8, 4 per side; non-map summary length 128; decoder follows the reversed scales with skips | Chris chose the wider of the two proposed capacities; any learning benefit over the small candidate remains unmeasured | 2026-11-16 |
| D2f | Spatial reduction/expansion | Fixed resizing: 2 x 2 max pooling to halve the grids; bilinear interpolation to double them | Keeps resizing rules fixed while convolutions learn features at each scale; skips carry finer spatial detail | 2026-11-16 |
| D2g | Convolution blocks, summary layer, output layer, and initialization | Two 3 x 3 convolution/ReLU pairs per spatial block; linear/ReLU/LayerNorm non-map branch; linear 1 x 1 Q output; MAPPO-style orthogonal initialization | Two convolutions provide more processing between resizes; the raw output represents Q-values rather than probabilities | 2026-11-16 |
| D3a | Replay observation precision | float16 storage for map tensors in v1; samples convert back to float32 | Roughly halves replay RAM versus float32; the round-trip test checked observations from both sensors | 2026-11-26 |
| D4 | First Ada pilot | 10,000 replay slots, batch size 16, warm-up of 512 robot transitions, an update every 8 environment steps, a target copy every 100 updates, and epsilon decaying from 1.0 to 0.1 over 4,096 environment steps | Gives a bounded run with a roughly 1.23 GiB replay footprint and enough updates to check how training behaves on Ada. Pilot settings are provisional. | 2026-11-30 |

## First Ada pilot

The [pilot config](../../experiments/dqn_omni_3p5_pilot_v1.json) uses one
training seed, four simulator workers, 360° sensing, belief routing, perfect
sharing, and the original map splits. The budget of 4,096 environment steps
counts steps across all workers. Each environment step contributes two robot
transitions, one per robot. The learner uses Adam at `0.0001`, discount `0.99`,
and smooth L1 loss, which reduces the influence of unusually large prediction
errors. The exploration probability decays from the start of collection, with
fully random legal actions forced during replay warm-up.

The standard CLI dispatches to DQN when the configuration includes `dqn`.
The pilot writes evaluation weights at step zero and at the end. If Slurm
signals an early stop, the last saved weights can still be loaded for inference.
The pilot checkpoints store weights only. Exact training resume requires
persisting replay, optimizer, target network, random generator, and world
state in a later change.

### Start the Ada jobs

On Ada, run from the Explore-Bench checkout. Update the checkout to include
the DQN commits through `d038b53`. A working `.conda-env/bin/python` is required.
If the environment needs setup, follow the [compute-allocation setup](../setup.md#one-setup-command).
Use a fresh collection ID if any previous attempt already wrote stage outputs.

```bash
cd ~/Explore-Bench
git pull --ff-only origin master
git log -3 --oneline
RUN=dqn_omni_pilot_01
CONFIG=experiments/dqn_omni_3p5_pilot_v1.json
bash hpc/jobs/mappo/submit.sh train "$RUN" "$CONFIG" --partition=ada
```

The wrapper prints a Slurm job ID. Use `squeue -u "$USER"` for queue state and
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,ReqMem,MaxRSS` after
substituting that ID. Read the job-step rows as well as the parent row for
memory accounting. Look for `COMPLETED` and exit code `0:0` before submitting
the next stage. Also check that the training manifest reports `"status": "complete"`
and `"environment_steps": 4096`.
[Slurm accounting documentation](https://slurm.schedmd.com/sacct.html)

Submit each of the following separately after the previous stage succeeds.
Reassign `RUN` and `CONFIG` if you open a new shell.

```bash
bash hpc/jobs/mappo/submit.sh validate "$RUN" "$CONFIG" --partition=ada
bash hpc/jobs/mappo/submit.sh select   "$RUN" "$CONFIG" --partition=ada
bash hpc/jobs/mappo/submit.sh evaluate "$RUN" "$CONFIG" --partition=ada
bash hpc/jobs/mappo/submit.sh score    "$RUN" "$CONFIG" --partition=ada
```

From the repository root, the collection is `../slurm/data/dqn/$RUN/` and
logs are `../slurm/logs/dqn/$RUN/<stage>/<array-job-id>_0.{out,err}`. The
training files are in `train/seed_1/`. The final report is `scores/report.md`.
If training hits the time limit, the signal handler attempts to export the
latest weights and marks the attempt interrupted. For a complete pilot, use a
fresh collection ID and a longer time request if needed. Selection requires
a complete training attempt.

### Job counts, runtime, and resources

| Stage | Work in this pilot | Main outputs |
| --- | --- | --- |
| Prepare | Runs inside the submit wrapper. Reads existing maps, hashes them, and freezes 120 tasks with seeded starts and headings. | `tasks.json` |
| Train | Runs 4,096 joint-robot environment steps across four worlds. Warm-up finishes at step 256 and the pilot schedules 481 gradient updates. | `train/seed_1/manifest.json`, `updates.csv`, completed `episodes.csv` rows, two weight snapshots |
| Validate | Runs 20 validation tasks for each of two snapshots, up to 40,000 simulator steps total. | `validation/seed_1/` with per-checkpoint traces |
| Select | Ranks the two checkpoints by success rate, coverage AUC, capped time to 99%, then earlier step on a tie. | `selections/seed_1.json` |
| Evaluate | Runs the selected snapshot greedily on 80 familiar and 20 unseen tasks, up to 100,000 simulator steps total. | `evaluation/seed_1/` with episode, step, and robot traces |
| Score | Verifies the recorded results and aggregates metrics separately for familiar and unseen tasks. | `scores/` with CSVs, report, and input inventory |

The first Ada 360° training job (`26315`) completed in 16:16, and Slurm
reported 2.49 GiB MaxRSS for the batch step. Evaluation (`26322`) took
5:37:57 for 100 episodes, and scoring (`26323`) took 20 seconds. Validation
selected the step-zero checkpoint, which had 3 of 20 successes and 66.2%
mean final coverage. The step-4,096 checkpoint had 1 of 20 successes and
72.9% mean final coverage on the same tasks.

The two measured local optimizer rows landed at about 43.65 s (step 256)
and 49.99 s (step 264), measured inside the training loop. Extending that one
post-warm-up interval across the pilot gives about **52 minutes** as a local
reference. The original Ada planning estimate was **30–120 minutes for
training**. The observed result above supersedes it for this pilot.
For a timing scenario, if serial evaluation costs 0.05–0.20 wall-clock seconds
per decision and every episode reaches its cap, validation takes **33 minutes
to 2 hours 13 minutes** and evaluation **1 hour 23 minutes to 5 hours 33 minutes**.
These are scenario estimates. Ada throughput, early success, trace I/O, and queue
time determine the actual duration. Selection and scoring read existing files
and should take seconds to a few minutes. Queue waits apply to all jobs.
At 0.5 seconds per step, a capped 100,000-step evaluation would take almost
14 hours. Use the validation pace to decide whether to pass a longer
`--time` request for evaluation.

The wrapper requests **one node, one Slurm task, eight CPUs, 16 GiB RAM,
and a 12-hour wall-time limit per stage**. This pilot uses CPU PyTorch and
four simulator worker processes during training, with a learner process and
one PyTorch compute thread. Validation and evaluation each run one simulator
in series on CPU. The replay array capacity is about **1.23 GiB of host RAM**.
The remaining memory covers the simulator workers, model, optimizer, training
tensors, and interpreter. Each observed pilot weight file was about **9.2 MiB**.
Validation and evaluation also write full CSV traces. Each recorded grid
decision can create a team row and two robot rows, so trace disk usage grows
with the number of decisions. Replay lives in RAM during training.

Every stage uses the saved `.pgm` files under `onpolicy/onpolicy/envs/GridEnv/datasets/`.
The pilot inherits eight training maps, two validation maps, and two unseen
test maps from `config.py`. Training samples a saved map and seeded spawn poses
at each reset. Task preparation records fixed starts on those same files.
Map generators and the frozen `rooms_v1` and HouseExpo suites belong to other
experiments. The simulator builds a fresh robot belief map from sensor readings
during each episode.

## Expanded two-sensor baseline

The expanded configs use the same 40 newly generated training layouts, four
separate validation layouts, and 32 unseen layouts for both sensors. The unseen
split keeps the original two test layouts and all 30 `rooms_v1` maps. The
previously frozen test maps stay held out from training and checkpoint
selection. The new generated maps omit solid courtyards. The existing
`rooms_v1` maps stay intact for historical comparisons. Some courtyard
layouts have a coverage ceiling below 99%, so include coverage and AUC
alongside raw success when interpreting that suite.

Each sensor trains five independent seeds, with four workers per seed,
65,536 environment steps per run, and checkpoints at 0, 32,768, and 65,536.
Replay uses 25,000 float16 slots (about 3.07 GiB), 2,048 initial random
robot transitions, and samples of 16. Epsilon declines from 1.0 to 0.1 over
50,000 environment steps. Both sensor arms use belief routing, perfect
sharing, the same task starts, and the same reward and training settings.
Training draws maps at reset with replacement. The episode CSV records map
exposure for completed episodes so we can check the mix afterward.

Five seeds follow the original MAPPO Ada design. A seed identifies one full
training run, with its own initial network and seeded experience stream. It
does not identify a robot, worker, or map. Both robots in a worker use the
same policy weights, and the four workers feed one learner. The same seed
IDs in the two sensor arms let us organize paired comparisons. The sensors
produce different observations and trajectories, so each run learns its own
weights. The earlier MAPPO new-map campaign re-tested existing checkpoints on
new test maps. This DQN campaign actually trains on the new training split.
The original MAPPO runs used 1,024,000 steps per seed, so the DQN baseline is
an expanded run with a smaller training budget.

The original 360° Ada pilot took 16:16 for 4,096 steps. At that same throughput
the longer run would take about 4 hours 20 minutes per seed. Sensor cost,
map geometry, and the longer greedy phase can change that rate. The wrapper
requests 12 hours per training job by default. Validation compares three
checkpoints on 40 tasks per seed. After selection, sharding evaluation by map
creates 360 jobs per sensor, each running ten starts. Cap array concurrency
to suit cluster capacity. The two collections are scored separately.

### Submit both sensors with one command

From the existing clean Ada checkout, use a new collection tag:

```bash
cd ~/Explore-Bench
bash hpc/jobs/dqn/submit_suite.sh baseline_01
```

The launcher queues all five stages for each sensor. Each downstream array
waits for the entire preceding array to finish successfully. This lets either
sensor advance at its own pace. Evaluation is planned from frozen maps and
training seed IDs at submission, then loads each selected checkpoint when its
job starts. Scoring waits for every evaluation shard. The launcher lists the
ten Slurm job IDs in `~/slurm/data/dqn/dqn_suite_baseline_01/jobs.tsv` as each
is accepted. If submission itself fails partway through, use that file to
identify which stages were already accepted. The launcher rejects an existing
collection tag to prevent duplicate submissions.
[Slurm array dependencies](https://slurm.schedmd.com/job_array.html#job_dependencies)

### Submit stages manually for an existing collection

For manual runs from a clean Ada checkout containing the expanded configs:

```bash
for SENSOR in omni four_beam; do
  RUN="dqn_${SENSOR}_baseline_01"
  CONFIG="experiments/dqn_${SENSOR}_3p5_baseline_v1.json"
  bash hpc/jobs/mappo/submit.sh train "$RUN" "$CONFIG" --partition=ada
done
```

Run `validate`, then `select`, with the same collection and config. Wait for
all five array tasks to succeed before submitting the next stage. Once all five
selections exist per sensor, run the map shards for that collection:

```bash
EXPLORE_MAPPO_CONTROLLERS=dqn \
EXPLORE_MAPPO_CONCURRENCY=8 \
EXPLORE_MAPPO_SELECTIONS="$HOME/slurm/data/dqn/$RUN/selections" \
  bash hpc/jobs/mappo/submit_baselines.sh "$RUN" "$CONFIG" --partition=ada --time=04:00:00
```

Once the evaluation array completes successfully, run `submit.sh score` for
that collection. The scorer pools the map shards by seed and suite. The suite
keeps step zero as a validation reference and selects only from the two trained
checkpoints. Report each winner's validation metrics against its own step-zero
reference alongside the held-out scores. The original pilot's selection rule
still permits step zero.

### Q-network input audit (2026-11-16)

The original D2a description omitted two MAPPO actor inputs. In addition to
the eight map channels and robot identity, the actor consumes `comm_candidates`
[K, 5] (map-patch summaries) and `comm_status` [8] (radio state). Both are
present even in `perfect` and `none` modes. `MIXBase` processes these alongside
identity in its non-map branch (onpolicy/onpolicy/algorithms/utils/mix.py).
Constructing the default actor confirmed eight map channels and 50 non-map
values: 8 x 5 candidate values, 8 status values, and 2 identity values.
Chris chose the complete MAPPO actor inputs on 2026-11-16. The frontier mask
remains an output filter; `frontier_goal` translates selected actions into
requests. Neither DQN helper array is a network input. Receiving radio-related
inputs does not add a transmission action: v1 still requests SILENCE.

For the default actor, MAPPO concatenates `global_merge_obs` then `global_obs`
along the channel axis. Its separate non-map branch concatenates flattened
`comm_candidates`, `comm_status`, then `vector`. With K candidate patches and
N robots, the latter has 5K + 8 + N values per robot (50 for K=8, N=2).
These are local actor inputs, not the privileged critic observation.

Chris chose separate branches for D2d on 2026-11-16: process the non-map values
separately and broadcast their learned summary into the compressed map before
decoding. Concatenating the summary with the map features preserves spatial
weight sharing and keeps the full-resolution input at eight channels.

`actor_inputs` in explore_bench/dqn.py prepares these two arrays. Tests compare
both directly with MAPPO's own preprocessing, check that DQN helpers and
critic-only fields are ignored, and reject batch dimensions that could mix
different robots' input values. `QNetwork` consumes the arrays using the
architecture selected in D2b-D2g.

### Selected widths for D2e (2026-11-16)

Chris chose the wider candidate. A feature channel is a learned map of pattern
responses, distinct from the eight fixed observation channels. The widths
below belong to the implemented separate-branch encoder-decoder with skips.

| Encoder grid | Selected feature channels |
|---|---|
| 64 x 64 | 32 |
| 32 x 32 | 64 |
| 16 x 16 | 128 |
| 8 x 8 | 128 |
| 4 x 4 | 128 |

The non-map branch produces a 128-value learned summary. Repeat that summary
over the 4 x 4 grid and concatenate with the 128 map feature channels: the
combined representation has shape [batch, 256, 4, 4]. Concatenation stacks
channels rather than adding their values. Decode through the reversed grid
scales, with the corresponding encoder features as skips, ending in one score
per 64 x 64 location. The wider selection increases representational capacity
and computation; its learning benefit is not established by choosing it.

Chris chose fixed resizing for D2f on 2026-11-16. Halve each grid with 2 x 2
max pooling, and double it with bilinear interpolation; separate convolutions
learn features at each scale. Pooling keeps each patch's largest feature
response; interpolation forms weighted averages of nearby responses. Learned
resizing was the alternative; neither has been compared for DQN learning here.

### Selected layer recipe for D2g (2026-11-16)

Chris chose the proposed two-convolution recipe. It builds on the chosen
widths, separate branches, skip connections, and fixed resizing:

- Each spatial block uses two learned 3 x 3 convolutions, each followed by
  ReLU (rectified linear unit, `max(0, x)`). Each convolution has stride 1 and
  one zero-padding cell on every side, retaining its input grid dimensions.
  Two such filters give a 5 x 5 receptive field within that grid: the region
  that can affect one output feature. Like MAPPO's convolution stages, these
  blocks use ReLU without extra feature-normalization layers.
- The non-map branch uses one linear layer from 5K + 8 + N values to 128,
  followed by ReLU and LayerNorm(128), mirroring MAPPO's non-map branch at
  the chosen wider width. Layer normalization rescales each sample's hidden
  summary; it does not mix different robots' samples or normalize Q-values.
- After concatenating the two branches at 4 x 4, a spatial block combines
  the 256 channels into 128. At every decoder stage, double the grid with
  bilinear interpolation (`align_corners=False`), concatenate the matching
  encoder skip, and apply a spatial block.
- A final 1 x 1 convolution maps 32 features to one raw Q-value per location.
  It has no output activation or probability normalization: Q-values estimate
  discounted future learning reward and need not lie in [0, 1] or sum to 1.
- Start convolution and linear weights with MAPPO's orthogonal initialization
  and zero biases; use gain sqrt(2) for layers followed by ReLU and gain 1 for
  the linear Q output. Keep LayerNorm's default initial scale 1 and offset 0.
  Initialization sets starting weights before any learning takes place.

The resulting implemented shapes, per sample, are:

| Stage | Input channels | Output shape (channels x rows x columns) |
|---|---|---|
| Encoder 0 | 8 | 32 x 64 x 64 |
| Pool, encoder 1 | 32 | 64 x 32 x 32 |
| Pool, encoder 2 | 64 | 128 x 16 x 16 |
| Pool, encoder 3 | 128 | 128 x 8 x 8 |
| Pool, encoder 4 | 128 | 128 x 4 x 4 |
| Concatenate summary, fusion block | 128 + 128 | 128 x 4 x 4 |
| Resize, skip 3, decoder 3 | 128 + 128 | 128 x 8 x 8 |
| Resize, skip 2, decoder 2 | 128 + 128 | 128 x 16 x 16 |
| Resize, skip 1, decoder 1 | 128 + 64 | 64 x 32 x 32 |
| Resize, skip 0, decoder 0 | 64 + 32 | 32 x 64 x 64 |
| Linear Q output | 32 | 1 x 64 x 64 |

Two convolutions per block provide more local processing between resizes than
the one-convolution alternative, at the cost of another set of weights and
computation. This design choice does not establish that the extra capacity
improves learning.

For K=8 and N=2, `QNetwork` has 2,397,985 learned parameters, matching the
analytical count for the selected recipe. The one-convolution alternative
would have had 1,420,129. These counts include convolution/linear biases and
the summary LayerNorm scale and offset; they describe model size, not learning
results.

### D2 implementation notes

- `actor_inputs` prepares the two selected branches and matches MAPPO's input
  ordering. It excludes DQN helper arrays and privileged critic fields.
- `QNetwork` accepts [batch, 8, 64, 64] maps and [batch, 5K + 8 + N] non-map
  values, and returns raw Q-values [batch, 64, 64]. The batch may mix robots
  and replay samples; the network shares weights without mixing batch rows.
- Tests verify the concrete shape at every external boundary, the exact
  2,397,985 parameter count for K=8/N=2, finite forward and backward passes,
  both input branches receiving gradients, sample independence, and an
  unrestricted linear Q output. These are architecture checks, not evidence
  that the network has learned an exploration policy.

## Replay-buffer decision audit

Each environment step creates one transition per robot for the shared network:
its actor observation, selected Q-map action, learning reward, final/next actor
observation, and whether success truly terminated the episode. The two robots
usually receive the same team reward in v1, but their observations and actions
are distinct examples. The current-state legal mask is unnecessary after its
action is stored; the next-state mask is needed for the legal-action maximum.
`frontier_goal` is used only to execute the action and is not replayed.

For K=8 and N=2, one replayed transition stores two 8 x 64 x 64 map tensors
(state and next state), two small 50-value non-map vectors, a packed 4,096-bit
next-action mask (512 bytes), action, reward, and terminal state. Approximate
RAM by map storage type is:

| Capacity (robot transitions) | float32 maps | float16 maps | uint8 maps scaled to [0, 1] |
|---:|---:|---:|---:|
| 25,000 | 6.12 GiB | 3.07 GiB | 1.55 GiB |
| 50,000 | 12.25 GiB | 6.15 GiB | 3.09 GiB |
| 100,000 | 24.50 GiB | 12.29 GiB | 6.19 GiB |

The table keeps the non-map vectors in float32 and packs only the legal mask.
It excludes NumPy object overhead and training/checkpoint state, so it is a
lower bound. Existing MAPPO Slurm jobs request 16 GiB. Saving replay for exact
resume also makes training checkpoints correspondingly large.

D3a selects float16 for v1. It halves map memory relative to float32 and
rounds the map values on write. Sampling converts them back to float32 for
training. The non-map inputs and rewards stay in float32. The table gives
memory estimates to use when choosing the capacity for the first run.

### Replay implementation

- [ReplayBuffer](../../explore_bench/replay.py) takes capacity in robot
  transitions, the number of non-map input values, and an explicit map dtype.
  The fixed-size NumPy arrays live in system RAM. All fields for one robot
  share a slot index. Writing past the last slot wraps to the beginning and
  overwrites the oldest entries.
- The caller gives `append_step` the pre-step actor dictionary, the chosen
  Q-map indices in robot order, and the result from `TrainingWorld.step`.
  It validates the chosen actions against the current mask and saves the
  prepared next inputs and mask from `final_observation`. The stored flag is
  `terminated`, so reaching the time cap still leaves a next-state value
  available to the learner.
- Each binary next-action mask occupies 512 bytes in replay's packed
  array. Sampling draws distinct slots uniformly within a batch
  with a caller-supplied NumPy random generator. The resulting batch contains
  float32 inputs and rewards, int64 action indices, and boolean next masks
  and termination flags. The trainer moves sampled data to its device.
- The DQN tests cover wraparound, preservation of robot rows, validation
  before a write, and round trips through real one-step timeouts with both
  sensors. On those observations, every map channel stayed within
  `2**-12` absolute error after float16 storage. Float32 preserved the
  prepared values exactly. The trainer uses the selected float16 map storage
  and takes the replay capacity from the experiment settings.

## Proposed extensions (not in v1)

- **Rotate in place (proposed by Chris, 2026-11-13), four-beam only.** The
  four beams point at heading + 0/90/180/270 degrees
  (`FourBeamSensor.measure`, onpolicy/onpolicy/envs/GridEnv/sensors.py), and
  heading follows the last move (`calculate_pose`, GridEnv.py:822), so a robot
  only gets axis-aligned or diagonal beams by driving. A "turn 45 degrees"
  action would sense new directions without moving. It would be a few extra
  non-map outputs beside the Q-map, plus a new request type in
  `Session.step_request`, which is a new environment semantics version.
  MAPPO, Cost and MMPF cannot rotate, so it is an arm of its own: DQN with and
  without rotation on four-beam, asking whether an explicit sensing action
  helps when sensing is poor. With 360 degree sensing rotation changes nothing.
- **More than two robots.** The shared network itself handles any count, but
  configuration is frozen to 2 (explore_bench/config.py:115) and two inputs
  depend on team size: the identity one-hot has one entry per robot, and
  position markers are scaled by 255 // (1 + ... + N) (session.py:80,
  observations.py). A network trained with 2 robots therefore cannot run 3
  as is; decide how to encode identity before scaling the team.

### D1 implementation notes

- `Session.frontier_targets` (explore_bench/session.py) returns exactly the
  candidates `route()` can move to, from one connected-component pass instead
  of one A* search per candidate. Tested against `route()` in both
  navigation modes, including the no-corner-cutting rule (tests/test_dqn.py).
- `frontier_qmap` (explore_bench/dqn.py) adds `frontier_mask` [2, 64, 64] and
  `frontier_goal` [2, 64, 64, 2] to the actor observation, only when the
  configuration has a `dqn` key.
- Probe, random controller, 300 steps on room_1, square_loop and
  rooms_v1_seed_1: 2.0-5.0 legal actions per robot and step (of 4,096); two
  targets shared a Q-map cell 2 times in 6,971 (the nearest-to-centre rule
  almost never matters); no empty masks; about 5 ms per step for the mask
  against 160-220 ms for the whole step.
