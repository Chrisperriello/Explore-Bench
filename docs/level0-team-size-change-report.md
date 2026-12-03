# Level-0 team size change review

This report documents a working-tree patch made when I interpreted a request for a code walkthrough as permission to edit. The user clarified that the request was for an explanation. The three prior edits are available for review. This documentation turn adds only this report.

The patch contains one production change and two test changes. The production change lets the versioned Level-0 configuration loader accept two, three, or four robots. The simulator and training code already used the configured count when allocating most of their inputs and state. The test changes exercise four robots through that existing machinery and check that a saved model still belongs to the team size it was trained for.

## 1. Configuration validation

In [`configuration()`](../explore_bench/config.py#L137), the patched block runs after the loader copies `DEFAULT` and overlays the supplied JSON. This is the entry point used by `python -m explore_bench prepare`, `train`, and scripted `evaluate`. Before the patch, a JSON file containing `"num_agents": 4` could be read successfully but would fail validation before task generation, simulator construction, or training.

```diff
-    if not isinstance(value["num_agents"], int) or value["num_agents"] != 2:
-        raise ValueError("v1 is frozen to two robots")
+    if type(value["num_agents"]) is not int or not 2 <= value["num_agents"] <= 4:
+        raise ValueError("num_agents must be an integer from 2 to 4")
```

The new predicate checks for a JSON integer and applies an inclusive range. `2`, `3`, and `4` pass this check. The strings `"4"`, floats such as `4.0`, booleans, and counts outside the range fail and get an error that states the accepted inputs. The lower bound keeps the scope to multi-robot work. The upper bound is the scope I chose for adding two robots to the current two-robot experiment. Four is a validation limit in this patch. It is a different question from the maximum number of robots that any part of the simulator could represent. Three was included as the intermediate count. The prior turn checked that it loads through the configuration entry point, while the end-to-end tests target two and four.

The default value in `DEFAULT` is still `2`. Neither the resolved settings nor the configuration digest of an existing two-robot experiment changes solely because the validator now admits more counts. Changing the experiment's `num_agents` to `4` does change its digest. Task tables and model checkpoints use that digest, so the four-robot configuration gets its own artifacts. MAPPO training resume also checks source hashes, which is a separate condition discussed below. [Default settings and digest](../explore_bench/config.py#L18) · [Task-table checks](../explore_bench/evaluation.py#L27)

## 2. MAPPO test fixture and coverage

### Pass the robot count through a real configuration file

The fixture in `tests/test_mappo_pipeline.py` already creates three small occupancy grids for the train, validation, and test splits. It writes a configuration file and calls `configuration(path)`. The patch gives that fixture access to Pytest's `request` object and writes the requested count into the JSON.

```diff
-def spec(tmp_path):
+def spec(tmp_path, request):
```

```python
"num_agents": getattr(request, "param", 2),
```

The `request.param` value is supplied by the test argument when the fixture is indirectly parameterized. The fallback is two for tests that use the fixture normally. Passing the value through JSON is important here because a test could construct an otherwise valid spec and overwrite `spec["num_agents"]` after validation. That would exercise the downstream simulator while bypassing the exact code that previously rejected four robots. The patched fixture exercises the actual loader and lets the other tests continue using the familiar two-robot setup. The maps remain 12 by 14 cells. The fixture uses a 0.2 m sensor range, perfect sharing, one training environment, four decisions per rollout, and eight training decisions per complete run. [MAPPO fixture](../tests/test_mappo_pipeline.py#L27)

### Run the existing lifecycle with two and four robots

```python
@pytest.mark.parametrize("spec", [2, 4], indirect=True)
def test_real_training_resume_validation_selection_and_fresh_actor(spec, tmp_path):
```

`indirect=True` tells Pytest to pass `2` or `4` to the `spec` fixture and then give the test the loaded configuration. It runs the entire existing test once per count. This is more informative than checking a tensor in isolation because the count is exercised by fresh training, the rollout buffer, checkpointing, validation, selection, and final evaluation. [MAPPO lifecycle test](../tests/test_mappo_pipeline.py#L232)

For each count, the test trains one run for eight environment decisions and interrupts a second run after its first update at decision four. It resumes the interrupted run to decision eight and compares every final actor weight against the uninterrupted run with zero tolerance. It also checks for optimizer state and the value normalizer's saved statistics. MAPPO's **actor** chooses actions. Its **critic** estimates future return during training. The optimizer and value normalizer are part of continuing a training run from the same state, whereas the actor alone is enough to select actions during evaluation.

The test then prepares task tables, evaluates checkpoint candidates on validation tasks, selects a checkpoint, and runs the selected actor on the separate `unseen` test split. It validates the recorded rows and checks that evaluation leaves the actor weights identical. Finally, an existing subprocess check loads the actor in a fresh Python process and checks that the MAPPO trainer was never imported. These are workflow checks on small test fixtures. They record whether each stage consumes the preceding stage's artifacts correctly. They supply no estimate of exploration quality on the benchmark maps. [Resume, selection, and inference assertions](../tests/test_mappo_pipeline.py#L235)

### Check both directions of a team-size mismatch

```python
incompatible = dict(spec, num_agents=4 if spec["num_agents"] == 2 else 2)
with pytest.raises(ValueError, match="checkpoint/environment contract mismatch"):
    ActorController(choice["checkpoint"], incompatible)
```

The new check copies the experiment configuration and changes only the number of robots. In the two-robot test instance it tries a four-robot configuration against the two-robot checkpoint. In the four-robot instance it tries the reverse. The test expects the checkpoint configuration check to reject both attempts. That matters because accepting four in the loader could otherwise be mistaken for permission to run a legacy two-robot actor with a larger observation vector. The following evaluation still uses the correctly matched configuration and actor. [New assertion](../tests/test_mappo_pipeline.py#L259) · [MAPPO checkpoint loader](../explore_bench/mappo.py#L54)

## 3. DQN training and evaluation test

### Set up a short four-robot run with real optimizer updates

The new DQN test calls the existing `make_spec()` fixture helper with `num_agents=4` and a small DQN recipe. The helper serializes those values to JSON and runs the normal loader. The presence of the `dqn` key routes the shared `train()` entry point to DQN, short for **Deep Q-Network**. DQN learns to score the expected return of choosing an action and uses a replay buffer to store experience for later updates. [DQN fixture and test](../tests/test_dqn.py#L22) · [Training dispatch](../explore_bench/training.py#L28)

```python
spec = make_spec(tmp_path, num_agents=4, dqn={
    "replay_capacity": 16, "batch_size": 4, "warmup_transitions": 4, "update_interval": 4,
})
run = train(spec, tmp_path / "training", 1, allow_dirty=True)
assert run["updates"] == 2
```

The replay buffer can hold 16 individual robot transitions. Four robots supply up to four transition records from one simulator decision, which is enough to meet the four-record warm-up threshold. An update draws a batch of four transitions. The update interval is four environment decisions and the fixture allows eight total, so the test expects updates at decisions four and eight. Checking `updates == 2` means the test requires gradient updates in addition to successful network construction. The training seed is `1`. The test uses temporary outputs and opts into training from a dirty checkout so it can run during patch review. [DQN training loop and replay scheduling](../explore_bench/dqn_training.py#L135)

### Load the saved model and validate a recorded episode

```python
checkpoint = run["latest_checkpoint"]
with pytest.raises(ValueError, match="checkpoint/environment contract mismatch"):
    DQNController(checkpoint, dict(spec, num_agents=2))
controller = DQNController(checkpoint, spec)
task = task_for(spec, spec["maps"]["test"][0], 30001, "unseen")
output = tmp_path / "evaluation"
evaluate(spec, [task], output, controller, 1, controller.checkpoint_hash)
checked_rows(output)
```

First the test tries to load the four-robot checkpoint under a two-robot configuration and expects the manifest check to reject it. Next it loads the same checkpoint with four robots and evaluates it on one task from the fixture's test map. `30001` is the task seed used to draw the initial poses. It is independent of the training seed. The evaluation controller scores permitted actions, translates its choices into goals, and submits them to the shared session. `checked_rows()` checks the recorded configuration, task and traces, including the number and IDs of per-robot rows for each step. This test directly evaluates the latest checkpoint. The checkpoint selection lifecycle is covered separately by the MAPPO test above. [DQN checkpoint loader and inference](../explore_bench/dqn.py#L234) · [Raw output validation](../explore_bench/scoring.py#L55)

## 4. How the existing simulator uses the extra robots

1. **Spawn.** `task_for()` collects the free cells from an occupancy grid and calls `rng.sample(range(len(free)), spec["num_agents"])`. Four gives four distinct starting cells, assuming the map has at least four free cells. Each pose has a `[row, column]` location and a heading measured in radians. `Session.reset_task()` checks the pose count against the configured count, takes one sensor reading per robot, and initializes the maps and communication broker. [Task construction](../explore_bench/config.py#L231) · [Session reset](../explore_bench/session.py#L117)
2. **Act, move, and sense.** A controller supplies one goal and one communication action per robot. `Session.step_request()` expects goals with shape `(num_agents, 2)` and communication actions with shape `(num_agents,)`. The `2` is the row and column of a goal. For each robot, the session computes a route, executes at most one grid edge, records distance as cell displacement times the map resolution in meters, and senses from the resulting pose. The team decision counter advances after the loop. Cost and MMPF choose the goals through the classical planner adapter or can run in the separate standalone collector. The versioned adapter delegates movement to the same `Session` used for learned-policy evaluation. [Movement loop](../explore_bench/session.py#L257) · [Classical adapter](../explore_bench/controllers.py#L33) · [Collector option](../grid_simulator/collect_experiments.py#L969)
3. **Measure and record.** Team coverage is the union of cells sensed by any robot, divided by the number of explorable cells. If three robots sense the same cell, the union gains one cell. Total team path length is the sum of the individual distances in meters. The recorder has one row per robot per recorded step, and the scorer checks those row counts against the run configuration. A scoring invocation requires all its inputs to share the same robot count and other physical conditions, so two- and four-robot scores are produced separately. [Measurement](../explore_bench/session.py#L300) · [Trace checks](../explore_bench/scoring.py#L65) · [Scoring conditions](../explore_bench/scoring.py#L194)

## 5. Why adding robots and reusing a checkpoint are different problems

The configured count controls how many observations the simulator produces **and** how some individual observations are encoded. The following code builds a one-hot identity, a vector with a `1` in the current robot's slot and `0` elsewhere.

```python
raw_obs['vector'][e, agent_id] = np.eye(context.num_agents)[agent_id]
```

For a hypothetical robot 0, `[1, 0]` becomes `[1, 0, 0, 0]`. An actor shared across four robots can process four observations using the same weights. Each observation nevertheless has four identity entries, and a network built with two identity entries has a different input layer. In DQN, the non-map features for one robot have width `5K + 8 + N`, where `K` is the number of radio patch candidates and `N` is the team size. With `K = 4` in the test, this width grows from 30 to 32. The DQN network uses that width to construct its first non-map linear layer. [Identity encoding](../onpolicy/onpolicy/envs/GridEnv/observations.py#L174) · [DQN inputs](../explore_bench/dqn.py#L115) · [DQN linear layer](../explore_bench/dqn.py#L72)

MAPPO's critic also receives additional information during training. It gets two belief-map channels per robot, or four channels with two robots and eight with four. Its team communication feature vector has `3N + 2` values, so it grows from eight to fourteen. There is also a change in the numerical encoding of position maps. `self.augment = 255 // sum(range(1, count + 1))` changes the scale from `85` to `25`, and position markers multiply that scale by a one-based robot index. Consequently, a map channel can retain its width and height while the position marker values change. [Critic observation spaces](../onpolicy/onpolicy/envs/GridEnv/GridEnv.py#L153) · [Marker scale](../explore_bench/session.py#L76) · [Marker construction](../onpolicy/onpolicy/envs/GridEnv/observations.py#L133)

Fresh MAPPO training builds the actor and critic from the observation spaces created by the four-robot session. Fresh DQN training reads the non-map input width from a real observation. The old checkpoint can still be evaluated with its original two-robot configuration. Reusing the same weights across counts would need a consistent observation representation, such as fixed-width teammate features, and training and evaluation with that representation. The patch does not introduce that architecture. A separate implication is that an older MAPPO **training resume** requires the original source revision even at two robots. Resume compares hashes of Python source files, and modifying the validator changes the hash of `config.py`. [MAPPO construction](../explore_bench/training.py#L58) · [DQN construction](../explore_bench/dqn_training.py#L121) · [Resume checks](../explore_bench/checkpoints.py#L59)

## 6. Verification record and experiment limits

The prior turn ran the following command from the repository root after putting the bundled `onpolicy` package on the Python import path. It reported **49 passed**.

```sh
PYTHONPATH="$PWD/onpolicy:$PWD" .venv/bin/python -m pytest -q \
  tests/test_mappo_pipeline.py tests/test_dqn.py tests/test_level0_data_collection.py
```

The initial direct test invocation failed at collection because the checkout's nested `onpolicy` package was missing from the import path. The command above resolved that environment issue. Separate temporary-directory checks ran public `prepare` and `evaluate` commands for Cost and MMPF with four robots, a two-decision cap, and one held-out task per method. Both methods produced traces that passed `checked_rows()`. The prior turn also checked that a three-robot configuration resolves through `configuration()`. This documentation turn inspected the diff and did not rerun the simulations or learner tests.

The named cluster configurations were outside the patch. The legacy Level-0 and paper-consistency suite generators each contain a separate exact-two check, so their existing suite files still require two robots. The four-robot smoke tests use local CPU runs and do not establish cluster throughput, constrained-radio behavior at four robots, or learning quality. The versioned evaluator and standalone collector also have distinct transition paths, so benchmark comparisons should use one documented path and match the routing, sensing, clock, and communication conditions across methods. [Level-0 suite guard](../hpc/tasks/generate_level0_tasks.py#L79) · [Paper-consistency suite guard](../hpc/jobs/paper_consistency/generate_tasks.py#L50) · [Session transition contract](../explore_bench/session.py#L1)

For interpreting a future team-size experiment, one environment decision allows up to two grid-edge moves for a two-robot team and up to four for a four-robot team. At a fixed environment-step training budget, the learner also receives twice the number of robot samples with four robots. In a communication condition with a per-sender allowance, four senders can have twice the aggregate allowance, while a shared channel can still limit what is delivered. A same-length episode comparison therefore answers how much the team discovers under the same decision horizon. An equal-distance, equal-sample, or equal-team-radio-budget comparison would answer a different question about resource efficiency. These are distinctions for interpreting results once a scaling experiment is run. [MAPPO sample dimensions](../explore_bench/training.py#L84) · [Per-sender budget](../onpolicy/onpolicy/envs/GridEnv/communication.py#L93)
