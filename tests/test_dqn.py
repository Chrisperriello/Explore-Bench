"""DQN building blocks, checked stage by stage (docs/dqn/plan.md)."""

import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from explore_bench.config import DATASETS, configuration, task_for
from explore_bench.dqn import QNetwork, actor_inputs, action_cell, action_index, frontier_qmap, masked_argmax, qmap_cell, request
from explore_bench.replay import ReplayBuffer
from explore_bench.session import Session, frontier_candidates
from explore_bench.worlds import TrainingWorld
from onpolicy.envs.GridEnv.communication import FREE, UNKNOWN


def make_spec(tmp_path, **extra):
    """Three tiny walled rooms, as in tests/test_mappo_pipeline.py."""
    maps = []
    for index in range(3):
        grid = np.full((12, 14), 254, dtype=np.uint8)
        grid[0, :] = grid[-1, :] = 0
        grid[:, 0] = grid[:, -1] = 0
        grid[5, 3 + index] = 0
        path = tmp_path / "map_{}.pgm".format(index)
        Image.fromarray(grid).save(str(path))
        maps.append(str(path))
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(dict({"name": "test", "maps": dict(zip(("train", "validation", "test"), [[m] for m in maps])),
        "sensor_range": 0.2, "max_steps": 4, "training_seeds": [1, 2],
        "communication": {"mode": "perfect", "candidate_count": 4, "tile_size": 4},
        "training": {"num_envs": 1, "rollout_length": 4, "total_steps": 8, "checkpoint_interval": 4,
                     "ppo_epochs": 1}}, **extra)), encoding="utf-8")
    return configuration(path)


@pytest.fixture
def spec(tmp_path):
    return make_spec(tmp_path)


def test_four_robot_training_and_evaluation(tmp_path):
    from explore_bench.dqn import DQNController
    from explore_bench.evaluation import evaluate
    from explore_bench.scoring import checked_rows
    from explore_bench.training import train

    spec = make_spec(tmp_path, num_agents=4, dqn={
        "replay_capacity": 16, "batch_size": 4, "warmup_transitions": 4, "update_interval": 4,
    })
    run = train(spec, tmp_path / "training", 1, allow_dirty=True)
    assert run["updates"] == 2
    checkpoint = run["latest_checkpoint"]
    with pytest.raises(ValueError, match="checkpoint/environment contract mismatch"):
        DQNController(checkpoint, dict(spec, num_agents=2))
    controller = DQNController(checkpoint, spec)
    task = task_for(spec, spec["maps"]["test"][0], 30001, "unseen")
    output = tmp_path / "evaluation"
    evaluate(spec, [task], output, controller, 1, controller.checkpoint_hash)
    checked_rows(output)


@pytest.mark.parametrize("mode,candidates", [("perfect", 4), ("none", 8)])
def test_complete_actor_inputs_match_mappo_and_exclude_helper_arrays(tmp_path, mode, candidates):
    import torch

    from explore_bench.mappo import arguments
    from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor

    spec = make_spec(tmp_path, dqn={}, communication={
        "mode": mode, "candidate_count": candidates, "tile_size": 4})
    session = Session(spec)
    observation, _, _ = session.reset_task(task_for(spec, spec["maps"]["train"][0], 100001, "fixture"))
    # Distinct non-map values catch omissions and ordering errors even when
    # actual radio state happens to be identical across the two robots.
    observation["comm_candidates"] = np.arange(2 * candidates * 5, dtype=np.float32).reshape(2, candidates, 5)
    observation["comm_status"] = np.arange(16, dtype=np.float32).reshape(2, 8)
    actor = R_Actor(arguments(spec), session.observation_space[0], session.action_space[0])
    tensors = {key: torch.as_tensor(value) for key, value in observation.items()}
    maps, other = actor_inputs(observation)
    assert maps.shape == (2, 8, 64, 64)
    assert other.shape == (2, 5 * candidates + 8 + 2)
    assert maps.dtype == other.dtype == np.float32
    np.testing.assert_array_equal(maps, actor.base._build_cnn_input(tensors).numpy())
    np.testing.assert_array_equal(other, actor.base._build_mlp_input(tensors).numpy())
    # The input boundary is an explicit allowlist, even if the caller mixes
    # actor helpers or privileged critic data into the same dictionary.
    observation["frontier_mask"][:] = np.nan
    observation["frontier_goal"][:] = -999
    observation["agent_beliefs"] = np.full((2, 4, 64, 64), np.nan)
    after_maps, after_other = actor_inputs(observation)
    np.testing.assert_array_equal(maps, after_maps)
    np.testing.assert_array_equal(other, after_other)
    # Processing one robot's additional values never alters the other's row.
    observation["comm_candidates"][0] += 1
    changed = actor_inputs(observation)[1]
    assert np.any(changed[0] != other[0])
    np.testing.assert_array_equal(changed[1], other[1])


def test_actor_inputs_reject_mismatched_robot_batches():
    observation = {
        "global_obs": np.zeros((2, 4, 64, 64)),
        "global_merge_obs": np.zeros((2, 4, 64, 64)),
        # Without checking this dimension before flattening, a reshape could
        # silently divide one robot's eight patches between two robots.
        "comm_candidates": np.zeros((1, 8, 5)),
        "comm_status": np.zeros((2, 8)),
        "vector": np.eye(2),
    }
    with pytest.raises(ValueError, match="non-map inputs"):
        actor_inputs(observation)


def test_wider_q_network_shape_parameter_count_and_gradients():
    import torch

    network = QNetwork(non_map_size=50)
    assert sum(parameter.numel() for parameter in network.parameters()) == 2_397_985
    maps = torch.randn(3, 8, 64, 64, requires_grad=True)
    other = torch.randn(3, 50, requires_grad=True)
    q_values = network(maps, other)
    assert q_values.shape == (3, 64, 64)
    assert torch.isfinite(q_values).all()
    q_values.sum().backward()
    assert maps.grad is not None and torch.any(maps.grad != 0)
    assert other.grad is not None and torch.any(other.grad != 0)
    assert network.q_output.weight.grad is not None


def test_q_network_keeps_samples_separate_and_outputs_raw_values():
    import torch

    torch.manual_seed(0)
    network = QNetwork(non_map_size=50).eval()
    maps = torch.randn(2, 8, 64, 64)
    other = torch.randn(2, 50)
    with torch.no_grad():
        before = network(maps, other)
        maps[0] += 3
        other[0] -= 2
        after = network(maps, other)
    assert torch.any(after[0] != before[0])
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)

    # The last layer is linear: Q-values are reward estimates, not bounded
    # probabilities. A known bias must pass through unchanged.
    with torch.no_grad():
        network.q_output.weight.zero_()
        network.q_output.bias.fill_(-2.5)
        raw = network(maps, other)
    torch.testing.assert_close(raw, torch.full_like(raw, -2.5))


@pytest.mark.parametrize("maps_shape,other_shape", [
    ((2, 7, 64, 64), (2, 50)),
    ((2, 8, 64, 64), (2, 49)),
])
def test_q_network_rejects_wrong_input_shapes(maps_shape, other_shape):
    import torch

    with pytest.raises(ValueError):
        QNetwork(50)(torch.zeros(maps_shape), torch.zeros(other_shape))


def test_action_index_round_trips():
    for action in range(64 * 64):
        assert action_index(*action_cell(action, 64), 64) == action
    with pytest.raises(ValueError):
        action_cell(64 * 64, 64)


def test_every_map_cell_lands_in_one_qmap_cell():
    # 250 rows over 64 Q-map rows: each Q-map row covers 3 or 4 map rows,
    # and no Q-map row is empty.
    rows = Counter(qmap_cell((row, 0), (250, 250), 64)[0] for row in range(250))
    assert sorted(rows) == list(range(64))
    assert set(rows.values()) <= {3, 4}
    assert qmap_cell((249, 249), (250, 250), 64) == (63, 63)


def test_training_episodes_record_their_method(spec):
    world = TrainingWorld(spec, 1, 0, method="dqn")
    assert world.ledger.common["method"] == "dqn"
    # Worlds pickled before the method argument existed fall back to MAPPO.
    old = TrainingWorld(spec, 1, 0)
    del old.__dict__["method"]
    old.reset()
    assert old.ledger.common["method"] == "mappo"


def test_dqn_key_is_optional_and_validated(tmp_path):
    assert "dqn" not in configuration()
    assert make_spec(tmp_path, dqn={})["dqn"] == {}
    for bad in ({"typo": 1}, []):
        with pytest.raises(ValueError):
            make_spec(tmp_path, dqn=bad)


def test_learning_target_masks_illegal_actions_and_only_zeros_true_terminals():
    import torch

    from explore_bench.dqn_training import learning_targets

    scores = torch.tensor([[[500., 2.], [4., 300.]]] * 2, requires_grad=True)
    mask = torch.tensor([[[False, True], [True, False]]] * 2)
    targets = learning_targets(lambda maps, other: scores, None, None, mask,
                               torch.tensor([1., 1.]), torch.tensor([False, True]), 0.5)
    torch.testing.assert_close(targets, torch.tensor([3., 1.]))
    assert not targets.requires_grad


def test_dqn_cli_trains_and_scores_a_checkpoint(tmp_path):
    import torch

    from explore_bench.__main__ import main

    make_spec(tmp_path, dqn={"replay_capacity": 32, "batch_size": 2, "warmup_transitions": 4,
                            "update_interval": 2, "target_update_interval": 2, "selection_min_steps": 4})
    config = str(tmp_path / "configuration.json")
    tasks, train, validation, selection, evaluation, scores = (
        str(tmp_path / name) for name in ("tasks.json", "train", "validation", "selection.json", "evaluation", "scores"))
    assert main(["prepare", "--config", config, "--output", tasks]) == 0
    assert main(["train", "--config", config, "--seed", "1", "--output", train, "--allow-dirty"]) == 0
    checkpoints = sorted((tmp_path / "train" / "checkpoints").glob("step_*"))
    initial = torch.load(checkpoints[0] / "actor.pt", weights_only=True)
    final = torch.load(checkpoints[-1] / "actor.pt", weights_only=True)
    assert any(not torch.equal(initial[key], final[key]) for key in initial)
    manifest = json.loads((tmp_path / "train" / "manifest.json").read_text())
    assert (manifest["method"], manifest["replay_map_dtype"], manifest["updates"]) == ("dqn", "float16", 4)
    assert main(["validate", "--training-run", train, "--tasks", tasks, "--output", validation]) == 0
    assert main(["select", "--validation", validation, "--output", selection]) == 0
    selected = json.loads((tmp_path / "selection.json").read_text())
    assert {candidate["environment_steps"] for candidate in selected["candidates"]} == {0, 4, 8}
    assert selected["selected"]["environment_steps"] in (4, 8)
    assert main(["evaluate", "--selection", selection, "--tasks", tasks, "--output", evaluation]) == 0
    assert main(["score", "--inputs", evaluation, "--output", scores]) == 0
    assert "dqn,unseen" in (tmp_path / "scores" / "aggregate.csv").read_text()


@pytest.mark.parametrize("navigation", ["belief", "ground_truth"])
def test_frontier_targets_are_exactly_the_goals_route_can_move_to(tmp_path, navigation):
    session = Session(make_spec(tmp_path, dqn={}, navigation=navigation))
    session.reset_task(task_for(session.spec, session.spec["maps"]["train"][0], 100001, "fixture"))
    belief = np.full((12, 14), UNKNOWN, np.uint8)
    belief[1:4, 1:4] = FREE    # region A, holding the robot
    belief[4:10, 4:11] = FREE  # region C: touches A only at the corner (3,3)-(4,4)
    belief[1:3, 11:13] = FREE  # island B: cut off by unknown cells
    session.communication_broker.belief_maps[0] = belief
    session.agent_pos[0] = [2, 2]
    # A and C's frontier cells touch diagonally, so they form one frontier
    # group; C is larger, so that group's target cell lies in C.
    candidates = frontier_candidates(belief)
    assert [tuple(int(v) for v in cell) for cell in candidates] == [(1, 11), (4, 6)]  # B's, then A+C's (in C)
    oracle = [tuple(int(v) for v in cell) for cell in candidates if len(session.route(0, cell)) > 1]
    targets = session.frontier_targets(0)
    assert targets == oracle
    # Belief routing: A* may not cut the corner into C, and B is cut off, so
    # nothing is reachable. Ground-truth routing: the true map joins them all.
    assert len(targets) == (0 if navigation == "belief" else 2)


def test_qmap_holds_one_reachable_target_per_legal_cell(tmp_path):
    room = DATASETS + "room_1.pgm"
    spec = make_spec(tmp_path, dqn={}, sensor_range=3.5, max_steps=1000)
    session = Session(spec)
    actor, _, _ = session.reset_task(task_for(spec, room, 100001, "fixture"))
    assert actor["frontier_mask"].shape == (2, 64, 64)
    assert actor["frontier_goal"].shape == (2, 64, 64, 2)
    mask, goal = frontier_qmap(session)
    for agent in range(2):
        targets = session.frontier_targets(agent)
        assert targets
        legal = {tuple(cell) for cell in np.argwhere(mask[agent] == 1)}
        assert legal == {qmap_cell(target, session.gt_map.shape, 64) for target in targets}
        for row, column in legal:
            chosen = tuple(int(v) for v in goal[agent, row, column])
            assert chosen in targets and qmap_cell(chosen, session.gt_map.shape, 64) == (row, column)
        assert np.all(goal[agent][mask[agent] == 0] == -1)
    # MAPPO configurations keep their observation exactly as before.
    plain = Session(make_spec(tmp_path, sensor_range=3.5, max_steps=1000))
    actor, _, _ = plain.reset_task(task_for(plain.spec, room, 100001, "fixture"))
    assert "frontier_mask" not in actor and "frontier_goal" not in actor


def test_a_robot_with_no_reachable_frontier_can_only_stay(tmp_path):
    session = Session(make_spec(tmp_path, dqn={}))
    session.reset_task(task_for(session.spec, session.spec["maps"]["train"][0], 100001, "fixture"))
    belief = np.full((12, 14), UNKNOWN, np.uint8)
    belief[1:4, 1:4] = FREE    # robot 0's region has no frontier of its own...
    belief[4:10, 4:11] = FREE  # ...the nearby one is only reachable by cutting a corner
    session.communication_broker.belief_maps[0] = belief
    session.agent_pos[0] = [2, 2]
    assert session.frontier_targets(0) == []
    mask, goal = frontier_qmap(session)
    here = qmap_cell((2, 2), (12, 14), 64)
    assert mask[0].sum() == 1 and mask[0][here] == 1
    assert tuple(goal[0][here]) == (2, 2)
    observation = {"frontier_mask": mask, "frontier_goal": goal}
    actions = masked_argmax(np.random.default_rng(0).normal(size=(2, 64, 64)), mask)
    assert action_cell(actions[0], 64) == here
    np.testing.assert_array_equal(request(actions, observation)["motion_goals"][0], (2, 2))


def test_masked_argmax_and_request_only_use_legal_actions():
    mask = np.zeros((2, 64, 64), np.float32)
    goal = np.full((2, 64, 64, 2), -1, np.int64)
    mask[0, 3, 4] = mask[0, 10, 10] = mask[1, 0, 0] = 1
    goal[0, 3, 4], goal[0, 10, 10], goal[1, 0, 0] = (13, 17), (40, 41), (1, 2)
    q = np.zeros((2, 64, 64))
    q[0, 3, 4], q[0, 10, 10], q[0, 50, 50] = 1.0, 2.0, 99.0  # 99 is illegal
    q[1] = -5.0
    actions = masked_argmax(q, mask)
    assert [action_cell(a, 64) for a in actions] == [(10, 10), (0, 0)]
    observation = {"frontier_mask": mask, "frontier_goal": goal}
    np.testing.assert_array_equal(request(actions, observation)["motion_goals"], [(40, 41), (1, 2)])
    with pytest.raises(ValueError):
        request([action_index(50, 50, 64), actions[1]], observation)
    with pytest.raises(ValueError):
        masked_argmax(q, np.zeros_like(mask))


def test_legal_actions_drive_a_real_episode(tmp_path):
    spec = make_spec(tmp_path, dqn={}, sensor_range=3.5, max_steps=40)
    session = Session(spec)
    actor, _, _ = session.reset_task(task_for(spec, DATASETS + "room_1.pgm", 100001, "fixture"))
    rng = np.random.default_rng(0)
    start = session.measurement()["team_coverage_cells"]
    while not (session.terminated or session.truncated):
        before = [list(p) for p in session.agent_pos]
        actions = masked_argmax(rng.normal(size=(2, 64, 64)), actor["frontier_mask"])
        sent = request(actions, actor)
        (actor, _, _), _, _, _, _ = session.step_request(sent)
        np.testing.assert_array_equal(session.last_goals, sent["motion_goals"])  # executed = chosen
        for agent in range(2):  # one cell per step, toward the chosen frontier
            assert max(abs(a - b) for a, b in zip(session.agent_pos[agent], before[agent])) <= 1
    assert session.measurement()["team_coverage_cells"] > start


def replay_observation(values, actions):
    """Two distinct actor rows and sparse masks spanning different bytes."""
    maps = np.broadcast_to(np.asarray(values, np.float32)[:, None, None, None], (2, 4, 64, 64)).copy()
    mask = np.zeros((2, 64 * 64), np.float32)
    mask[np.arange(2), actions] = 1
    return {
        "global_obs": maps,
        "global_merge_obs": maps.copy(),
        "comm_candidates": np.zeros((2, 1, 5), np.float32),
        "comm_status": np.repeat(maps[:, :1, 0, 0], 8, axis=1),
        "vector": np.eye(2, dtype=np.float32),
        "frontier_mask": mask.reshape(2, 64, 64),
    }


def test_replay_wraps_and_samples_complete_robot_rows():
    replay = ReplayBuffer(3, non_map_size=15, map_dtype="float32")
    actions = np.array([7, 4095])
    old = replay_observation([0.1, 0.2], actions)
    new = replay_observation([0.3, 0.4], actions)
    final = replay_observation([0.5, 0.6], [8, 0])

    with pytest.raises(ValueError, match="number of stored"):
        replay.sample(1, np.random.default_rng(1))
    replay.append_step(old, actions, {
        "final_observation": (new, None, None), "reward": [[1], [2]], "terminated": False,
    })
    replay.append_step(new, actions, {
        "final_observation": (final, None, None), "reward": [[3], [4]], "terminated": True,
    })
    assert len(replay) == 3

    # The fourth entry overwrote only the first. The sampled fields all use
    # the same slots, including when a joint step wraps across the end.
    batch = replay.sample(3, np.random.default_rng(1))
    order = np.argsort(batch.rewards)
    np.testing.assert_array_equal(batch.rewards[order], [2, 3, 4])
    np.testing.assert_array_equal(batch.terminated[order], [False, True, True])
    np.testing.assert_array_equal(batch.actions[order], [4095, 7, 4095])
    np.testing.assert_array_equal(batch.maps[order, 0, 0, 0], np.array([0.2, 0.3, 0.4], np.float32))
    np.testing.assert_array_equal(batch.next_maps[order, 0, 0, 0], np.array([0.4, 0.5, 0.6], np.float32))
    np.testing.assert_array_equal(batch.other[order, -2:], [[0, 1], [1, 0], [0, 1]])
    np.testing.assert_array_equal(batch.next_other[order, -2:], [[0, 1], [1, 0], [0, 1]])
    assert batch.next_mask.dtype == np.bool_
    np.testing.assert_array_equal(
        np.nonzero(batch.next_mask[order].reshape(3, -1))[1], [4095, 8, 0])

    # The sample owns its values, so converting or editing a batch cannot
    # incidentally change the stored experience.
    batch.maps.fill(-1)
    assert np.all(replay.sample(3, np.random.default_rng(1)).maps >= 0)


def test_replay_rejects_an_invalid_step_before_overwriting_slots():
    replay = ReplayBuffer(2, non_map_size=15, map_dtype="float32")
    actions = np.array([7, 4095])
    actor = replay_observation([0.1, 0.2], actions)
    result = {"final_observation": (actor, None, None), "reward": [[1], [2]], "terminated": False}
    replay.append_step(actor, actions, result)
    rewards_before = replay.sample(2, np.random.default_rng(1)).rewards
    with pytest.raises(ValueError, match="illegal action"):
        replay.append_step(actor, actions[::-1], {**result, "reward": [[3], [4]]})
    np.testing.assert_array_equal(replay.sample(2, np.random.default_rng(1)).rewards, rewards_before)


@pytest.mark.parametrize("sensor", ["omnidirectional", "four_beam"])
def test_replay_world_timeout_and_float16_round_trip(tmp_path, sensor):
    spec = make_spec(tmp_path, dqn={}, sensor_type=sensor, sensor_range=3.5, max_steps=1)
    spec["maps"]["train"] = [DATASETS + "room_1.pgm"]
    world = TrainingWorld(spec, 1, 0, method="dqn")
    actor = world.current[0]
    maps, other = actor_inputs(actor)
    actions = masked_argmax(np.zeros_like(actor["frontier_mask"]), actor["frontier_mask"])
    result = world.step(request(actions, actor))
    assert result["truncated"] and not result["terminated"]
    final = result["final_observation"][0]
    final_maps, final_other = actor_inputs(final)
    reset_maps, _ = actor_inputs(result["observation"][0])
    assert not np.array_equal(final_maps, reset_maps)

    indices = np.random.default_rng(11).choice(2, size=2, replace=False)
    for map_dtype in ("float32", "float16"):
        replay = ReplayBuffer(2, non_map_size=other.shape[1], map_dtype=map_dtype)
        replay.append_step(actor, actions, result)
        batch = replay.sample(2, np.random.default_rng(11))
        assert batch.maps.dtype == batch.next_maps.dtype == np.float32
        assert batch.actions.dtype == np.int64
        np.testing.assert_array_equal(batch.maps, maps[indices].astype(map_dtype).astype(np.float32))
        np.testing.assert_array_equal(batch.next_maps, final_maps[indices].astype(map_dtype).astype(np.float32))
        np.testing.assert_array_equal(batch.other, other[indices])
        np.testing.assert_array_equal(batch.next_other, final_other[indices])
        np.testing.assert_array_equal(batch.next_mask, final["frontier_mask"][indices])
        np.testing.assert_array_equal(batch.actions, actions[indices])
        np.testing.assert_array_equal(batch.rewards, result["reward"][indices, 0])
        np.testing.assert_array_equal(batch.terminated, [False, False])
        if map_dtype == "float16":
            # Prepared image values lie in [0, 1]. Half precision rounds to
            # at most half a step (2**-12) below 1, including on real inputs.
            for actual, expected in ((batch.maps, maps), (batch.next_maps, final_maps)):
                per_channel_error = np.max(np.abs(actual - expected[indices]), axis=(0, 2, 3))
                assert np.all(per_channel_error <= 2 ** -12)
