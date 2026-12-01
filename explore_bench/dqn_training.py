"""Train the shared Q-network over the Level-0 simulator."""

import copy
import os
import signal
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .artifacts import Table, new_run, now, write_json
from .config import OBSERVATIONS, SEMANTICS, digest, dqn_settings, file_hash
from .dqn import QNetwork, actor_inputs, greedy_actions, request
from .recording import Recorder
from .replay import ReplayBuffer
from .worlds import WorldBatch


def collect_actions(network, actors, epsilon, rng, device):
    mask = np.concatenate([actor["frontier_mask"] for actor in actors])
    mask = mask.reshape(len(mask), -1)
    explore = rng.random(len(mask)) < epsilon
    actions = np.empty(len(mask), dtype=np.int64)
    for row in np.flatnonzero(explore):
        actions[row] = rng.choice(np.flatnonzero(mask[row]))
    if not explore.all():
        prepared = [actor_inputs(actor) for actor in actors]
        maps, other = [np.concatenate(parts)[~explore] for parts in zip(*prepared)]
        actions[~explore] = greedy_actions(network, maps, other, mask[~explore], device)
    return actions.reshape(len(actors), -1)


@torch.no_grad()
def learning_targets(target, next_maps, next_other, next_mask, rewards, terminated, gamma):
    # Replay stores the final observation before auto-reset. Only actual
    # termination removes the next-state term, even at the episode step cap.
    scores = target(next_maps, next_other).flatten(1)
    best = scores.masked_fill(~next_mask.flatten(1), -torch.inf).amax(dim=1)
    return rewards + gamma * best.masked_fill(terminated, 0.0)


def update_network(online, target, optimizer, batch, device, training):
    maps, other, actions, rewards, next_maps, next_other, mask, terminated = (
        torch.as_tensor(value, device=device) for value in (
            batch.maps, batch.other, batch.actions, batch.rewards, batch.next_maps,
            batch.next_other, batch.next_mask, batch.terminated))
    predicted = online(maps, other).flatten(1).gather(1, actions[:, None]).squeeze(1)
    expected = learning_targets(target, next_maps, next_other, mask, rewards, terminated, training["gamma"])
    loss = F.smooth_l1_loss(predicted, expected)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("non-finite DQN loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(online.parameters(), training["max_grad_norm"],
                                               error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), grad_norm.item()


def save_policy(output, spec, seed, steps, updates, network):
    parent = output / "checkpoints"
    parent.mkdir(exist_ok=True)
    destination = parent / "step_{:012d}".format(steps)
    if destination.exists():
        raise FileExistsError("checkpoint is immutable: " + str(destination))
    with tempfile.TemporaryDirectory(prefix=".pending_", dir=str(parent)) as pending:
        staging = Path(pending) / "checkpoint"
        staging.mkdir()
        torch.save(network.state_dict(), str(staging / "actor.pt"))
        write_json(staging / "manifest.json", {
            "status": "complete", "created_at": now(), "method": "dqn",
            "environment_steps": steps, "updates": updates, "training_seed": seed,
            "configuration": spec, "configuration_sha256": digest(spec),
            "environment_semantics": SEMANTICS, "observation_version": OBSERVATIONS,
            "actor_sha256": file_hash(staging / "actor.pt"),
            "training_run": str(output.resolve()), "non_map_size": network.non_map_size,
        })
        os.rename(str(staging), str(destination))
    return str(destination.resolve())


def train_dqn(spec, output, seed, device="cpu", stop_after_updates=None, allow_dirty=False):
    output = Path(output)
    knobs = dqn_settings(spec)
    training = spec["training"]
    budget = training["total_steps"]
    interval = knobs["update_interval"]
    if (budget // interval * interval) * spec["num_agents"] < knobs["warmup_transitions"]:
        raise ValueError("DQN step budget must allow an update after replay warm-up")
    if seed not in spec["training_seeds"]:
        raise ValueError("training seed must be declared in the experiment")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    record = new_run(output, spec, "training", method="dqn", training_seed=seed,
                     torch_version=torch.__version__, device=device,
                     device_name=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                     replay_map_dtype="float16", dqn_settings=knobs, resumed_from=None)
    steps = updates = 0
    worlds = recorder = table = None
    previous_handlers = {}
    stop_reason = None

    def request_stop(signum, frame):
        nonlocal stop_reason
        stop_reason = "signal_{}".format(signum)

    try:
        if record["repository_status"] and not allow_dirty:
            raise ValueError("tracked worktree is dirty; commit first or explicitly use --allow-dirty for development")
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        rng = np.random.default_rng(seed)
        worlds = WorldBatch(spec, seed, method="dqn")
        non_map_size = actor_inputs(worlds.observations[0][0])[1].shape[1]
        online = QNetwork(non_map_size).to(device)
        target = copy.deepcopy(online).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(online.parameters(), lr=training["learning_rate"])
        replay = ReplayBuffer(knobs["replay_capacity"], non_map_size, np.float16)
        recorder = Recorder(output, spec["thresholds"], full=False)
        table = Table(output / "updates.csv", ["environment_steps", "update", "elapsed_seconds", "epsilon",
                                              "replay_size", "loss", "grad_norm"])
        started = time.monotonic()
        last_checkpoint = 0
        record["latest_checkpoint"] = save_policy(output, spec, seed, steps, updates, online)
        write_json(output / "manifest.json", record)

        while steps < budget and stop_reason is None:
            actors = [observation[0] for observation in worlds.observations]
            fraction = min(1.0, steps / knobs["epsilon_decay_steps"])
            epsilon = knobs["epsilon_start"] + fraction * (knobs["epsilon_end"] - knobs["epsilon_start"])
            if len(replay) < knobs["warmup_transitions"]:
                epsilon = 1.0
            actions = collect_actions(online, actors, epsilon, rng, device)
            results = worlds.step([request(row, actor) for row, actor in zip(actions, actors)])
            steps += len(results)
            for actor, row, result in zip(actors, actions, results):
                replay.append_step(actor, row, result)
                for episode in result["episodes"]:
                    recorder.episodes.append(episode)

            if steps % interval == 0 and len(replay) >= knobs["warmup_transitions"]:
                batch = replay.sample(knobs["batch_size"], rng)
                loss, grad_norm = update_network(online, target, optimizer, batch, device, training)
                updates += 1
                if updates % knobs["target_update_interval"] == 0:
                    target.load_state_dict(online.state_dict())
                table.append(dict(environment_steps=steps, update=updates, elapsed_seconds=time.monotonic() - started,
                                  epsilon=epsilon, replay_size=len(replay), loss=loss, grad_norm=grad_norm))
                if updates == 1 or updates % 50 == 0:
                    print("update={} environment_steps={} loss={:.6g} epsilon={:.3f}".format(
                        updates, steps, loss, epsilon), flush=True)
                if stop_after_updates is not None and updates >= stop_after_updates:
                    stop_reason = stop_reason or "requested_update_limit"

            if steps % training["checkpoint_interval"] == 0 or steps == budget or stop_reason:
                record.update(latest_checkpoint=save_policy(output, spec, seed, steps, updates, online),
                              environment_steps=steps, updates=updates)
                last_checkpoint = steps
                write_json(output / "manifest.json", record)

        if last_checkpoint != steps:
            record["latest_checkpoint"] = save_policy(output, spec, seed, steps, updates, online)
        if stop_reason:
            record["stop_reason"] = stop_reason
        record.update(status="complete" if steps == budget else "interrupted")
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        if worlds is not None:
            worlds.close()
        if recorder is not None:
            recorder.close()
        if table is not None:
            table.close()
        record.update(environment_steps=steps, updates=updates, completed_at=now(),
                      output_sha256={name: file_hash(output / name) for name in ("episodes.csv", "updates.csv")
                                     if (output / name).is_file()})
        write_json(output / "manifest.json", record)
    return record
