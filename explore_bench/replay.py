"""Host-memory replay for the shared Level-0 DQN."""

from dataclasses import dataclass

import numpy as np

from .dqn import SIDE, actor_inputs


@dataclass(frozen=True)
class ReplayBatch:
    """Sampled transitions. The leading dimension indexes robot experiences."""

    maps: np.ndarray
    other: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_maps: np.ndarray
    next_other: np.ndarray
    next_mask: np.ndarray
    terminated: np.ndarray


class ReplayBuffer:
    """A fixed-capacity ring of individual robot transitions in system RAM."""

    def __init__(self, capacity, non_map_size, map_dtype):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive number of robot transitions")
        if type(non_map_size) is not int or non_map_size < 1:
            raise ValueError("non_map_size must be a positive integer")
        if np.dtype(map_dtype) not in (np.dtype(np.float16), np.dtype(np.float32)):
            raise ValueError("map_dtype must be float16 or float32")

        self.capacity = capacity
        self.non_map_size = non_map_size
        self._size = 0
        self._next_slot = 0
        self._maps = np.empty((capacity, 8, SIDE, SIDE), dtype=map_dtype)
        self._next_maps = np.empty_like(self._maps)
        self._other = np.empty((capacity, non_map_size), dtype=np.float32)
        self._next_other = np.empty_like(self._other)
        self._actions = np.empty(capacity, dtype=np.uint16)
        self._rewards = np.empty(capacity, dtype=np.float32)
        self._next_mask = np.empty((capacity, SIDE * SIDE // 8), dtype=np.uint8)
        self._terminated = np.empty(capacity, dtype=bool)

    def __len__(self):
        return self._size

    def append_step(self, actor, actions, result):
        """Store all robots from one TrainingWorld.step.

        ``actor`` is the pre-step actor observation dict, ``actions`` holds
        the executed flat Q-map indices, and ``result`` is the world result.
        Its final observation belongs to this transition even on auto-reset.
        """
        next_actor = result["final_observation"][0]
        maps, other = actor_inputs(actor)
        next_maps, next_other = actor_inputs(next_actor)
        count = len(maps)
        if count > self.capacity:
            raise ValueError("capacity must hold at least one joint step")
        if (next_maps.shape != maps.shape or other.shape != (count, self.non_map_size)
                or next_other.shape != other.shape):
            raise ValueError("current and next replay inputs must match the robot batch and non_map_size")

        actions = np.asarray(actions)
        if (actions.shape != (count,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any(actions < 0) or np.any(actions >= SIDE * SIDE)):
            raise ValueError("actions must contain one flat Q-map index per robot")

        mask_shape = (count, SIDE, SIDE)
        current_mask = np.asarray(actor["frontier_mask"])
        next_mask = np.asarray(next_actor["frontier_mask"])
        if current_mask.shape != mask_shape or next_mask.shape != mask_shape:
            raise ValueError("frontier masks must have shape [robots, 64, 64]")
        rows = np.arange(count)
        if not np.all(current_mask.reshape(count, -1)[rows, actions] == 1):
            raise ValueError("cannot store an illegal action")
        if not np.all((next_mask == 0) | (next_mask == 1)) or not np.all(next_mask.any(axis=(1, 2))):
            raise ValueError("each next frontier mask must be binary and include a legal action")

        rewards = np.asarray(result["reward"], dtype=np.float32)
        terminated = result["terminated"]
        if rewards.shape != (count, 1) or not np.isfinite(rewards).all():
            raise ValueError("world rewards must have shape [robots, 1] and be finite")
        if not isinstance(terminated, (bool, np.bool_)):
            raise ValueError("world termination flag must be boolean")

        packed_mask = np.packbits(next_mask.reshape(count, -1).astype(bool), axis=1)
        slots = (self._next_slot + rows) % self.capacity
        self._maps[slots] = maps
        self._other[slots] = other
        self._actions[slots] = actions
        self._rewards[slots] = rewards[:, 0]
        self._next_maps[slots] = next_maps
        self._next_other[slots] = next_other
        self._next_mask[slots] = packed_mask
        self._terminated[slots] = terminated
        self._next_slot = (self._next_slot + count) % self.capacity
        self._size = min(self._size + count, self.capacity)

    def sample(self, batch_size, rng):
        """Sample distinct valid slots uniformly using the caller's NumPy RNG."""
        if type(batch_size) is not int or not 1 <= batch_size <= self._size:
            raise ValueError("batch_size must be between 1 and the number of stored transitions")
        slots = rng.choice(self._size, size=batch_size, replace=False)
        next_mask = np.unpackbits(self._next_mask[slots], axis=1)
        return ReplayBatch(
            maps=self._maps[slots].astype(np.float32, copy=False),
            other=self._other[slots],
            actions=self._actions[slots].astype(np.int64),
            rewards=self._rewards[slots],
            next_maps=self._next_maps[slots].astype(np.float32, copy=False),
            next_other=self._next_other[slots],
            next_mask=next_mask.reshape(batch_size, SIDE, SIDE).astype(bool),
            terminated=self._terminated[slots],
        )
