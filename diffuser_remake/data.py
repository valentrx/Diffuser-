"""Trajectory data: episodes, fixed-length windows and normalization.

A window is a (horizon, obs_dim + act_dim) array whose row t is [s_t, a_t],
i.e. the trajectory array of eq. (2) in the paper (one row per time step).
"""

import numpy as np
import torch


def load_npz(path):
    """Load a dataset saved as .npz (observations, actions, terminals, timeouts, optional rewards)."""
    with np.load(path) as f:
        data = {key: f[key] for key in f.files}
    for key in ("observations", "actions", "terminals", "timeouts"):
        if key not in data:
            raise KeyError(f"{path}: missing array '{key}'")
    return data


def split_episodes(terminals, timeouts):
    """Episode boundaries [(start, end), ...], end excluded.

    An episode ends at step t when terminals[t] or timeouts[t] is set. A final segment
    without any end flag is kept as an episode.
    """
    ends = list(np.flatnonzero(np.logical_or(terminals, timeouts)) + 1)
    if not ends or ends[-1] != len(terminals):
        ends.append(len(terminals))
    return list(zip([0] + ends[:-1], ends))


def discounted_returns(rewards, terminals, timeouts, discount, termination_penalty):
    """Return-to-go G_t = r_t + γ r_{t+1} + ... until the end of the episode of t.

    Episodes that end with a failure (terminal, not a timeout) get `termination_penalty`
    added to their last reward, as in the official code.
    """
    returns = np.zeros(len(rewards), dtype=np.float32)
    for start, end in split_episodes(terminals, timeouts):
        r = rewards[start:end].astype(np.float32)
        if terminals[end - 1] and not timeouts[end - 1]:
            r[-1] += termination_penalty
        g = 0.0
        for t in reversed(range(end - start)):
            g = r[t] + discount * g
            returns[start + t] = g
    return returns


class Normalizer:
    """Maps every state and action dimension from its [min, max] in the data to [-1, 1]."""

    def __init__(self, obs_low, obs_high, act_low, act_high):
        self.obs = (np.float32(obs_low), np.float32(obs_high))
        self.act = (np.float32(act_low), np.float32(act_high))

    @classmethod
    def fit(cls, observations, actions):
        def limits(x):
            low, high = x.min(axis=0), x.max(axis=0)
            constant = high - low < 1e-6  # avoid dividing by zero on a constant dimension
            return np.where(constant, low - 1, low), np.where(constant, high + 1, high)
        return cls(*limits(observations), *limits(actions))

    @staticmethod
    def _to_unit(x, low, high):
        return (2 * (x - low) / (high - low) - 1).astype(np.float32)

    @staticmethod
    def _from_unit(x, low, high):
        return ((x + 1) / 2 * (high - low) + low).astype(np.float32)

    def normalize_obs(self, x):
        return self._to_unit(x, *self.obs)

    def normalize_act(self, x):
        return self._to_unit(x, *self.act)

    def unnormalize_obs(self, x):
        return self._from_unit(x, *self.obs)

    def unnormalize_act(self, x):
        return self._from_unit(x, *self.act)

    def state_dict(self):
        return {"obs": self.obs, "act": self.act}

    @classmethod
    def from_state_dict(cls, state):
        return cls(*state["obs"], *state["act"])


class TrajectoryDataset(torch.utils.data.Dataset):
    """Normalized windows of `horizon` consecutive steps that never cross two episodes.

    Each item is (window, return): the return-to-go of the first step of the window,
    used to train J_phi, or 0 when the dataset has no rewards.
    """

    def __init__(self, observations, actions, terminals, timeouts, horizon, rewards=None,
                 discount=0.997, termination_penalty=-100.0):
        self.horizon = horizon
        self.obs_dim = observations.shape[1]
        self.act_dim = actions.shape[1]
        self.normalizer = Normalizer.fit(observations, actions)
        self.rows = np.concatenate([self.normalizer.normalize_obs(observations),
                                    self.normalizer.normalize_act(actions)], axis=1)
        self.starts = np.array([t for start, end in split_episodes(terminals, timeouts)
                                for t in range(start, end - horizon + 1)], dtype=np.int64)
        if rewards is None:
            self.returns = np.zeros(len(observations), dtype=np.float32)
        else:
            self.returns = discounted_returns(rewards, terminals, timeouts, discount, termination_penalty)

    @classmethod
    def from_npz(cls, path, horizon, **kwargs):
        d = load_npz(path)
        return cls(d["observations"], d["actions"], d["terminals"], d["timeouts"], horizon,
                   rewards=d.get("rewards"), **kwargs)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = self.starts[i]
        window = torch.from_numpy(self.rows[t:t + self.horizon])
        return window, torch.tensor(self.returns[t])
