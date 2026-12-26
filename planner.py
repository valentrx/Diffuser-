"""Receding-horizon planner (Algorithm 1): raw state in, raw action out.

    planner = Planner.from_checkpoint("runs/hopper/diffusion.pt", "runs/hopper_value/value.pt")
    planner.reset()                  # at the start of every episode
    action = planner.plan(state)     # (obs_dim,) -> (act_dim,), not normalized
"""

import numpy as np
import torch

from diffuser_remake.diffusion import ValueGuide
from diffuser_remake.train import load_checkpoint


class Planner:
    """Each call samples `n_plans` plans starting from the current state, keeps the one with the
    highest predicted return and returns its first action.

    warm_start_steps: None for plain receding horizon; K to start from the previous plans,
        shifted by one step and re-noised to level K, so that only K denoising steps are needed (§5.4).
    sampler, ddim_n_steps, eta: "ddpm" (Algorithm 1) or "ddim" (faster, Song et al. 2021).
    """

    def __init__(self, diffusion, normalizer, horizon, value_net=None, guide_scale=0.1, n_plans=64,
                 sampler="ddpm", ddim_n_steps=None, eta=0.0, warm_start_steps=None):
        self.diffusion, self.normalizer, self.horizon = diffusion, normalizer, horizon
        self.guide = None if value_net is None else ValueGuide(value_net, guide_scale)
        self.n_plans, self.sampler, self.ddim_n_steps, self.eta = n_plans, sampler, ddim_n_steps, eta
        self.warm_start_steps = warm_start_steps
        self.device = diffusion.betas.device
        self.reset()

    @classmethod
    def from_checkpoint(cls, diffusion_path, value_path=None, device=None, **planning):
        """Planning options default to the `planning` section of the config; keyword arguments override them."""
        diffusion, normalizer, cfg = load_checkpoint(diffusion_path, device)
        value_net = None if value_path is None else load_checkpoint(value_path, device)[0]
        options = {**cfg["planning"], **planning}
        return cls(diffusion, normalizer, cfg["horizon"], value_net, **options)

    def reset(self):
        self.previous = None  # normalized plans of the last call (warm start)
        self.last_plan = None  # best plan of the last call, in raw units

    @torch.no_grad()
    def plan(self, state, goal=None):
        s0 = torch.from_numpy(self.normalizer.normalize_obs(np.asarray(state, dtype=np.float32))).to(self.device)
        g = None if goal is None else torch.from_numpy(
            self.normalizer.normalize_obs(np.asarray(goal, dtype=np.float32))).to(self.device)

        warm = {}
        if self.warm_start_steps and self.previous is not None:
            # the old plan started one step ago: drop its first row and repeat the last one
            shifted = torch.cat([self.previous[:, 1:], self.previous[:, -1:]], dim=1)
            warm = dict(x_start=shifted, start_step=self.warm_start_steps)
        plans = self.diffusion.sample(s0, self.horizon, self.n_plans, goal=g, guide=self.guide,
                                      sampler=self.sampler, ddim_n_steps=self.ddim_n_steps,
                                      eta=self.eta, **warm)
        if self.guide is not None:  # best predicted return first
            plans = plans[torch.argsort(self.guide.values(plans), descending=True)]
        self.previous = plans

        best = plans[0].cpu().numpy()
        obs_dim = self.diffusion.obs_dim
        self.last_plan = {"observations": self.normalizer.unnormalize_obs(best[:, :obs_dim]),
                          "actions": self.normalizer.unnormalize_act(best[:, obs_dim:])}
        return self.last_plan["actions"][0]
