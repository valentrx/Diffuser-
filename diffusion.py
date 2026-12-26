"""Diffusion over trajectories: cosine schedule, training loss, DDPM and DDIM sampling,
inpainting of the start (and goal) state, and guidance by the gradient of J_φ.

Index convention: the paper numbers the steps i ∈ {1, ..., N} (i = 0 is clean data).
All arrays here are indexed by k = i - 1 ∈ {0, ..., N-1}, so abar[k] is ᾱ of step i = k + 1.
"""

import math

import torch
from torch import nn


def cosine_betas(n_steps, s=0.008, max_beta=0.999):
    """β_i of the cosine schedule (Nichol & Dhariwal 2021), used by the paper (§3.1)."""
    i = torch.arange(n_steps + 1, dtype=torch.float32)
    f = torch.cos((i / n_steps + s) / (1 + s) * math.pi / 2) ** 2
    return (1 - f[1:] / f[:-1]).clamp(max=max_beta)


def ddim_steps(start_k, n):
    """n decreasing indices from start_k to 0, both included. ddim_steps(19, 5) = [19, 14, 10, 5, 0]."""
    if not 1 <= n <= start_k + 1:
        raise ValueError(f"number of DDIM steps must be in [1, {start_k + 1}], got {n}")
    if n == 1:
        return [start_k]
    return [round(start_k - j * start_k / (n - 1)) for j in range(n)]


def noise_like(x):
    """Standard Gaussian noise with the shape of x. Unlike torch.randn_like, it does not follow the
    memory layout of x (the network output is a transposed view), so results do not depend on it."""
    return torch.randn(x.shape, device=x.device)


def per_sample(values, k):
    """values[k] reshaped to (B, 1, 1), to multiply a (B, H, C) batch."""
    return values[k].reshape(-1, 1, 1)


class ValueGuide:
    """Pushes plans toward high predicted return: we MAXIMIZE J, so the gradient is added."""

    def __init__(self, value_net, scale):
        self.value_net, self.scale = value_net, scale

    def grad(self, x, k):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            return torch.autograd.grad(self.value_net(x, k).sum(), x)[0]

    @torch.no_grad()
    def values(self, x):
        """J_φ(τ⁰) of finished plans, used to rank them."""
        return self.value_net(x, torch.zeros(len(x), dtype=torch.long, device=x.device))


class GaussianDiffusion(nn.Module):
    """Wraps the network and the noise schedule. Trajectories are (B, H, obs_dim + act_dim)."""

    def __init__(self, model, obs_dim, act_dim, n_steps=20, predict_epsilon=True,
                 action_weight=10.0, clip_denoised=False, goal_conditioning=False):
        super().__init__()
        self.model, self.obs_dim, self.act_dim, self.n_steps = model, obs_dim, act_dim, n_steps
        self.predict_epsilon = predict_epsilon
        self.action_weight = action_weight
        self.clip_denoised = clip_denoised  # only valid because the data are normalized to [-1, 1]
        self.goal_conditioning = goal_conditioning

        betas = cosine_betas(n_steps)
        abar = torch.cumprod(1 - betas, dim=0)
        abar_prev = torch.cat([torch.ones(1), abar[:-1]])  # ᾱ_0 = 1
        self.register_buffer("betas", betas)
        self.register_buffer("abar", abar)
        self.register_buffer("abar_prev", abar_prev)
        # posterior q(τ^{i-1} | τ^i, τ^0) = N(c1 τ^0 + c2 τ^i, β̃_i I)   (Ho et al. 2020, eq. 6-7)
        self.register_buffer("post_var", betas * (1 - abar_prev) / (1 - abar))
        self.register_buffer("c1", betas * abar_prev.sqrt() / (1 - abar))
        self.register_buffer("c2", (1 - abar_prev) * (1 - betas).sqrt() / (1 - abar))

    # ------------------------------------------------------------------ inpainting

    def condition(self, x, s0, goal=None):
        """Overwrite the first state (and the last one if a goal is given): inpainting, §3.3."""
        x[:, 0, :self.obs_dim] = s0
        if goal is not None:
            x[:, -1, :self.obs_dim] = goal
        return x

    # ------------------------------------------------------------------ training

    def q_sample(self, x0, k, noise):
        """τ^i = √ᾱ_i τ^0 + √(1 - ᾱ_i) ε   (closed form of the forward process)."""
        return per_sample(self.abar.sqrt(), k) * x0 + per_sample((1 - self.abar).sqrt(), k) * noise

    def loss(self, x0):
        """Simplified objective of §3.1: ||ε - ε_θ(τ^i, i)||² with i ~ U{1..N} (or τ^0 as target)."""
        B, H, C = x0.shape
        k = torch.randint(0, self.n_steps, (B,), device=x0.device)
        noise = noise_like(x0)
        goal = x0[:, -1, :self.obs_dim] if self.goal_conditioning else None
        x = self.condition(self.q_sample(x0, k, noise), x0[:, 0, :self.obs_dim], goal)
        target = noise if self.predict_epsilon else x0

        weights = torch.ones(H, C, device=x0.device)
        weights[0, self.obs_dim:] = self.action_weight  # the executed action matters most (official code)
        weights[0, :self.obs_dim] = 0  # imposed cases are clean in the input: nothing to predict there
        if self.goal_conditioning:
            weights[-1, :self.obs_dim] = 0
        return (weights * (self.model(x, k) - target) ** 2).mean()

    def value_loss(self, value_net, x0, target):
        """J_φ is trained on noisy trajectories, since its gradient is used during denoising (§3.2)."""
        k = torch.randint(0, self.n_steps, (len(x0),), device=x0.device)
        x = self.condition(self.q_sample(x0, k, noise_like(x0)), x0[:, 0, :self.obs_dim])
        return ((value_net(x, k) - target) ** 2).mean()

    # ------------------------------------------------------------------ sampling

    def denoise(self, x, k, eps_guide=None):
        """Network output -> estimates of the clean plan τ̂^0 and of the noise ε̂.

        τ̂^0 = (τ^i - √(1 - ᾱ_i) ε̂) / √ᾱ_i  (inverse of q_sample). With eps_guide (DDIM only),
        the predicted noise is shifted by -α √(1 - ᾱ_i) ∇J (Dhariwal & Nichol 2021): removing
        noise along ∇J moves τ̂^0 toward higher return.
        """
        abar = per_sample(self.abar, k)
        out = self.model(x, k)
        if self.predict_epsilon:
            eps = out
            x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt()
        else:
            x0 = out
            eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()
        if eps_guide is not None:
            eps = eps - eps_guide.scale * (1 - abar).sqrt() * eps_guide.grad(x, k)
            x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt()
        if self.clip_denoised:
            x0 = x0.clamp(-1, 1)
            eps = (x - abar.sqrt() * x0) / (1 - abar).sqrt()  # keep ε̂ consistent with the clipped τ̂^0
        return x0, eps

    def ddpm_step(self, x, k, guide=None):
        """τ^{i-1} ~ N(μ + α Σ ∇J(μ), Σ^i)   (Algorithm 1, lines 6-8)."""
        x0, _ = self.denoise(x, k)
        mean = per_sample(self.c1, k) * x0 + per_sample(self.c2, k) * x
        var = per_sample(self.post_var, k)
        if guide is not None:
            mean = mean + guide.scale * var * guide.grad(mean, k)
        not_last = (k > 0).float().reshape(-1, 1, 1)  # no noise at the last step
        return mean + not_last * var.sqrt() * noise_like(x)

    def ddim_step(self, x, k, k_next, eta, guide=None):
        """One DDIM step from level k to level k_next (Song et al. 2021, eq. 12 and 16).

        The α_t of the DDIM paper is our ᾱ. With η = 1 and all steps, this is exactly a DDPM step.
        Guidance acts on the predicted noise (Dhariwal & Nichol 2021): with η = 0 there is no
        variance, so the μ + αΣ∇J form of Algorithm 1 would do nothing.
        """
        abar = per_sample(self.abar, k)
        abar_next = per_sample(self.abar, k_next.clamp(min=0))
        last = k_next.reshape(-1, 1, 1) < 0
        abar_next = torch.where(last, torch.ones_like(abar_next), abar_next)  # ᾱ = 1 after the last step
        x0, eps = self.denoise(x, k, eps_guide=guide)
        sigma = eta * ((1 - abar_next) / (1 - abar) * (1 - abar / abar_next)).sqrt()
        x = abar_next.sqrt() * x0 + (1 - abar_next - sigma ** 2).clamp(min=0).sqrt() * eps
        return x + sigma * noise_like(x) if eta > 0 else x

    @torch.no_grad()
    def sample(self, s0, horizon, n=1, goal=None, guide=None, sampler="ddpm", ddim_n_steps=None,
               eta=0.0, x_start=None, start_step=None):
        """Sample n normalized plans (n, H, C) whose first state is s0 (and last state is goal).

        s0, goal: normalized states, (obs_dim,) or (n, obs_dim).
        sampler: "ddpm" (Algorithm 1, N steps) or "ddim" (ddim_n_steps steps, noise level eta).
        x_start, start_step: warm start (§5.4): re-noise previous plans x_start up to step K = start_step
            and denoise from there, so only K steps (DDPM) or min(K, ddim_n_steps) steps (DDIM).
        """
        device = self.betas.device
        if x_start is None:
            levels = self.n_steps
            x = torch.randn(n, horizon, self.obs_dim + self.act_dim, device=device)  # τ^N ~ N(0, I)
        else:
            levels = start_step
            k = torch.full((n,), start_step - 1, dtype=torch.long, device=device)
            x = self.q_sample(x_start, k, noise_like(x_start))
        x = self.condition(x, s0, goal)

        if sampler == "ddpm":
            ks = list(range(levels - 1, -1, -1))  # i = N, ..., 1
        else:
            ks = ddim_steps(levels - 1, min(ddim_n_steps or levels, levels))
        for j, k in enumerate(ks):
            k_t = torch.full((n,), k, dtype=torch.long, device=device)
            if sampler == "ddpm":
                x = self.ddpm_step(x, k_t, guide)
            else:
                k_next = torch.full((n,), ks[j + 1] if j + 1 < len(ks) else -1, dtype=torch.long, device=device)
                x = self.ddim_step(x, k_t, k_next, eta, guide)
            x = self.condition(x, s0, goal)  # Algorithm 1, line 10
        return x
