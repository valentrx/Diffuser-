"""Training of the diffusion model and of the return model J_φ, plus checkpoints.

    python -m diffuser_remake.train --data hopper.npz --out runs/hopper
    python -m diffuser_remake.train --data hopper.npz --out runs/hopper_value --value
"""

import argparse
import copy
import time
from pathlib import Path

import torch
import yaml

from diffuser_remake.data import Normalizer, TrajectoryDataset
from diffuser_remake.diffusion import GaussianDiffusion
from diffuser_remake.models import TemporalUnet, ValueNet

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def get_device(name=None):
    """cuda if available, else mps (Apple GPU), else cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def build_diffusion(cfg, obs_dim, act_dim):
    m, d = cfg["model"], cfg["diffusion"]
    net = TemporalUnet(obs_dim + act_dim, m["dim"], tuple(m["dim_mults"]), m["kernel_size"])
    return GaussianDiffusion(net, obs_dim, act_dim, d["n_steps"], d["predict_epsilon"],
                             d["action_weight"], d["clip_denoised"], d["goal_conditioning"])


def build_value(cfg, obs_dim, act_dim):
    m = cfg["model"]
    return ValueNet(obs_dim + act_dim, cfg["horizon"], m["dim"], tuple(m["dim_mults"]), m["kernel_size"])


class EMA:
    """Exponential moving average of the weights, used for planning (official code, not in the paper).

    Before `start` steps the average is a plain copy; then every `every` steps
    θ_ema <- decay * θ_ema + (1 - decay) * θ.
    """

    def __init__(self, model, decay=0.995, start=2000, every=10):
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.decay, self.start, self.every = decay, start, every

    @torch.no_grad()
    def update(self, model, step):
        if step % self.every:
            return
        if step < self.start:
            self.model.load_state_dict(model.state_dict())
            return
        for p_ema, p in zip(self.model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1 - self.decay)


def fit(model, loss_fn, dataset, steps, lr, batch_size, device, ema_cfg, log_every=500):
    """Generic loop: batch -> loss -> Adam step -> EMA update. Returns (EMA model, losses)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ema = EMA(model, **ema_cfg)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    batches = iter(())
    losses, t0 = [], time.time()
    for step in range(steps):
        try:
            x0, target = next(batches)
        except StopIteration:  # new epoch
            batches = iter(loader)
            x0, target = next(batches)
        loss = loss_fn(x0.to(device), target.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(model, step)
        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"step {step:6d} | loss {loss.item():.4f} | {time.time() - t0:6.0f}s", flush=True)
    return ema.model.eval(), losses


def train_diffusion(cfg, dataset, device, steps=None):
    t = cfg["training"]
    diffusion = build_diffusion(cfg, dataset.obs_dim, dataset.act_dim)
    ema_cfg = dict(decay=t["ema_decay"], start=t["ema_start"], every=t["ema_every"])
    return fit(diffusion, lambda x0, _: diffusion.loss(x0), dataset, steps or t["steps"],
               t["lr"], t["batch_size"], device, ema_cfg, t["log_every"])


def train_value(cfg, dataset, device, steps=None):
    v, t = cfg["value"], cfg["training"]
    value_net = build_value(cfg, dataset.obs_dim, dataset.act_dim)
    diffusion = build_diffusion(cfg, dataset.obs_dim, dataset.act_dim).to(device)  # only for q_sample
    ema_cfg = dict(decay=t["ema_decay"], start=t["ema_start"], every=t["ema_every"])
    return fit(value_net, lambda x0, g: diffusion.value_loss(value_net, x0, g), dataset,
               steps or v["steps"], v["lr"], v["batch_size"], device, ema_cfg, t["log_every"])


def save_checkpoint(path, model, cfg, dataset, kind):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "weights": model.state_dict(), "config": cfg,
                "normalizer": dataset.normalizer.state_dict(),
                "obs_dim": dataset.obs_dim, "act_dim": dataset.act_dim}, path)


def load_checkpoint(path, device=None):
    """Returns (model in eval mode, normalizer, config)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    build = build_value if ckpt["kind"] == "value" else build_diffusion
    model = build(ckpt["config"], ckpt["obs_dim"], ckpt["act_dim"])
    model.load_state_dict(ckpt["weights"])
    model.to(get_device(device)).eval().requires_grad_(False)
    return model, Normalizer.from_state_dict(ckpt["normalizer"]), ckpt["config"]


def main():
    parser = argparse.ArgumentParser(description="Train Diffuser (or J_φ with --value) on a .npz dataset")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--value", action="store_true", help="train the return model J_φ")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    device = get_device(args.device or cfg["device"])
    v = cfg["value"]
    dataset = TrajectoryDataset.from_npz(args.data, cfg["horizon"], discount=v["discount"],
                                         termination_penalty=v["termination_penalty"])
    print(f"{len(dataset)} windows | obs_dim {dataset.obs_dim} | act_dim {dataset.act_dim} | {device}")
    if args.value:
        model, _ = train_value(cfg, dataset, device, args.steps)
        save_checkpoint(Path(args.out) / "value.pt", model, cfg, dataset, "value")
    else:
        model, _ = train_diffusion(cfg, dataset, device, args.steps)
        save_checkpoint(Path(args.out) / "diffusion.pt", model, cfg, dataset, "diffusion")


if __name__ == "__main__":
    main()
