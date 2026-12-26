# diffuser-simple

A compact reimplementation of **Planning with Diffusion for Flexible Behavior Synthesis**
(Janner, Du, Tenenbaum & Levine, ICML 2022), in plain PyTorch, plus an experiment that compares it
with the [official code](https://github.com/jannerm/diffuser) on our own 2D maze dataset.

Diffuser trains a diffusion model on whole trajectories τ = (s₀, a₀, …, s_H, a_H) and plans by
sampling from it:
- **inpainting** imposes the current state (and the goal) at every denoising step;
- **guidance** adds the gradient of a learned return model J_φ to the mean of every denoising step;
- the first action of the best plan is executed, then the agent replans (receding horizon).

## Contents

```
diffuser_remake/
  data.py        episodes, windows of H steps that never cross two episodes, [-1, 1] normalization, returns
  models.py      temporal U-Net ε_θ (Figure A1) and return model J_φ (Appendix C.3)
  diffusion.py   cosine schedule, training loss, DDPM and DDIM sampling, inpainting, guidance, warm start
  planner.py     Planner.reset() / Planner.plan(state, goal): raw state in, raw action out
  train.py       training loop with EMA, checkpoints, command line
config.yaml      default hyperparameters, with their source (paper appendix or official code)
docs/HOW_IT_WORKS.md   the method and the maths of the paper, and what each Python file does
tests/           pytest tests of the parts that are easy to get wrong
Official_Diffuser_on_our_own_dataset.ipynb   official code vs ours on a 2D maze
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                           # from the root folder, ~2 s
python -m diffuser_remake.train --data hopper.npz --out runs/hopper            # diffusion model
python -m diffuser_remake.train --data hopper.npz --out runs/hopper --value    # return model J_φ
```

The `.npz` file contains `observations (M, obs_dim)`, `actions (M, act_dim)`, `terminals (M,)`,
`timeouts (M,)` and optionally `rewards (M,)`; an episode ends at step t when `terminals[t]` or
`timeouts[t]` is set.

```python
from diffuser_remake.planner import Planner

planner = Planner.from_checkpoint("runs/hopper/diffusion.pt", "runs/hopper/value.pt")
planner.reset()                    # at the start of every episode
action = planner.plan(state)       # (obs_dim,) -> (act_dim,), not normalized
# faster variants: Planner.from_checkpoint(..., sampler="ddim", ddim_n_steps=5) or warm_start_steps=2
```

The code runs on CUDA, on Apple GPUs (`mps`) and on the CPU, in float32.

## The notebook

`Official_Diffuser_on_our_own_dataset.ipynb` builds a 2D environment with two walls and
an expert that generates the training trajectories, then:
1. trains the **official** Diffuser on them and plans from a start to a goal by inpainting (Sections 0-6);
2. repeats the experiment with **diffuser_remake**, on the same data, test pairs and metrics (Section 7);
3. measures how much DDIM can reduce the number of network evaluations per plan (Section 8).

It uses a CUDA GPU when there is one (e.g. Colab) and otherwise runs on a Mac (`mps`) or on the CPU.
Run it from the root folder of the repository so that `diffuser_remake` can be imported; on Colab,
upload the `diffuser_remake/` folder next to the notebook. It clones the official repository at commit
`7ea4228` and installs its small dependencies (`einops`, `typed-argument-parser`, ...).

## Choices that differ from the paper

The paper leaves many details open; where it does, we follow the official code.

| Topic | Paper | Here |
|---|---|---|
| Step embedding in a residual block | added after the first convolution | added after the first conv + GroupNorm + Mish (official code) |
| Number of residual blocks | "6 repeated residual blocks" | 2 per level, 2 in the middle (official code) |
| Loss | unweighted | weight 10 on the first action, 0 on the imposed states (official code) |
| Reverse variance Σⁱ | "follows the cosine schedule" | posterior variance β̃ (official code) |
| Return model target | "cumulative rewards" | discounted return-to-go until the end of the episode, −100 on failures (official code) |
| Guidance | gradient at μ, added to μ (Algorithm 1) | same; the official code takes the gradient at τⁱ, twice per step |
| EMA of the weights | not mentioned | decay 0.995, every 10 steps after step 2000 (official code) |
| Normalization | not specified | each dimension mapped to [−1, 1] (official Maze2D choice; the locomotion configs use a Gaussian normalizer) |

Two additions are not in the paper:
- **Warm start** (§5.4 describes the idea only): the previous plans are shifted by one step, re-noised
  to level K and denoised in K steps.
- **DDIM** (Song et al., ICLR 2021) as an alternative sampler. With η = 0 there is no variance, so
  guidance is applied to the predicted noise instead, ε̂ ← ε̂ − α√(1−ᾱ)∇J (Dhariwal & Nichol 2021).
  Starting from pure noise, √ᾱ is tiny, so the same α pushes much harder than with DDPM: α has to
  be tuned separately for DDIM.

## Index convention

The paper numbers the diffusion steps i ∈ {1, …, N}; the code uses k = i − 1 ∈ {0, …, N−1}, so that
`abar[k]` is ᾱ of step i = k + 1.
