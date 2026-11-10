"""Proximal Policy Optimisation for the batched environment (asymmetric actor-critic).

· the actor sees only what the real robot can measure (encoders, its own set-points,
  the goal) — with sensor quantisation and noise;
· the critic additionally sees privileged simulator state (joint torques, the
  feed-forward model error, the latency of this copy) — used only during training;
· observation normalisation is part of the network, so the exported policy is a
  single function obs → action.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn

from ..envs.dual_arm import DualArmEnv, EnvConfig


# ── networks ────────────────────────────────────────────────────────────────
class Normalizer(nn.Module):
    """Running mean / variance (Chan's parallel update), frozen at export time."""

    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip, self.eps = clip, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        n = self.count + b_n
        delta = b_mean - self.mean
        self.mean += delta * b_n / n
        self.var = (self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / n) / n
        self.count = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + self.eps), -self.clip, self.clip)


def mlp(inp: int, hidden: tuple, out: int, out_gain: float = 1.0) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ELU()]
        d = h
    lin = nn.Linear(d, out)
    nn.init.orthogonal_(lin.weight, out_gain)
    nn.init.zeros_(lin.bias)
    layers.append(lin)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, act_dim: int, actor_hidden=(256, 128, 64),
                 critic_hidden=(512, 256, 128), init_std: float = 0.6):
        super().__init__()
        self.obs_dim, self.critic_dim, self.act_dim = obs_dim, critic_dim, act_dim
        self.actor_hidden, self.critic_hidden = tuple(actor_hidden), tuple(critic_hidden)
        self.obs_norm = Normalizer(obs_dim)
        self.critic_norm = Normalizer(critic_dim)
        self.actor = mlp(obs_dim, self.actor_hidden, act_dim, out_gain=0.01)
        self.critic = mlp(critic_dim, self.critic_hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))
        self.std_max = 0.30

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.obs_norm(obs))

    def std(self) -> torch.Tensor:
        return torch.exp(self.log_std).clamp(0.02, self.std_max)

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(cobs)).squeeze(-1)


class DeployPolicy(nn.Module):
    """What goes onto the robot: raw observation → clipped action (normaliser folded in)."""

    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.norm, self.actor = ac.obs_norm, ac.actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor(self.norm(obs)), -1.0, 1.0)


# ── live stream of a few training stations (read by scripts/watch_training.py) ──
class LiveStream:
    """Shared-memory snapshot of the first stations of the batch, rewritten after every step.

    Layout (float64): [counter, n, nq, nmocap, iteration, samples, qpos (n·nq), mocap_pos (n·nm·3), mocap_quat (n·nm·4)]
    """
    HEADER = 6

    def __init__(self, path: pathlib.Path, env, n: int = 36):
        self.n = min(n, env.n)
        self.nq, self.nm = env.model.nq, env.model.nmocap
        size = self.HEADER + self.n * (self.nq + self.nm * 7)
        self.mm = np.memmap(path, dtype=np.float64, mode="w+", shape=(size,))
        self.mm[1:4] = [self.n, self.nq, self.nm]
        self.counter = 0

    def write(self, env, it: int, samples: int):
        o, n = self.HEADER, self.n
        npy = lambda x: x.detach().double().cpu().numpy() if torch.is_tensor(x) else x
        q = npy(env.qpos[:n]).ravel()
        mp = npy(env.mocap_pos[:n]).ravel()
        mq = npy(env.mocap_quat[:n]).ravel()
        self.mm[o:o + q.size] = q
        o += q.size
        self.mm[o:o + mp.size] = mp
        o += mp.size
        self.mm[o:o + mq.size] = mq
        self.mm[4:6] = [it, samples]
        self.counter += 1
        self.mm[0] = self.counter                     # written last: the reader knows a new frame is complete


# ── training ────────────────────────────────────────────────────────────────
@dataclass
class PPOConfig:
    iterations: int = 1500
    steps_per_env: int = 24
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.01
    value_coef: float = 1.0
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    critic_lr: float = 5e-4          # the critic has its own optimiser: the actor's KL brake must not starve it
    live: bool = True                # publish 36 training stations for the live training window
    gpu: bool = False                # physics + environment logic on the GPU (MuJoCo Warp + PyTorch)
    save_every: int = 100
    actor_hidden: tuple = (256, 128, 64)
    critic_hidden: tuple = (512, 256, 128)
    init_std: float = 0.25
    env: dict = field(default_factory=dict)


def _gauss_logp(a, mean, std):
    return (-0.5 * ((a - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)


def train(run_dir: str | pathlib.Path, cfg: PPOConfig, resume: str | None = None, device: str | None = None,
          init_from: str | None = None) -> pathlib.Path:
    run = pathlib.Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(2)
    if cfg.gpu:
        from ..envs.gpu_env import DualArmEnvGPU
        env = DualArmEnvGPU(EnvConfig(**cfg.env))
    else:
        env = DualArmEnv(EnvConfig(**cfg.env))
    on_gpu = getattr(env, "on_gpu", False)
    to_dev = (lambda x: x) if on_gpu else (lambda x: torch.from_numpy(x).to(dev))
    to_f = (lambda x: x.float()) if on_gpu else (lambda x: torch.from_numpy(x.astype(np.float32)).to(dev))
    n, T = env.n, cfg.steps_per_env
    ac = ActorCritic(env.obs_dim, env.critic_dim, env.act_dim, cfg.actor_hidden, cfg.critic_hidden, cfg.init_std).to(dev)
    actor_params = list(ac.actor.parameters()) + [ac.log_std]
    opt = torch.optim.Adam(actor_params, lr=cfg.lr)
    opt_c = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr)
    lr = cfg.lr
    start_it = 0
    if init_from:                       # warm start: weights + normalisers, fresh optimisers
        ac.load_state_dict(torch.load(init_from, map_location=dev, weights_only=False)["model"])
    if resume:
        ck = torch.load(resume, map_location=dev, weights_only=False)
        ac.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        if "optim_c" in ck:
            opt_c.load_state_dict(ck["optim_c"])
        start_it, lr = ck["iteration"] + 1, ck.get("lr", cfg.lr)
    (run / "config.json").write_text(json.dumps({"ppo": asdict(cfg), "env": asdict(env.cfg),
                                                 "obs_dim": env.obs_dim, "critic_dim": env.critic_dim,
                                                 "act_dim": env.act_dim}, indent=1), encoding="utf-8")

    buf_o = torch.zeros(T, n, env.obs_dim, device=dev)
    buf_c = torch.zeros(T, n, env.critic_dim, device=dev)
    buf_a = torch.zeros(T, n, env.act_dim, device=dev)
    buf_lp = torch.zeros(T, n, device=dev)
    buf_v = torch.zeros(T, n, device=dev)
    buf_r = torch.zeros(T, n, device=dev)
    buf_d = torch.zeros(T, n, device=dev)
    buf_mu = torch.zeros(T, n, env.act_dim, device=dev)

    obs, cobs = env.reset()
    live = LiveStream(run / "live.bin", env) if cfg.live else None
    log_f = open(run / "log.csv", "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if start_it == 0:
        log.writerow(["iter", "samples", "fps", "reward", "ep_return", "ep_len", "success", "pos_err_med", "rot_err_med",
                      "pos_err_p90", "hit_rate", "std", "lr", "kl", "v_loss", "pi_loss", "time_s"])
    t_start = time.time()
    samples = start_it * n * T
    ep_returns, ep_lens, hits, ends = [], [], 0, 0
    goal_ok, goal_pe, goal_re = [], [], []

    for it in range(start_it, cfg.iterations):
        t0 = time.time()
        ac.eval()
        with torch.no_grad():
            for t in range(T):
                o = to_dev(obs)
                c = to_dev(cobs)
                ac.obs_norm.update(o)
                ac.critic_norm.update(c)
                mu = ac.mean(o)
                std = ac.std()
                a = mu + std * torch.randn_like(mu)
                buf_o[t], buf_c[t], buf_a[t], buf_mu[t] = o, c, a, mu
                buf_lp[t] = _gauss_logp(a, mu, std)
                v = ac.value(c)
                buf_v[t] = v
                obs, cobs, r, term, trunc, info = env.step(a if on_gpu else a.cpu().numpy())
                if live is not None:
                    live.write(env, it, samples + (t + 1) * n)
                r_t = to_dev(r) + cfg.gamma * v * to_f(trunc)                     # bootstrap time-outs
                buf_r[t] = r_t
                buf_d[t] = to_f(term | trunc)
                done = info["done"]
                if done.any():
                    ep_returns += info["ep_return"][done].tolist()
                    ep_lens += info["ep_len"][done].tolist()
                    hits += int(info["hit"][done].sum())
                    ends += int(done.sum())
                gd = info["goal_done"]
                if gd.any():
                    goal_ok += info["success"][gd].tolist()
                    goal_pe += info["pos_err"][gd].max(axis=1).tolist()
                    goal_re += info["rot_err"][gd].max(axis=1).tolist()
            last_v = ac.value(to_dev(cobs))
        # GAE
        adv = torch.zeros(T, n, device=dev)
        gae = torch.zeros(n, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + cfg.gamma * nv * nonterm - buf_v[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        t_collect = time.time() - t0

        # update
        ac.train()
        N = T * n
        fo, fc, fa = buf_o.reshape(N, -1), buf_c.reshape(N, -1), buf_a.reshape(N, -1)
        flp, fv, fret, fadv, fmu = buf_lp.reshape(N), buf_v.reshape(N), ret.reshape(N), adv.reshape(N), buf_mu.reshape(N, -1)
        with torch.no_grad():   # reference distribution under the *current* normaliser (it moved during collection)
            fmu = torch.cat([ac.mean(x) for x in fo.split(16384)])
            old_std = ac.std().detach()
            flp = _gauss_logp(fa, fmu, old_std)
        mb = N // cfg.minibatches
        kls, vls, pls = [], [], []
        for _ in range(cfg.epochs):
            perm = torch.randperm(N, device=dev)
            for k in range(cfg.minibatches):
                ix = perm[k * mb:(k + 1) * mb]
                mu = ac.mean(fo[ix])
                std = ac.std()
                lp = _gauss_logp(fa[ix], mu, std)
                with torch.no_grad():
                    kl = (torch.log(std / old_std) + (old_std**2 + (fmu[ix] - mu) ** 2) / (2 * std**2) - 0.5).sum(-1).mean()
                    kls.append(kl.item())
                    if kl > cfg.desired_kl * 2.0:
                        lr = max(1e-5, lr / 1.5)
                    elif 0.0 < kl < cfg.desired_kl / 2.0:
                        lr = min(1e-2, lr * 1.5)
                    for g in opt.param_groups:
                        g["lr"] = lr
                a_ = fadv[ix]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                ratio = torch.exp(lp - flp[ix])
                pi_loss = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                v = ac.value(fc[ix])
                v_clip = fv[ix] + torch.clamp(v - fv[ix], -cfg.clip, cfg.clip)
                v_loss = torch.max((v - fret[ix]) ** 2, (v_clip - fret[ix]) ** 2).mean()
                ent = (torch.log(std) + 0.5 * math.log(2 * math.pi * math.e)).sum()
                loss = pi_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent
                opt.zero_grad(set_to_none=True)
                opt_c.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)      # separate clipping: the large value
                nn.utils.clip_grad_norm_(ac.critic.parameters(), cfg.max_grad_norm)   # gradient must not shrink the policy's
                opt.step()
                opt_c.step()
                vls.append(v_loss.item())
                pls.append(pi_loss.item())
        samples += N
        dt = time.time() - t0
        row = [it, samples, round(N / dt), round(buf_r.mean().item(), 4),
               round(float(np.mean(ep_returns)), 3) if ep_returns else "", round(float(np.mean(ep_lens)), 1) if ep_lens else "",
               round(float(np.mean(goal_ok)), 4) if goal_ok else "", round(float(np.median(goal_pe)), 4) if goal_pe else "",
               round(float(np.median(goal_re)), 4) if goal_re else "", round(float(np.percentile(goal_pe, 90)), 4) if goal_pe else "",
               round(hits / ends, 4) if ends else "", round(ac.std().mean().item(), 4), f"{lr:.2e}",
               round(float(np.mean(kls)), 5), round(float(np.mean(vls)), 4), round(float(np.mean(pls)), 4),
               round(time.time() - t_start, 1)]
        log.writerow(row)
        log_f.flush()
        if it % 10 == 0:
            print(f"it {it:5d} | {samples / 1e6:7.2f} M | {N / dt:6.0f} sps (collect {t_collect:.2f}s) | r {row[3]:.3f} | "
                  f"ret {row[4]} | succ {row[6]} | pos {row[7]} | rot {row[8]} | hit {row[10]} | std {row[11]} | lr {row[12]}",
                  flush=True)
            ep_returns, ep_lens, hits, ends = [], [], 0, 0
            goal_ok, goal_pe, goal_re = [], [], []
        if (it + 1) % cfg.save_every == 0 or it == cfg.iterations - 1:
            ck = {"model": ac.state_dict(), "optim": opt.state_dict(), "optim_c": opt_c.state_dict(), "iteration": it, "lr": lr,
                  "arch": {"obs_dim": env.obs_dim, "critic_dim": env.critic_dim, "act_dim": env.act_dim,
                           "actor_hidden": list(cfg.actor_hidden), "critic_hidden": list(cfg.critic_hidden)}}
            torch.save(ck, run / f"model_{it + 1:05d}.pt")
            torch.save(ck, run / "model_last.pt")
    log_f.close()
    return run / "model_last.pt"


def load_policy(path: str | pathlib.Path, device: str = "cpu") -> ActorCritic:
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["arch"]
    ac = ActorCritic(a["obs_dim"], a["critic_dim"], a["act_dim"], tuple(a["actor_hidden"]), tuple(a["critic_hidden"]))
    ac.load_state_dict(ck["model"])
    return ac.to(device).eval()
