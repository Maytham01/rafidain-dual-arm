"""GPU version of the reach learning environment: MuJoCo Warp physics + PyTorch logic, all on the card.

Same behaviour as envs/dual_arm.py (set-point interpolation with latency, Newton–Euler feed-forward,
residual resolved-rate law with authority scheduling, joint-limit-weighted task layer, CAN-quantised
observation, reward, termination) — the CPU environment stays the reference and the final evaluation
runs there in float64.  Nothing leaves the GPU inside a step except the small `info` arrays.

    env = DualArmEnvGPU(EnvConfig(num_envs=4096))
    obs, critic = env.reset()                     # torch tensors on cuda
    obs, critic, reward, terminated, truncated, info = env.step(action_tensor)
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp

import mujoco_warp as mjw

from .. import spec as specmod
from ..control import torch_ops as T
from ..model import mjcf
from ..model.index import RobotIndex
from .bank import load_bank
from .dual_arm import GAIN_KD, GAIN_KP, EnvConfig

DR_FIELDS = ("body_mass", "body_inertia", "dof_damping", "dof_frictionloss", "dof_armature", "actuator_gainprm")


class DualArmEnvGPU:
    on_gpu = True

    def __init__(self, cfg: EnvConfig | None = None, device: str = "cuda:0", nconmax: int = 16, njmax: int = 96, **kw):
        self.cfg = cfg = cfg or EnvConfig(**kw)
        assert cfg.task == "reach" and cfg.action_space == "task" and cfg.residual, "GPU env: residual task-space reach"
        wp.init()
        self.dev = torch.device(device)
        self.spec = sp = specmod.load()
        self.xml_path = mjcf.model_path("sim", cfg.task)
        mjm = self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.idx = idx = RobotIndex(mjm, sp)
        self.n = n = cfg.num_envs
        self.dt = sp.dt * sp.decimation
        self.sub = sp.decimation // cfg.chunks
        self.max_steps = int(round(cfg.episode_s / self.dt))
        self.resample_steps = int(round(cfg.resample_s / self.dt))
        self.gen = torch.Generator(device=self.dev).manual_seed(cfg.seed)

        # one CUDA stream shared by Warp and PyTorch (needed for graph capture and for ordering)
        self.stream = torch.cuda.Stream(device=self.dev)
        self.wp_stream = wp.stream_from_torch(self.stream)
        d0 = mujoco.MjData(mjm)
        mujoco.mj_resetDataKeyframe(mjm, d0, mjm.key("home").id)
        mujoco.mj_forward(mjm, d0)
        with wp.ScopedStream(self.wp_stream):
            self.m = mjw.put_model(mjm, batch_sizes={f: n for f in DR_FIELDS} if cfg.domain_rand else None)
            self.d = mjw.put_data(mjm, d0, nworld=n, nconmax=nconmax, njmax=njmax)
        tt = wp.to_torch
        d = self.d
        self.qpos, self.qvel, self.ctrl = tt(d.qpos), tt(d.qvel), tt(d.ctrl)
        self.sens, self.bias = tt(d.sensordata), tt(d.qfrc_bias)
        self.site_xpos, self.site_xmat = tt(d.site_xpos), tt(d.site_xmat)
        self.xaxis, self.xanchor = tt(d.xaxis), tt(d.xanchor)
        self.mocap_pos, self.mocap_quat = tt(d.mocap_pos), tt(d.mocap_quat)
        self.warm = tt(d.qacc_warmstart)
        self.mfield = {f: tt(getattr(self.m, f)) for f in DR_FIELDS} if cfg.domain_rand else {}
        self.nominal = {f: v[0].clone() for f, v in self.mfield.items()}

        L = lambda a: torch.as_tensor(np.asarray(a), device=self.dev, dtype=torch.long)
        F = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.dev)
        self.qadr, self.dadr = L(idx.qadr), L(idx.dadr)
        self.c_pos, self.c_vel, self.c_ff, self.c_grip = L(idx.c_pos), L(idx.c_vel), L(idx.c_ff), L(idx.c_grip)
        self.q_finger = L(idx.q_finger)
        self.s_tau, self.s_hit, self.tcp_ids = L(idx.s_tau), L(idx.s_hit), L(idx.tcp)
        jids = np.array([[mjm.joint(f"{s}_{j.name}").id for j in sp.joints] for s in ("r", "l")])
        self.jids = L(jids)
        self.qpos0, self.ctrl0 = F(d0.qpos), F(d0.ctrl)
        self.lo, self.hi = F(idx.lo), F(idx.hi)
        self.mid, self.half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        soft = math.radians(2.0)
        self.lo_cmd, self.hi_cmd = self.lo + soft, self.hi - soft
        self.dq_max = F(np.tile(sp.arr("vel_cmd"), 2) * self.dt)
        self.tau_peak, self.tau_rated = F(np.tile(sp.act_arr("torque_peak"), 2)), F(np.tile(sp.act_arr("torque_rated"), 2))
        self.home = F(np.tile(sp.home, 2))
        self.shoulder = F(np.stack([sp.shoulder_world(s) for s in ("r", "l")]))
        self.q_lsb = F(np.tile([2 * j.actuator.mit["p_max"] / 65535 for j in sp.joints], 2))
        self.dq_lsb = F(np.tile([2 * j.actuator.mit["v_max"] / 4095 for j in sp.joints], 2))
        self.res_scale = F(np.tile(np.r_[np.full(6, cfg.res_scale), 1.0], 2))
        self.arm_bodies = L(np.concatenate([idx[s].bodies for s in ("r", "l")]))
        self.arm_acts = L(np.concatenate([idx[s].act for s in ("r", "l")]))

        bank = load_bank(mjm, self.xml_path)
        self.bank_q, self.bank_pos, self.bank_rot = F(bank.q), F(bank.pos), F(bank.rot)
        self.bank_table, self.bank_free = L(np.nonzero(bank.table)[0]), L(np.nonzero(~bank.table)[0])
        if len(self.bank_free) == 0:
            self.bank_free = self.bank_table

        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.q_des, self.q_des_prev, self.q_des_prev2 = z(n, 14), z(n, 14), z(n, 14)
        self.prev_action, self.ff_scale = z(n, 14), torch.ones(n, 14, device=self.dev)
        self.latency = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.goal_pos, self.goal_rot = z(n, 2, 3), torch.eye(3, device=self.dev).repeat(n, 2, 1, 1)
        self.t = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.ep_return, self.ep_len = z(n), torch.zeros(n, dtype=torch.long, device=self.dev)
        self.act_dim, self.obs_dim = 14, 14 * 4 + 2 * 15
        self.critic_dim = self.obs_dim + 14 + 14 + 1
        self._capture()
        self._all = torch.arange(n, device=self.dev)

    # ── CUDA graphs: `sub` physics substeps, and a forward pass ─────────────────
    def _capture(self):
        with wp.ScopedStream(self.wp_stream):
            for _ in range(2):                                     # compile every kernel before capturing
                mjw.step(self.m, self.d)
            mjw.forward(self.m, self.d)
            with wp.ScopedCapture(stream=self.wp_stream) as c1:
                for _ in range(self.sub):
                    mjw.step(self.m, self.d)
            with wp.ScopedCapture(stream=self.wp_stream) as c2:
                mjw.forward(self.m, self.d)
        self.g_sub, self.g_fwd = c1.graph, c2.graph

    def _launch(self, g):
        wp.capture_launch(g, stream=self.wp_stream)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _u(self, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, device=self.dev, generator=self.gen)

    def _tcp(self):
        return self.site_xpos[:, self.tcp_ids], self.site_xmat[:, self.tcp_ids]

    def _sample_bank(self, k):
        use_t = torch.rand(k, device=self.dev, generator=self.gen) < self.cfg.p_table
        it = self.bank_table[torch.randint(len(self.bank_table), (k,), device=self.dev, generator=self.gen)]
        fr = self.bank_free[torch.randint(len(self.bank_free), (k,), device=self.dev, generator=self.gen)]
        return torch.where(use_t, it, fr)

    def _new_goals(self, ids):
        j = self._sample_bank(len(ids))
        self.goal_pos[ids] = self.bank_pos[j]
        self.goal_rot[ids] = self.bank_rot[j]
        self.mocap_pos[ids, :2] = self.bank_pos[j]
        self.mocap_quat[ids, :2] = T.mat_to_quat(self.bank_rot[j])

    def _randomise(self, ids):
        cfg, k = self.cfg, len(ids)
        if not cfg.domain_rand:
            return
        ab, ad, aa = self.arm_bodies, self.dadr, self.arm_acts
        f, nom = self.mfield, self.nominal
        ms = self._u(*cfg.dr_mass, k, len(ab))
        f["body_mass"][ids[:, None], ab] = nom["body_mass"][ab] * ms
        f["body_inertia"][ids[:, None], ab] = nom["body_inertia"][ab] * ms[..., None]
        f["dof_damping"][ids[:, None], ad] = nom["dof_damping"][ad] * self._u(*cfg.dr_damping, k, 14)
        f["dof_frictionloss"][ids[:, None], ad] = nom["dof_frictionloss"][ad] * self._u(*cfg.dr_friction, k, 14)
        f["dof_armature"][ids[:, None], ad] = nom["dof_armature"][ad] * self._u(*cfg.dr_armature, k, 14)
        g = nom["actuator_gainprm"][aa]
        f["actuator_gainprm"][ids[:, None], aa, GAIN_KP] = g[:, GAIN_KP] * self._u(*cfg.dr_gain, k, 14)
        f["actuator_gainprm"][ids[:, None], aa, GAIN_KD] = g[:, GAIN_KD] * self._u(*cfg.dr_gain, k, 14)
        self.ff_scale[ids] = self._u(*cfg.dr_ff, k, 14)
        self.latency[ids] = torch.randint(cfg.dr_latency[0], cfg.dr_latency[1] + 1, (k,), device=self.dev, generator=self.gen)

    def _reset_ids(self, ids):
        cfg, k = self.cfg, len(ids)
        if k == 0:
            return
        self.qpos[ids] = self.qpos0
        self.qvel[ids] = 0.0
        self.warm[ids] = 0.0
        self.ctrl[ids] = self.ctrl0
        self._randomise(ids)
        home = self.home + 0.05 * torch.randn(k, 14, device=self.dev, generator=self.gen)
        q0 = torch.where(torch.rand(k, 1, device=self.dev, generator=self.gen) < cfg.p_reset_home, home,
                         self.bank_q[self._sample_bank(k)])
        q0 = torch.clamp(q0, self.lo_cmd, self.hi_cmd)
        self.qpos[ids[:, None], self.qadr] = q0
        self.ctrl[ids[:, None], self.c_pos] = q0
        self.ctrl[ids[:, None], self.c_vel] = 0.0
        self.ctrl[ids[:, None], self.c_ff] = 0.0
        self.q_des[ids] = q0
        self.q_des_prev[ids] = q0
        self.q_des_prev2[ids] = q0
        self.prev_action[ids] = 0.0
        self.t[ids] = 0
        self.ep_return[ids] = 0.0
        self.ep_len[ids] = 0
        self._new_goals(ids)

    def reset(self):
        with torch.cuda.stream(self.stream):
            self._reset_ids(self._all)
            self._launch(self.g_fwd)
            self.ctrl[:, self.c_ff] = self.ff_scale * self.bias[:, self.dadr]
            out = self._observe()
        torch.cuda.current_stream(self.dev).wait_stream(self.stream)
        return out

    # ── observation ──────────────────────────────────────────────────────────
    def _observe(self):
        cfg, n = self.cfg, self.n
        q, dq = self.qpos[:, self.qadr], self.qvel[:, self.dadr]
        pos, rot = self._tcp()
        e_p = self.goal_pos - pos
        e_r = T.rot_error(self.goal_rot, rot)
        goal_rel = self.goal_pos - self.shoulder
        tau = self.sens[:, self.s_tau]

        def pack(qv, dqv, epv, erv):
            return torch.cat([(qv - self.mid) / self.half, 0.25 * dqv, 4.0 * (self.q_des - qv), self.prev_action,
                              (4.0 * epv).reshape(n, 6), erv.reshape(n, 6), (2.0 * goal_rel).reshape(n, 6),
                              T.rot6d(self.goal_rot).reshape(n, 12)], 1)

        clean = pack(q, dq, e_p, e_r)
        self._e_p_meas, self._e_r_meas = e_p, e_r
        if cfg.obs_noise:
            rn = lambda s, *shape: s * torch.randn(*shape, device=self.dev, generator=self.gen)
            qn = torch.round(q / self.q_lsb) * self.q_lsb + rn(3e-4, n, 14)
            dqn = torch.round(dq / self.dq_lsb) * self.dq_lsb + rn(0.02, n, 14)
            epn, ern = e_p + rn(5e-4, n, 2, 3), e_r + rn(2e-3, n, 2, 3)
            obs = pack(qn, dqn, epn, ern)
            self._e_p_meas, self._e_r_meas = epn, ern
        else:
            obs = clean
        critic = torch.cat([clean, tau / self.tau_peak, self.ff_scale - 1.0, (self.latency / max(cfg.chunks, 1))[:, None]], 1)
        return obs, critic

    # ── control layer (mirror of DualArmEnv) ─────────────────────────────────
    def _authority(self):
        cfg = self.cfg
        ep, er = self._e_p_meas.norm(dim=-1), self._e_r_meas.norm(dim=-1)
        g = torch.clamp(torch.maximum(ep / cfg.gate_pos, er / cfg.gate_rot), 0.0, 1.0) ** 2
        out = g.repeat_interleave(7, dim=1)
        out[:, 6::7] = 1.0
        return out

    def _base_action(self):
        base = T.resolved_rate(self._e_p_meas, self._e_r_meas, self.cfg.res_k_pos, self.cfg.res_k_rot)
        base[..., 6] = 0.0
        return base.reshape(self.n, 14)

    def _task_delta(self, a, q):
        pos, _ = self._tcp()
        jac = T.jacobian_from_frames(pos, self.xanchor[:, self.jids], self.xaxis[:, self.jids])
        n = self.n
        dq = T.task_to_joint(jac, a.reshape(n, 2, 7), q.reshape(n, 2, 7), self.home[:7], self.dt, self.dq_max[:7],
                             self.q_des.reshape(n, 2, 7), self.lo_cmd.reshape(2, 7), self.hi_cmd.reshape(2, 7))
        return dq.reshape(n, 14)

    def _simulate(self, q_new):
        cfg = self.cfg
        q = self.qpos[:, self.qadr]
        q_new = torch.clamp(torch.clamp(q_new, q - cfg.track_window, q + cfg.track_window), self.lo_cmd, self.hi_cmd)
        self.q_des_prev2.copy_(self.q_des_prev)
        self.q_des_prev.copy_(self.q_des)
        self.q_des.copy_(q_new)
        c = cfg.chunks
        v_new = (self.q_des - self.q_des_prev) / self.dt
        v_old = (self.q_des_prev - self.q_des_prev2) / self.dt
        lat = self.latency[:, None]
        for k in range(c):
            fresh = k >= lat
            q_cmd = torch.where(fresh, self.q_des_prev + (self.q_des - self.q_des_prev) * ((k + 1 - lat) / c),
                                self.q_des_prev2 + (self.q_des_prev - self.q_des_prev2) * ((c + k + 1 - lat) / c))
            self.ctrl[:, self.c_pos] = q_cmd
            self.ctrl[:, self.c_vel] = torch.where(fresh, v_new, v_old)
            self.ctrl[:, self.c_ff] = self.ff_scale * self.bias[:, self.dadr]
            self._launch(self.g_sub)

    # ── step ─────────────────────────────────────────────────────────────────
    def step(self, action: torch.Tensor):
        cfg = self.cfg
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            a = torch.clamp(action.to(self.dev, torch.float32), -1.0, 1.0)
            q = self.qpos[:, self.qadr]
            a_task = torch.clamp(self._base_action() + a * self.res_scale * self._authority(), -1.0, 1.0)
            self._simulate(self.q_des + self._task_delta(a_task, q))
            self._launch(self.g_fwd)                             # make kinematics and sensors describe the new state
            self.t += 1
            self.ep_len += 1
            pos, rot = self._tcp()
            e_p = self.goal_pos - pos
            e_r = T.rot_error(self.goal_rot, rot)
            ep, er = e_p.norm(dim=-1), e_r.norm(dim=-1)
            tau = self.sens[:, self.s_tau]
            hit = (self.sens[:, self.s_hit] > 0).any(dim=1)
            q = self.qpos[:, self.qadr]
            track = (cfg.w_pos_coarse * torch.exp(-ep / cfg.k_pos_coarse) + cfg.w_pos_fine * torch.exp(-ep / cfg.k_pos_fine)
                     + cfg.w_rot_coarse * torch.exp(-er / cfg.k_rot_coarse) + cfg.w_rot_fine * torch.exp(-er / cfg.k_rot_fine)).mean(1)
            ok = (ep < cfg.success_pos) & (er < cfg.success_rot)
            d_a = a - self.prev_action
            soft = torch.clamp((q - self.mid).abs() / self.half - 0.92, min=0.0) / 0.08
            reward = (track + cfg.w_bonus * ok.float().mean(1) - cfg.w_action_rate * (d_a * d_a).mean(1)
                      - cfg.w_torque * ((tau / self.tau_peak) ** 2).mean(1) - cfg.w_residual * (a * a).mean(1)
                      - cfg.w_limit * soft.mean(1) - cfg.w_hit * hit.float())
            self.prev_action.copy_(a)
            bad = ~torch.isfinite(self.qpos).all(dim=1)
            terminated = (hit & cfg.terminate_on_hit) | bad
            reward = torch.where(bad, torch.zeros_like(reward), reward)
            truncated = (self.t >= self.max_steps) & ~terminated
            done = terminated | truncated
            self.ep_return += reward
            swap = ((self.t % self.resample_steps) == 0) & ~done
            goal_done = swap | truncated
            info = {"pos_err": ep, "rot_err": er, "hit": hit, "success": ok.all(1), "goal_done": goal_done,
                    "tau_ratio": tau.abs() / self.tau_rated, "ep_return": self.ep_return.clone(),
                    "ep_len": self.ep_len.clone(), "done": done, "time_out": truncated}
            sw = torch.nonzero(swap)[:, 0]
            if len(sw):
                self._new_goals(sw)
            dn = torch.nonzero(done)[:, 0]
            if len(dn):
                self.qpos[dn] = torch.nan_to_num(self.qpos[dn])
                self._reset_ids(dn)
                self._launch(self.g_fwd)
                self.ctrl[dn[:, None], self.c_ff] = self.ff_scale[dn] * self.bias[dn[:, None], self.dadr]
            obs, critic = self._observe()
        torch.cuda.current_stream(self.dev).wait_stream(self.stream)
        info = {k: v.cpu().numpy() for k, v in info.items()}
        return obs, critic, reward, terminated, truncated, info
