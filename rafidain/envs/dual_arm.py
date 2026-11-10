"""Batched bimanual learning environment.

Dozens to thousands of copies of the station are simulated side by side by
``mujoco.batch.Batch`` on every CPU thread; each copy has its own physical
parameters (domain randomisation), its own control latency and its own goals.

What the policy controls — and why it transfers to the real robot
    The 14-D action is a *rate-limited increment of the joint position
    set-points*.  The set-points are tracked by the MIT-mode impedance loop of
    every drive (simulated by the ``dcmotor`` actuators, with the real
    torque–speed envelope) plus a model-based torque feed-forward, exactly the
    command a host sends over CAN:   (q_des, q̇_des, kp, kd, τ_ff).
    The policy therefore never commands a torque that the hardware cannot
    produce nor a speed above the joint rating, and its output is smooth by
    construction.

Timing
    physics 500 Hz (the CAN set-point rate) · policy 50 Hz · inside a policy
    step the host interpolates the set-point and refreshes τ_ff every chunk.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import batch as mjbatch

from .. import spec as specmod
from ..control.kinematics import rot6d, rot_error
from ..control.task_space import jacobian_from_frames, resolved_rate, task_to_joint
from ..model import mjcf
from ..model.index import RobotIndex
from .bank import load_bank

STAGE_NONE = int(mujoco.mjtStage.mjSTAGE_NONE)
STAGE_VEL = int(mujoco.mjtStage.mjSTAGE_VEL)
GAIN_KP, GAIN_KD = 4, 6            # slots of kp / kd inside actuator_gainprm of a dcmotor


@dataclass
class EnvConfig:
    task: str = "reach"
    model_xml: str | None = None   # use another model (the cooperation scenarios) instead of the reach model
    use_bank: bool = True          # random reach goals; the cooperation scenarios make their own
    action_space: str = "task"     # task: tool twist + posture through the DLS layer · joint: Δ joint set-points
    residual: bool = True          # task space only: the policy adds a correction to the resolved-rate law
    res_k_pos: float = 5.0         # 1/s  gains of that classical law
    res_k_rot: float = 5.0
    w_residual: float = 0.01       # keeps the correction small where the classical law already works
    res_scale: float = 0.5         # authority of the correction on the tool twist (the posture channel is the policy's)
    gate_pos: float = 0.05         # m    the correction fades out linearly inside these errors: the classical law
    gate_rot: float = 0.30         # rad  owns the final approach (authority scheduling)
    num_envs: int = 256
    nthread: int = 0               # 0 → one thread per logical CPU
    seed: int = 0
    episode_s: float = 8.0
    resample_s: float = 4.0        # a new goal arrives inside the episode
    chunks: int = 5                # set-point / feed-forward refreshes per policy step
    p_table: float = 0.7           # share of goals inside the tabletop working volume
    p_reset_home: float = 0.4      # episodes that start from the home pose (others: random feasible pose)
    track_window: float = 0.30     # |q_des − q| is kept below this [rad] (anti wind-up)
    domain_rand: bool = True
    obs_noise: bool = True
    terminate_on_hit: bool = True
    # reward
    w_pos_coarse: float = 0.15
    w_pos_fine: float = 0.30
    w_rot_coarse: float = 0.15
    w_rot_fine: float = 0.25
    w_bonus: float = 0.15
    k_pos_coarse: float = 0.20     # m
    k_pos_fine: float = 0.02
    k_rot_coarse: float = 0.60     # rad
    k_rot_fine: float = 0.12
    w_action_rate: float = 0.02
    w_torque: float = 0.02
    w_limit: float = 0.10
    w_hit: float = 2.0
    success_pos: float = 0.010     # m
    success_rot: float = 0.10      # rad
    # domain randomisation ranges
    dr_mass: tuple = (0.90, 1.10)
    dr_damping: tuple = (0.5, 2.0)
    dr_friction: tuple = (0.5, 2.0)
    dr_armature: tuple = (0.8, 1.25)
    dr_gain: tuple = (0.9, 1.1)
    dr_ff: tuple = (0.85, 1.15)    # error of the model-based torque feed-forward
    dr_latency: tuple = (0, 2)     # control latency in chunks (inclusive)


class DualArmEnv:
    """Vectorised environment: every array has a leading dimension ``num_envs``."""

    def __init__(self, cfg: EnvConfig | None = None, **kw):
        self.cfg = cfg = cfg or EnvConfig(**kw)
        self.spec = sp = specmod.load()
        self.xml_path = cfg.model_xml or mjcf.model_path("sim", cfg.task)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.idx = idx = RobotIndex(self.model, sp)
        self.n = n = cfg.num_envs
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = sp.dt * sp.decimation
        assert sp.decimation % cfg.chunks == 0, "chunks must divide the decimation"
        self.sub = sp.decimation // cfg.chunks
        self.max_steps = int(round(cfg.episode_s / self.dt))
        self.resample_steps = int(round(cfg.resample_s / self.dt))

        self.b = b = mjbatch.Batch(self.model, nsim=n, nthread=cfg.nthread)
        self.qpos, self.qvel, self.ctrl = b.bind("qpos"), b.bind("qvel"), b.bind("ctrl")
        self.sens, self.bias = b.bind("sensordata"), b.bind("qfrc_bias")
        self.site_xpos, self.site_xmat = b.bind("site_xpos"), b.bind("site_xmat")
        self.mocap_pos, self.mocap_quat = b.bind("mocap_pos"), b.bind("mocap_quat")
        self.xaxis, self.xanchor = b.bind("xaxis"), b.bind("xanchor")
        self._jids = np.array([[self.model.joint(f"{s}_{j.name}").id for j in sp.joints] for s in ("r", "l")])  # (2,7)
        self.key_home = self.model.key("home").id

        # constants ---------------------------------------------------------
        self.lo, self.hi = idx.lo, idx.hi
        span = self.hi - self.lo
        self.mid, self.half = 0.5 * (self.lo + self.hi), 0.5 * span
        soft = np.radians(2.0)
        self.lo_cmd, self.hi_cmd = self.lo + soft, self.hi - soft
        self.dq_max = np.tile(sp.arr("vel_cmd"), 2) * self.dt
        self.tau_peak = np.tile(sp.act_arr("torque_peak"), 2)
        self.tau_rated = np.tile(sp.act_arr("torque_rated"), 2)
        self.home = np.tile(sp.home, 2)
        self.shoulder = np.stack([sp.shoulder_world(s) for s in ("r", "l")])        # (2, 3)
        # CAN feedback quantisation of the MIT frame: position 16 bit over ±P_MAX, velocity 12 bit over ±V_MAX
        self.q_lsb = np.tile([2 * j.actuator.mit["p_max"] / 65535 for j in sp.joints], 2)
        self.dq_lsb = np.tile([2 * j.actuator.mit["v_max"] / 4095 for j in sp.joints], 2)

        self.bank = load_bank(self.model, self.xml_path) if cfg.use_bank else None

        # per-env model parameters (domain randomisation) ----------------------
        self._nom = {}
        self._exp = {}
        if cfg.domain_rand:
            for name in ("body_mass", "body_inertia", "dof_damping", "dof_frictionloss", "dof_armature", "actuator_gainprm"):
                self._nom[name] = np.array(getattr(self.model, name))
                self._exp[name] = b.expand(name)
        self._arm_bodies = np.concatenate([idx[s].bodies for s in ("r", "l")])
        self._arm_dofs = idx.dadr
        self._arm_acts = np.concatenate([idx[s].act for s in ("r", "l")])

        # state -------------------------------------------------------------
        self.q_des = np.zeros((n, 14))          # set-point issued at the last policy step
        self.q_des_prev = np.zeros((n, 14))     # the one before (needed to replay the interpolation under latency)
        self.q_des_prev2 = np.zeros((n, 14))
        self.prev_action = np.zeros((n, 14))
        self.ff_scale = np.ones((n, 14))
        self.latency = np.zeros(n, dtype=np.int64)
        self.goal_idx = np.zeros(n, dtype=np.int64)
        self.goal_pos = np.zeros((n, 2, 3))
        self.goal_rot = np.tile(np.eye(3), (n, 2, 1, 1))
        self.t = np.zeros(n, dtype=np.int64)
        self.ep_return = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)

        self.act_dim = 14
        self.obs_dim = 14 * 4 + 2 * 15
        self.critic_dim = self.obs_dim + 14 + 14 + 1
        self._all = np.arange(n)
        self._post_init()
        self._res_scale = np.tile(np.r_[np.full(6, cfg.res_scale), 1.0], 2)
        self.reset()

    def _post_init(self):
        """Hook for subclasses: called once the batch and the state arrays exist, before the first reset."""

    # ── helpers ──────────────────────────────────────────────────────────────
    def _tcp(self) -> tuple[np.ndarray, np.ndarray]:
        pos = self.site_xpos[:, self.idx.tcp, :]                                   # (n, 2, 3)
        rot = self.site_xmat[:, self.idx.tcp, :].reshape(self.n, 2, 3, 3)
        return pos, rot

    def _randomise(self, ids: np.ndarray):
        cfg, rng, k = self.cfg, self.rng, len(ids)
        if not cfg.domain_rand:
            return
        u = lambda r, shape: rng.uniform(r[0], r[1], size=shape)
        ab, ad, aa = self._arm_bodies, self._arm_dofs, self._arm_acts
        ms = u(cfg.dr_mass, (k, len(ab)))
        self._exp["body_mass"][ids[:, None], ab] = self._nom["body_mass"][ab] * ms
        self._exp["body_inertia"][ids[:, None], ab] = self._nom["body_inertia"][ab] * ms[:, :, None]
        self._exp["dof_damping"][ids[:, None], ad] = self._nom["dof_damping"][ad] * u(cfg.dr_damping, (k, 14))
        self._exp["dof_frictionloss"][ids[:, None], ad] = self._nom["dof_frictionloss"][ad] * u(cfg.dr_friction, (k, 14))
        self._exp["dof_armature"][ids[:, None], ad] = self._nom["dof_armature"][ad] * u(cfg.dr_armature, (k, 14))
        g = self._nom["actuator_gainprm"][aa]
        self._exp["actuator_gainprm"][ids[:, None], aa, GAIN_KP] = g[:, GAIN_KP] * u(cfg.dr_gain, (k, 14))
        self._exp["actuator_gainprm"][ids[:, None], aa, GAIN_KD] = g[:, GAIN_KD] * u(cfg.dr_gain, (k, 14))
        self.ff_scale[ids] = u(cfg.dr_ff, (k, 14))
        self.latency[ids] = rng.integers(cfg.dr_latency[0], cfg.dr_latency[1] + 1, size=k)
        self.b.set_const(ids)

    def _new_goals(self, ids: np.ndarray):
        j = self.bank.sample(self.rng, len(ids), self.cfg.p_table)
        self.goal_idx[ids] = j
        self.goal_pos[ids] = self.bank.pos[j]
        self.goal_rot[ids] = self.bank.rot[j]
        if self.mocap_pos.shape[1] >= 2:
            self.mocap_pos[ids, :2] = self.bank.pos[j]
            for a in range(2):
                self.mocap_quat[ids, a] = _mat2quat(self.bank.rot[j, a])

    def _reset_ids(self, ids: np.ndarray):
        cfg, rng, idx = self.cfg, self.rng, self.idx
        k = len(ids)
        if k == 0:
            return
        self.b.reset(ids, keyframe=self.key_home, stage=STAGE_NONE)
        self._randomise(ids)
        q0 = np.where(rng.random((k, 1)) < cfg.p_reset_home,
                      self.home + rng.normal(0.0, 0.05, size=(k, 14)),
                      self.bank.q[self.bank.sample(rng, k, cfg.p_table)])
        q0 = np.clip(q0, self.lo_cmd, self.hi_cmd)
        self.qpos[ids[:, None], idx.qadr] = q0
        self.qvel[ids] = 0.0
        self.ctrl[ids[:, None], idx.c_pos] = q0
        self.ctrl[ids[:, None], idx.c_vel] = 0.0
        self.ctrl[ids[:, None], idx.c_ff] = 0.0
        self.q_des[ids] = self.q_des_prev[ids] = self.q_des_prev2[ids] = q0
        self.prev_action[ids] = 0.0
        self.t[ids] = 0
        self.ep_return[ids] = 0.0
        self.ep_len[ids] = 0
        self._new_goals(ids)
        self.b.forward(ids, stage=STAGE_VEL)
        self.ctrl[ids[:, None], idx.c_ff] = self.ff_scale[ids] * self.bias[ids[:, None], idx.dadr]

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._reset_ids(self._all)
        return self._observe()

    # ── observation ──────────────────────────────────────────────────────────
    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        cfg, idx, n = self.cfg, self.idx, self.n
        q = self.qpos[:, idx.qadr]
        dq = self.qvel[:, idx.dadr]
        pos, rot = self._tcp()
        e_p = self.goal_pos - pos                                                   # (n, 2, 3)
        e_r = rot_error(self.goal_rot, rot)                                         # (n, 2, 3)
        self._e_p, self._e_r = e_p, e_r
        goal_rel = self.goal_pos - self.shoulder[None]
        tau = self.sens[:, idx.s_tau]

        def pack(qv, dqv, epv, erv):
            return np.concatenate([
                (qv - self.mid) / self.half, 0.25 * dqv, 4.0 * (self.q_des - qv), self.prev_action,
                (4.0 * epv).reshape(n, 6), erv.reshape(n, 6), (2.0 * goal_rel).reshape(n, 6),
                rot6d(self.goal_rot).reshape(n, 12)], axis=1)

        clean = pack(q, dq, e_p, e_r)
        self._e_p_meas, self._e_r_meas = e_p, e_r
        if cfg.obs_noise:
            rng = self.rng
            qn = np.round(q / self.q_lsb) * self.q_lsb + rng.normal(0.0, 3e-4, size=q.shape)
            dqn = np.round(dq / self.dq_lsb) * self.dq_lsb + rng.normal(0.0, 0.02, size=dq.shape)
            epn = e_p + rng.normal(0.0, 5e-4, size=e_p.shape)
            ern = e_r + rng.normal(0.0, 2e-3, size=e_r.shape)
            obs = pack(qn, dqn, epn, ern)
            self._e_p_meas, self._e_r_meas = epn, ern
        else:
            obs = clean
        critic = np.concatenate([clean, tau / self.tau_peak, self.ff_scale - 1.0,
                                 (self.latency / max(cfg.chunks, 1))[:, None]], axis=1)
        return obs.astype(np.float32), critic.astype(np.float32)

    # ── step ─────────────────────────────────────────────────────────────────
    def step(self, action: np.ndarray):
        cfg, idx, n = self.cfg, self.idx, self.n
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q = self.qpos[:, idx.qadr]
        if cfg.action_space == "task":
            if cfg.residual:
                a_task = np.clip(self.base_action() + a * self._res_scale * self.authority(), -1.0, 1.0)
            else:
                a_task = a
            q_new = self.q_des + self.task_delta(a_task, q)
        else:
            q_new = self.q_des + a * self.dq_max
        failed = self._simulate(q_new)

        self.t += 1
        self.ep_len += 1
        pos, rot = self._tcp()
        e_p = self.goal_pos - pos
        e_r = rot_error(self.goal_rot, rot)
        ep = np.linalg.norm(e_p, axis=2)                                           # (n, 2)
        er = np.linalg.norm(e_r, axis=2)
        tau = self.sens[:, idx.s_tau]
        hit = (self.sens[:, idx.s_hit] > 0).any(axis=1)
        q = self.qpos[:, idx.qadr]

        track = (cfg.w_pos_coarse * np.exp(-ep / cfg.k_pos_coarse) + cfg.w_pos_fine * np.exp(-ep / cfg.k_pos_fine)
                 + cfg.w_rot_coarse * np.exp(-er / cfg.k_rot_coarse) + cfg.w_rot_fine * np.exp(-er / cfg.k_rot_fine)).mean(axis=1)
        ok = (ep < cfg.success_pos) & (er < cfg.success_rot)
        bonus = cfg.w_bonus * ok.mean(axis=1)
        d_a = a - self.prev_action
        soft = np.clip(np.abs(q - self.mid) / self.half - 0.92, 0.0, None) / 0.08
        reward = (track + bonus
                  - cfg.w_action_rate * np.mean(d_a * d_a, axis=1)
                  - cfg.w_torque * np.mean((tau / self.tau_peak) ** 2, axis=1)
                  - (cfg.w_residual * np.mean(a * a, axis=1) if cfg.residual else 0.0)
                  - cfg.w_limit * np.mean(soft, axis=1)
                  - cfg.w_hit * hit)
        self.prev_action[:] = a

        terminated = hit & cfg.terminate_on_hit
        bad = ~np.isfinite(self.qpos).all(axis=1)
        if failed is not None:
            bad[failed] = True
        terminated |= bad
        reward = np.where(bad, 0.0, reward)
        truncated = (self.t >= self.max_steps) & ~terminated
        done = terminated | truncated
        self.ep_return += reward

        # a goal is "finished" when it is about to be replaced: that is when accuracy is measured
        swap = ((self.t % self.resample_steps) == 0) & ~done
        goal_done = swap | truncated
        info = {"pos_err": ep, "rot_err": er, "hit": hit, "success": ok.all(axis=1), "goal_done": goal_done,
                "tau_ratio": np.abs(tau) / self.tau_rated, "ep_return": self.ep_return.copy(),
                "ep_len": self.ep_len.copy(), "done": done, "time_out": truncated}
        if swap.any():
            self._new_goals(np.nonzero(swap)[0])
        if done.any():
            self._reset_ids(np.nonzero(done)[0])
        obs, critic = self._observe()
        return obs, critic, reward.astype(np.float32), terminated, truncated, info

    def _simulate(self, q_new: np.ndarray):
        """Send new joint set-points through the drives for one policy step (interpolation, latency, feed-forward)."""
        cfg, idx = self.cfg, self.idx
        q = self.qpos[:, idx.qadr]
        q_new = np.clip(q_new, q - cfg.track_window, q + cfg.track_window)
        q_new = np.clip(q_new, self.lo_cmd, self.hi_cmd)
        self.q_des_prev2[:] = self.q_des_prev
        self.q_des_prev[:] = self.q_des
        self.q_des[:] = q_new
        c = cfg.chunks
        v_new = (self.q_des - self.q_des_prev) / self.dt
        v_old = (self.q_des_prev - self.q_des_prev2) / self.dt
        lat = self.latency[:, None]
        failed = None
        for k in range(c):
            # what the host computed `lat` chunks ago is what the drives execute now
            fresh = k >= lat
            ph_new = (k + 1 - lat) / c
            ph_old = (c + k + 1 - lat) / c
            q_cmd = np.where(fresh, self.q_des_prev + (self.q_des - self.q_des_prev) * ph_new,
                             self.q_des_prev2 + (self.q_des_prev - self.q_des_prev2) * ph_old)
            self.ctrl[:, idx.c_pos] = q_cmd
            self.ctrl[:, idx.c_vel] = np.where(fresh, v_new, v_old)
            self.ctrl[:, idx.c_ff] = self.ff_scale * self.bias[:, idx.dadr]
            try:
                self.b.step(nstep=self.sub, stage=STAGE_VEL)
            except mjbatch.SimulationError as exc:      # a diverged copy is reset, the others carry on
                failed = exc.ids if failed is None else np.union1d(failed, exc.ids)
        return failed

    def jacobians(self) -> np.ndarray:
        """(n, 2, 6, 7) TCP Jacobians of both arms at the current state (from the joint frames)."""
        pos, _ = self._tcp()
        return jacobian_from_frames(pos, self.xanchor[:, self._jids], self.xaxis[:, self._jids])

    def base_action(self) -> np.ndarray:
        """Classical resolved-rate law on the measured tool errors (the residual policy's starting point)."""
        cfg = self.cfg
        base = resolved_rate(self._e_p_meas, self._e_r_meas, cfg.res_k_pos, cfg.res_k_rot)
        base[..., 6] = 0.0                     # posture: neutral (s = 0.5); the policy owns this channel
        return base.reshape(self.n, 14)

    def authority(self) -> np.ndarray:
        """(n, 14) gate of the learned correction: 1 far from the goal, → 0 at it (posture channel always 1)."""
        cfg = self.cfg
        ep = np.linalg.norm(self._e_p_meas, axis=2)
        er = np.linalg.norm(self._e_r_meas, axis=2)
        g = np.clip(np.maximum(ep / cfg.gate_pos, er / cfg.gate_rot), 0.0, 1.0) ** 2       # (n, 2)
        out = np.repeat(g, 7, axis=1)
        out[:, 6::7] = 1.0
        return out

    def task_delta(self, a: np.ndarray, q: np.ndarray) -> np.ndarray:
        jac = self.jacobians()
        dq = task_to_joint(jac, a.reshape(self.n, 2, 7), q.reshape(self.n, 2, 7), self.home[:7],
                           self.dt, self.dq_max[:7], base=self.q_des.reshape(self.n, 2, 7),
                           lo=self.lo_cmd.reshape(2, 7), hi=self.hi_cmd.reshape(2, 7))
        return dq.reshape(self.n, 14)

    # ── access for rendering / evaluation ────────────────────────────────────
    def state(self, i: int = 0) -> dict:
        return {"qpos": self.qpos[i].copy(), "mocap_pos": self.mocap_pos[i].copy(), "mocap_quat": self.mocap_quat[i].copy()}

    def close(self):
        self.b = None


def _mat2quat(r: np.ndarray) -> np.ndarray:
    """Stack of rotation matrices (k, 3, 3) → quaternions (k, 4) in MuJoCo order (w, x, y, z)."""
    out = np.zeros((len(r), 4))
    for i in range(len(r)):
        mujoco.mju_mat2Quat(out[i], np.ascontiguousarray(r[i]).ravel())
    return out
