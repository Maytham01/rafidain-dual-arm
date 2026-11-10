"""Batched environment for the two-arm cooperation scenarios.

It is the reach environment (same drives, feed-forward, randomised robot physics,
control latency and sensor model) with objects on the table, gripper control and a
Cartesian tracking interface:

    env.track(goal_pos, goal_rot, twist_ff, grip)

moves both tool centre points along the given targets (resolved-rate law with
velocity feed-forward → joint-limit-weighted task layer → MIT drives) and drives
the two grippers to the given per-finger openings.  Objects are randomised per
copy: pose, mass, and the grip friction of the pads; their poses are "measured"
with camera-like noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..control.kinematics import rot_error
from ..control.task_space import V_LIN, W_ANG
from ..envs.dual_arm import STAGE_NONE, STAGE_VEL, DualArmEnv, EnvConfig
from ..model import mjcf
from ..model.mjcf import COOP
from . import geometry as G

OBJECTS = {"handover": ("bar",), "carry": ("tray",), "insert": ("sleeve", "peg")}
GHOST = {"handover": "bar_goal", "carry": "tray_goal"}
OPEN = 0.040                   # per-finger opening command when open [m]


@dataclass
class CoopConfig:
    task: str = "handover"
    num_envs: int = 64
    nthread: int = 0
    seed: int = 0
    domain_rand: bool = True
    vision_pos_noise: float = 0.0005     # m   camera measurement of object poses
    vision_rot_noise: float = 0.003      # rad
    k_pos: float = 6.0                   # 1/s tracking gains of the resolved-rate law
    k_rot: float = 5.0
    dr_obj_mass: tuple = (0.7, 1.5)
    dr_pad_friction: tuple = (0.5, 1.0)  # × nominal pad friction (contact friction = max of the pair)
    dr_table_friction: tuple = (0.6, 1.2)


class CoopEnv(DualArmEnv):
    def __init__(self, cfg: CoopConfig | None = None, **kw):
        self.ccfg = cc = cfg or CoopConfig(**kw)
        super().__init__(EnvConfig(model_xml=mjcf.coop_path(cc.task, "sim"), use_bank=False, num_envs=cc.num_envs,
                                   nthread=cc.nthread, seed=cc.seed, domain_rand=cc.domain_rand, obs_noise=False,
                                   action_space="task", residual=False, terminate_on_hit=False, episode_s=1e9,
                                   resample_s=1e9, p_reset_home=1.0))

    # ── set-up ───────────────────────────────────────────────────────────────
    def _post_init(self):
        m, cc = self.model, self.ccfg
        self.task = cc.task
        self.obj_names = OBJECTS[cc.task]
        self.obj_body = {o: m.body(o).id for o in self.obj_names}
        self.obj_qadr = {o: m.jnt_qposadr[m.body_jntadr[m.body(o).id]] for o in self.obj_names}
        self.obj_dadr = {o: m.jnt_dofadr[m.body_jntadr[m.body(o).id]] for o in self.obj_names}
        self.obj_geoms = {o: np.nonzero(m.geom_bodyid == m.body(o).id)[0] for o in self.obj_names}
        self.ghost = int(m.body_mocapid[m.body(GHOST[cc.task]).id]) if cc.task in GHOST else -1
        self.xpos, self.xquat = self.b.bind("xpos"), self.b.bind("xquat")
        sa = lambda name: int(m.sensor_adr[m.sensor(name).id])
        self.s_arm_arm = sa("arm_arm")
        self.s_env_hit = np.array([sa("r_env_hit"), sa("l_env_hit")])
        self.pad_geoms = np.array([m.geom(f"{s}_{f}_c").id for s in ("r", "l") for f in ("finger_a", "finger_b")])
        self.table_geom = m.geom("table_c").id
        if cc.domain_rand:
            for name in ("body_mass", "body_inertia", "geom_friction"):
                if name not in self._nom:
                    self._nom[name] = np.array(getattr(m, name))
                    self._exp[name] = self.b.expand(name)
        self.grip = np.full((self.n, 2), OPEN)
        self.goal_obj_pos = np.zeros((self.n, 3))
        self.goal_obj_rot = np.tile(np.eye(3), (self.n, 1, 1))
        self.role = np.zeros(self.n, dtype=np.int64)       # 0: right arm leads (gives / holds), 1: left arm leads
        self.time = np.zeros(self.n)

    # ── reset ────────────────────────────────────────────────────────────────
    def _reset_ids(self, ids: np.ndarray):
        if not hasattr(self, "ccfg") or not hasattr(self, "obj_names"):
            return                                          # first reset inside the base constructor
        cc, rng, idx, k = self.ccfg, self.rng, self.idx, len(ids)
        if k == 0:
            return
        self.b.reset(ids, keyframe=self.key_home, stage=STAGE_NONE)
        self._randomise(ids)
        if cc.domain_rand:
            mb = self._nom["body_mass"]
            for o in self.obj_names:
                b = self.obj_body[o]
                s = rng.uniform(*cc.dr_obj_mass, size=k)
                self._exp["body_mass"][ids, b] = mb[b] * s
                self._exp["body_inertia"][ids, b] = self._nom["body_inertia"][b] * s[:, None]
            f = self._nom["geom_friction"]
            self._exp["geom_friction"][ids[:, None], self.pad_geoms, 0] = f[self.pad_geoms, 0] * rng.uniform(
                *cc.dr_pad_friction, size=(k, len(self.pad_geoms)))
            self._exp["geom_friction"][ids, self.table_geom, 0] = f[self.table_geom, 0] * rng.uniform(
                *cc.dr_table_friction, size=k)
            self.b.set_const(ids)
        q0 = np.clip(self.home + rng.normal(0.0, 0.02, size=(k, 14)), self.lo_cmd, self.hi_cmd)
        self.qpos[ids[:, None], idx.qadr] = q0
        self.qpos[ids[:, None], idx.q_finger] = OPEN
        self.qvel[ids] = 0.0
        self.ctrl[ids[:, None], idx.c_pos] = q0
        self.ctrl[ids[:, None], idx.c_vel] = 0.0
        self.ctrl[ids[:, None], idx.c_ff] = 0.0
        self.ctrl[ids[:, None], idx.c_grip] = OPEN
        self.q_des[ids] = self.q_des_prev[ids] = self.q_des_prev2[ids] = q0
        self.grip[ids] = OPEN
        self.time[ids] = 0.0
        self.role[ids] = rng.integers(0, 2, size=k)
        self._spawn(ids)
        self.b.forward(ids, stage=STAGE_VEL)
        self.ctrl[ids[:, None], idx.c_ff] = self.ff_scale[ids] * self.bias[ids[:, None], idx.dadr]

    def _set_obj(self, ids, name, pos, yaw):
        a = self.obj_qadr[name]
        self.qpos[ids, a:a + 3] = pos
        self.qpos[ids, a + 3:a + 7] = G.mat_to_quat(G.rot_z(yaw))
        self.qvel[ids, self.obj_dadr[name]:self.obj_dadr[name] + 6] = 0.0

    def _spawn(self, ids):
        """Random object poses and goals.  Sign s = −1: the right arm leads, +1: the left arm leads."""
        rng, k = self.rng, len(ids)
        tb = self.spec.station["table"]
        x0, zt = tb["front_edge_x"] + 0.25, tb["height"]
        s = np.where(self.role[ids] == 0, -1.0, 1.0)
        u = lambda a, b: rng.uniform(a, b, size=k)
        if self.task == "handover":
            h = COOP["bar_half"][2]
            self._set_obj(ids, "bar", np.stack([x0 + u(-0.04, 0.06), s * u(0.26, 0.34), np.full(k, zt + h)], -1), u(-0.3, 0.3))
            self.goal_obj_pos[ids] = np.stack([x0 + u(-0.04, 0.06), -s * u(0.26, 0.34), np.full(k, zt + h)], -1)
            self.goal_obj_rot[ids] = G.rot_z(u(-0.3, 0.3))
        elif self.task == "carry":
            hz = COOP["tray_half"][2]
            p0 = np.stack([x0 + u(-0.03, 0.05), u(-0.04, 0.04), np.full(k, zt + hz)], -1)
            yaw0 = u(-0.15, 0.15)
            self._set_obj(ids, "tray", p0, yaw0)
            self.goal_obj_pos[ids] = p0 + np.stack([u(-0.05, 0.08), u(-0.08, 0.08), np.zeros(k)], -1)
            self.goal_obj_rot[ids] = G.rot_z(yaw0 + u(-0.25, 0.25))
        elif self.task == "insert":
            self._set_obj(ids, "sleeve", np.stack([x0 + u(-0.03, 0.05), s * u(0.20, 0.28),
                                                   np.full(k, zt + COOP["sleeve_half_h"])], -1), u(-0.4, 0.4))
            self._set_obj(ids, "peg", np.stack([x0 + u(-0.03, 0.05), -s * u(0.20, 0.28),
                                                np.full(k, zt + COOP["peg_half_l"])], -1), u(-3.1, 3.1))
        if self.ghost >= 0:
            self.mocap_pos[ids, self.ghost] = self.goal_obj_pos[ids]
            self.mocap_quat[ids, self.ghost] = G.mat_to_quat(self.goal_obj_rot[ids])

    # ── measurements ─────────────────────────────────────────────────────────
    def obj_pose(self, name: str, noisy: bool = True):
        b = self.obj_body[name]
        p = self.xpos[:, b].copy()
        r = G.quat_to_mat(self.xquat[:, b])
        if noisy and self.ccfg.vision_pos_noise > 0:
            p = p + self.rng.normal(0, self.ccfg.vision_pos_noise, size=p.shape)
            r = G.exp_so3(self.rng.normal(0, self.ccfg.vision_rot_noise, size=p.shape)) @ r
        return p, r

    def tcp(self):
        return self._tcp()

    # ── control ──────────────────────────────────────────────────────────────
    def track(self, goal_pos, goal_rot, twist_ff=None, grip=None):
        """One 50 Hz step towards the given tool poses (n,2,3)/(n,2,3,3) with optional twist (n,2,6)."""
        cc, idx = self.ccfg, self.idx
        pos, rot = self._tcp()
        e_p = goal_pos - pos
        e_r = rot_error(goal_rot, rot)
        v = cc.k_pos * e_p
        w = cc.k_rot * e_r
        if twist_ff is not None:
            v = v + twist_ff[..., :3]
            w = w + twist_ff[..., 3:]
        a = np.concatenate([np.clip(v / V_LIN, -1, 1), np.clip(w / W_ANG, -1, 1), np.zeros(pos.shape[:-1] + (1,))], -1)
        q = self.qpos[:, idx.qadr]
        q_new = self.q_des + self.task_delta(a.reshape(self.n, 14), q)
        if grip is not None:
            self.grip[:] = grip
        self.ctrl[:, idx.c_grip] = self.grip
        self.mocap_pos[:, :2] = goal_pos                    # show the current arm goals
        self.mocap_quat[:, :2] = G.mat_to_quat(goal_rot)
        failed = self._simulate(q_new)
        self.time += self.dt
        bad = ~np.isfinite(self.qpos).all(axis=1)
        if failed is not None:
            bad[failed] = True
        return {"arm_arm": self.sens[:, self.s_arm_arm] > 0, "env_hit": (self.sens[:, self.s_env_hit] > 0).any(axis=1),
                "bad": bad, "e_p": e_p, "e_r": e_r}

    def reset_all(self):
        self._reset_ids(self._all)
