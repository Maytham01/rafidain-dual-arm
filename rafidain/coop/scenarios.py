"""Cooperation scenarios as vectorised phase scripts with learnable parameters.

Every copy of the station runs its own script independently: phase k computes, when it
starts, the end pose of both tool centre points from *measured* object poses; the tools
then follow minimum-jerk trajectories with velocity feed-forward; "servo" phases instead
recompute their target every step from the measured object poses (visual servoing).
While both arms hold the same object their targets are derived from one object
trajectory, so the closed kinematic chain moves as a single rigid body.

Each scenario exposes PARAMS = {name: (default, low, high)}; the parameters are what the
cross-entropy search (rafidain/coop/learn.py) optimises over thousands of randomised trials.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..model.mjcf import COOP
from . import geometry as G
from .env import OPEN, CoopEnv

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Phase:
    name: str
    end: Callable                      # (ctx, ids) -> (pos (k,2,3), rot (k,2,3,3))
    grip: Callable | None = None       # (ctx, ids) -> (k,2) per-finger opening, applied when the phase starts
    speed: float | str = "speed"       # m/s, or the name of a parameter
    settle: float | str = 0.0          # s after the motion ends
    t_min: float = 0.3
    servo: bool = False                # recompute the end every step, no interpolation
    duration: Callable | None = None   # servo phases: (ctx, ids) -> seconds
    on_exit: Callable | None = None    # (ctx, ids)


@dataclass
class Ctx:
    env: CoopEnv
    p: dict                            # parameter name -> (n,) array
    start_p: np.ndarray = None
    start_r: np.ndarray = None
    end_p: np.ndarray = None
    end_r: np.ndarray = None
    dur: np.ndarray = None
    t: np.ndarray = None
    phase: np.ndarray = None
    offset: dict = field(default_factory=dict)   # name -> (p (n,3), r (n,3,3)) object→tool grasp transform per arm
    log: dict = field(default_factory=dict)


class Scenario:
    PARAMS: dict = {}
    name = "?"

    def __init__(self, env: CoopEnv, params: dict | None = None):
        self.env = env
        n = env.n
        p = {k: np.full(n, v[0], dtype=float) for k, v in self.PARAMS.items()}
        for k, v in (params or {}).items():
            p[k] = np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
        self.ctx = Ctx(env=env, p=p)
        self.phases = self.build()

    # helpers available to every scenario -------------------------------------
    def lead(self, ids):
        """Index (0 right, 1 left) of the arm that leads (gives / holds) and of the other one."""
        a = self.env.role[ids]
        return a, 1 - a

    def hold(self, ids):
        return self.ctx.end_p[ids].copy(), self.ctx.end_r[ids].copy()

    def side_sign(self, arm):
        return np.where(arm == 0, -1.0, 1.0)

    def tool_now(self, ids):
        p, r = self.env.tcp()
        return p[ids], r[ids]

    def record_offset(self, key, obj, arm, ids):
        """Grasp transform object → tool of arm (k,) at this moment (from measurements)."""
        po, ro = self.env.obj_pose(obj)
        pt, rt = self.env.tcp()
        arm = np.broadcast_to(np.asarray(arm), (len(ids),))
        pi, ri = G.inverse(po[ids], ro[ids])
        off = G.compose(pi, ri, pt[ids, arm], rt[ids, arm])
        store = self.ctx.offset.setdefault(key, (np.zeros((self.env.n, 3)), np.tile(np.eye(3), (self.env.n, 1, 1))))
        store[0][ids], store[1][ids] = off
        return off

    def carry_target(self, key, p_obj, r_obj, ids):
        op, orr = self.ctx.offset[key]
        return G.compose(p_obj, r_obj, op[ids], orr[ids])

    # engine --------------------------------------------------------------------
    def reset(self):
        env, c = self.env, self.ctx
        env.reset_all()
        n = env.n
        p, r = env.tcp()
        c.start_p, c.start_r = p.copy(), r.copy()
        c.end_p, c.end_r = p.copy(), r.copy()
        c.dur = np.ones(n)
        c.t = np.zeros(n)
        c.phase = np.zeros(n, dtype=np.int64)
        c.offset = {}
        self.done = np.zeros(n, dtype=bool)
        self.fail = np.zeros(n, dtype=bool)
        self.hit_env = np.zeros(n, dtype=bool)
        self.hit_arms = np.zeros(n, dtype=bool)
        self.phase_t = np.zeros((n, len(self.phases)))
        self.metrics_init()
        self._start(np.arange(n))

    def _par(self, v, ids):
        return self.ctx.p[v][ids] if isinstance(v, str) else np.full(len(ids), float(v))

    def _start(self, ids):
        c = self.ctx
        ids = ids[c.phase[ids] < len(self.phases)]
        for k in np.unique(c.phase[ids]):
            sel = ids[c.phase[ids] == k]
            ph = self.phases[k]
            c.start_p[sel], c.start_r[sel] = c.end_p[sel], c.end_r[sel]
            if ph.grip is not None:
                self.env.grip[sel] = ph.grip(c, sel)
            ep, er = ph.end(c, sel)
            c.end_p[sel], c.end_r[sel] = ep, er
            if ph.servo:
                c.dur[sel] = ph.duration(c, sel) if ph.duration else ph.t_min
            else:
                dist = np.linalg.norm(ep - c.start_p[sel], axis=-1).max(axis=-1)
                ang = np.linalg.norm(G.rotvec_from_mat(er @ np.swapaxes(c.start_r[sel], -1, -2)), axis=-1).max(axis=-1)
                c.dur[sel] = np.maximum.reduce([dist / self._par(ph.speed, sel), ang / 1.2, np.full(len(sel), ph.t_min)])
            c.t[sel] = 0.0

    def targets(self):
        c, n = self.ctx, self.env.n
        s = c.t / np.maximum(c.dur, 1e-6)
        sig, dsig = G.min_jerk(s)
        p, r, dv = G.interp_pose(c.start_p, c.start_r, c.end_p, c.end_r, np.repeat(sig[:, None], 2, 1))
        rate = (dsig / np.maximum(c.dur, 1e-6))[:, None, None]
        twist = np.concatenate([(c.end_p - c.start_p) * rate, dv * rate], -1)
        servo = np.array([self.phases[min(k, len(self.phases) - 1)].servo for k in c.phase])
        if servo.any():
            ids = np.nonzero(servo & ~self.done)[0]
            for k in np.unique(c.phase[ids]):
                sel = ids[c.phase[ids] == k]
                ep, er = self.phases[k].end(c, sel)
                c.end_p[sel], c.end_r[sel] = ep, er
                p[sel], r[sel] = ep, er
                twist[sel] = 0.0
        return p, r, twist

    def step(self):
        env, c = self.env, self.ctx
        p, r, twist = self.targets()
        info = env.track(p, r, twist)
        active = ~self.done
        self.hit_env |= info["env_hit"] & active
        self.hit_arms |= info["arm_arm"] & active
        self.fail |= info["bad"]
        self.metrics_step(active)
        c.t += env.dt
        for k in range(len(self.phases)):
            sel = (c.phase == k) & active
            self.phase_t[sel, k] += env.dt
        settle = np.array([self._par(self.phases[min(k, len(self.phases) - 1)].settle, [0])[0] if isinstance(
            self.phases[min(k, len(self.phases) - 1)].settle, (int, float)) else np.nan for k in c.phase])
        named = np.isnan(settle)
        if named.any():
            for k in np.unique(c.phase[named]):
                sel = named & (c.phase == k)
                settle[sel] = c.p[self.phases[min(k, len(self.phases) - 1)].settle][sel]
        fin = active & (c.t >= c.dur + settle)
        ids = np.nonzero(fin)[0]
        for k in np.unique(c.phase[ids]):
            sel = ids[c.phase[ids] == k]
            if self.phases[k].on_exit:
                self.phases[k].on_exit(c, sel)
        c.phase[ids] += 1
        ended = ids[c.phase[ids] >= len(self.phases)]
        self.done[ended] = True
        if len(ended):
            self.metrics_end(ended)
        self._start(ids[c.phase[ids] < len(self.phases)])
        return info

    def run(self, max_s: float = 40.0):
        self.reset()
        steps = int(max_s / self.env.dt)
        for _ in range(steps):
            if self.done.all():
                break
            self.step()
        timeout = ~self.done
        if timeout.any():
            self.metrics_end(np.nonzero(timeout)[0])
        return self.results(timeout)

    # scenario-specific -----------------------------------------------------------
    def build(self) -> list:
        raise NotImplementedError

    def metrics_init(self):
        pass

    def metrics_step(self, active):
        pass

    def metrics_end(self, ids):
        pass

    def results(self, timeout) -> dict:
        raise NotImplementedError


def _grip_close(half_width, squeeze_key, who):
    """Gripper command: close the arm(s) selected by who(ctx, ids) -> bool (k,2) onto an object of this half width."""
    def f(c, ids):
        g = c.env.grip[ids].copy()
        sel = who(c, ids)
        g[sel] = (half_width - c.p[squeeze_key][ids])[:, None].repeat(2, 1)[sel]
        return g
    return f


def _grip_open(who):
    def f(c, ids):
        g = c.env.grip[ids].copy()
        g[who(c, ids)] = OPEN
        return g
    return f


# ═════════════════════════════════════════════════════════════════════════════
class Handover(Scenario):
    """One arm picks the bar, hands it over in the air, the other places it on the goal."""
    name = "handover"
    PARAMS = {
        "approach_h": (0.06, 0.03, 0.10),
        "grasp_dz": (0.020, 0.010, 0.030),     # tool centre above the bar centre when grasping
        "tilt": (0.35, 0.0, 0.6),              # tool tilt towards the middle about the finger axis [rad]
        "grasp_y": (0.065, 0.045, 0.085),      # grasp point from the bar centre along its axis
        "squeeze": (0.006, 0.002, 0.012),      # per-finger closing past the surface → grip force
        "lift_h": (0.10, 0.06, 0.16),
        "hand_x": (0.45, 0.38, 0.55),          # bar centre at the handover
        "hand_z": (1.00, 0.90, 1.10),
        "speed": (0.25, 0.12, 0.40),
        "settle": (0.35, 0.15, 0.60),
        "place_dz": (0.004, 0.000, 0.012),
    }

    def build(self):
        H = COOP["bar_half"]
        both_lead = lambda c, ids: np.stack([self.lead(ids)[0] == 0, self.lead(ids)[0] == 1], -1)
        both_recv = lambda c, ids: np.stack([self.lead(ids)[1] == 0, self.lead(ids)[1] == 1], -1)
        all_open = lambda c, ids: np.full((len(ids), 2), OPEN)
        k_ = lambda ids: np.arange(len(ids))

        def bar_grasp(c, ids, arm, p_bar, r_bar, which_side, dz):
            """Tool pose grasping the bar end on the side sign which_side (−1 right, +1 left)."""
            y_ax = r_bar[:, :, 1]
            sgn = np.sign(np.sum(y_ax * np.array([0, 1.0, 0]), -1)) * which_side
            pt = p_bar + y_ax * (sgn * c.p["grasp_y"][ids])[:, None] + UP * dz[:, None]
            _, rt = self.tool_now(ids)
            # tilt the tool about the finger axis towards the middle: the wrist moves out to the arm's own side,
            # so the two wrists never meet during the handover (measured: J6 covers touched without it)
            yh = y_ax * np.where(y_ax[:, 1:2] >= 0, 1.0, -1.0)
            t = c.p["tilt"][ids][:, None]
            z_t = np.cos(t) * np.array([0, 0, -1.0]) + np.sin(t) * (-which_side[:, None] * yh)
            fx = r_bar[:, :, 0]
            rr = G.nearer(rt[k_(ids), arm], G.frame_from_zy(z_t, fx), G.frame_from_zy(z_t, -fx))
            return pt, rr

        def approach(c, ids):
            g, _ = self.lead(ids)
            pb, rb = c.env.obj_pose("bar")
            pt, rr = bar_grasp(c, ids, g, pb[ids], rb[ids], self.side_sign(g), c.p["grasp_dz"][ids] + c.p["approach_h"][ids])
            p, r = self.hold(ids)
            p[k_(ids), g], r[k_(ids), g] = pt, rr
            return p, r

        def descend(c, ids):
            g, _ = self.lead(ids)
            p, r = self.hold(ids)
            p[k_(ids), g] -= UP * c.p["approach_h"][ids][:, None]
            return p, r

        def lead_offset(c, ids):
            g, _ = self.lead(ids)
            self.record_offset("lead", "bar", g, ids)

        def move_bar(c, ids, p_obj, r_obj, key, arm):
            tp, tr = self.carry_target(key, p_obj, r_obj, ids)
            p, r = self.hold(ids)
            p[k_(ids), arm], r[k_(ids), arm] = tp, tr
            return p, r

        def lift(c, ids):
            g, _ = self.lead(ids)
            pb, rb = c.env.obj_pose("bar")
            return move_bar(c, ids, pb[ids] + UP * c.p["lift_h"][ids][:, None], rb[ids], "lead", g)

        def handover_pose(c, ids):
            g, _ = self.lead(ids)
            pb, rb = c.env.obj_pose("bar")
            ph = np.stack([c.p["hand_x"][ids], np.zeros(len(ids)), c.p["hand_z"][ids]], -1)
            # bar axis along world y, keeping the side the giver holds on its own side
            yaw = np.where(np.sum(rb[ids][:, :, 1] * np.array([0, 1.0, 0]), -1) >= 0, 0.0, np.pi)
            rh = G.rot_z(yaw)
            return ph, rh

        def transfer(c, ids):
            g, rcv = self.lead(ids)
            ph, rh = handover_pose(c, ids)
            p, r = move_bar(c, ids, ph, rh, "lead", g)
            pt, rr = bar_grasp(c, ids, rcv, ph, rh, self.side_sign(rcv), c.p["grasp_dz"][ids] + c.p["approach_h"][ids])
            p[k_(ids), rcv], r[k_(ids), rcv] = pt, rr
            return p, r

        def recv_descend(c, ids):
            _, rcv = self.lead(ids)
            pb, rb = c.env.obj_pose("bar")
            pt, rr = bar_grasp(c, ids, rcv, pb[ids], rb[ids], self.side_sign(rcv), c.p["grasp_dz"][ids])
            p, r = self.hold(ids)
            p[k_(ids), rcv], r[k_(ids), rcv] = pt, rr
            return p, r

        def recv_offset(c, ids):
            _, rcv = self.lead(ids)
            self.record_offset("recv", "bar", rcv, ids)

        def retreat_and_carry(c, ids):
            g, rcv = self.lead(ids)
            p, r = self.hold(ids)
            p[k_(ids), g] += UP * 0.08
            gp, gr = c.env.goal_obj_pos[ids], c.env.goal_obj_rot[ids]
            tp, tr = self.carry_target("recv", gp + UP * 0.06, gr, ids)
            p[k_(ids), rcv], r[k_(ids), rcv] = tp, tr
            return p, r

        def place(c, ids):
            _, rcv = self.lead(ids)
            gp, gr = c.env.goal_obj_pos[ids], c.env.goal_obj_rot[ids]
            tp, tr = self.carry_target("recv", gp + UP * c.p["place_dz"][ids][:, None], gr, ids)
            p, r = self.hold(ids)
            p[k_(ids), rcv], r[k_(ids), rcv] = tp, tr
            return p, r

        def retreat(c, ids):
            p, r = self.hold(ids)
            _, rcv = self.lead(ids)
            p[k_(ids), rcv] += UP * 0.08
            return p, r

        return [
            Phase("approach", approach, grip=all_open, settle=0.1),
            Phase("descend", descend, speed=0.10, settle=0.15),
            Phase("grasp", lambda c, ids: self.hold(ids), grip=_grip_close(H[0], "squeeze", both_lead), settle="settle",
                  on_exit=lead_offset),
            Phase("lift", lift),
            Phase("transfer", transfer),
            Phase("receive", recv_descend, speed=0.08, settle=0.15),
            Phase("regrasp", lambda c, ids: self.hold(ids), grip=_grip_close(H[0], "squeeze", both_recv), settle="settle",
                  on_exit=recv_offset),
            Phase("release", lambda c, ids: self.hold(ids), grip=_grip_open(both_lead), settle="settle"),
            Phase("carry", retreat_and_carry),
            Phase("place", place, speed=0.08, settle=0.2),
            Phase("drop", lambda c, ids: self.hold(ids), grip=_grip_open(both_recv), settle="settle"),
            Phase("retreat", retreat),
        ]

    def metrics_init(self):
        n = self.env.n
        self.min_bar_z_air = np.full(n, np.inf)

    def metrics_step(self, active):
        pb, _ = self.env.obj_pose("bar", noisy=False)
        c = self.ctx
        names = [ph.name for ph in self.phases]
        air = active & (c.phase >= names.index("transfer")) & (c.phase <= names.index("carry"))
        self.min_bar_z_air[air] = np.minimum(self.min_bar_z_air[air], pb[air, 2])

    def metrics_end(self, ids):
        pass

    def results(self, timeout):
        env = self.env
        pb, rb = env.obj_pose("bar", noisy=False)
        zt = env.spec.station["table"]["height"] + COOP["bar_half"][2]
        e_xy = np.linalg.norm(pb[:, :2] - env.goal_obj_pos[:, :2], axis=-1)
        # the bar is symmetric under a half turn about z
        dyaw = np.abs(np.angle(np.exp(2j * (G.yaw_of(rb) - G.yaw_of(env.goal_obj_rot))))) / 2
        resting = np.abs(pb[:, 2] - zt) < 0.004
        dropped = self.min_bar_z_air < zt + 0.02
        ok = (e_xy < 0.01) & (dyaw < np.radians(5)) & resting & ~dropped & ~self.hit_env & ~self.hit_arms & ~self.fail & ~timeout
        return {"success": ok, "pos_err": e_xy, "yaw_err": dyaw, "dropped": dropped, "hit_env": self.hit_env,
                "hit_arms": self.hit_arms, "timeout": timeout, "time": self.phase_t.sum(1)}


# ═════════════════════════════════════════════════════════════════════════════
class Carry(Scenario):
    """Both arms grasp the tray's handles, lift it level, move and turn it, put it down on the goal."""
    name = "carry"
    PARAMS = {
        "approach_h": (0.06, 0.03, 0.10),
        "grasp_dz": (0.003, -0.006, 0.012),    # tool centre above the handle centre
        "squeeze": (0.006, 0.002, 0.012),
        "lift_h": (0.10, 0.05, 0.16),
        "speed": (0.15, 0.08, 0.30),
        "settle": (0.35, 0.15, 0.60),
        "place_dz": (0.003, 0.000, 0.010),
    }

    def build(self):
        hy, hh, tz = COOP["handle_y"], COOP["handle_half"], COOP["tray_half"][2]
        both = lambda c, ids: np.ones((len(ids), 2), dtype=bool)
        all_open = lambda c, ids: np.full((len(ids), 2), OPEN)

        def handle_poses(c, ids, p_tray, r_tray, dz):
            """Tool poses on both handles: right arm (index 0) takes the handle towards −y."""
            y_ax = r_tray[:, :, 1]
            sgn = np.sign(np.sum(y_ax * np.array([0, 1.0, 0]), -1))
            _, rt = self.tool_now(ids)
            p, r = np.zeros((len(ids), 2, 3)), np.zeros((len(ids), 2, 3, 3))
            for arm, side in ((0, -1.0), (1, 1.0)):
                p[:, arm] = (p_tray + y_ax * (side * sgn * hy)[:, None] + r_tray[:, :, 2] * (tz + hh[2])
                             + UP * dz[:, None])
                r[:, arm] = G.tool_down(r_tray[:, :, 0], rt[:, arm])
            return p, r

        def approach(c, ids):
            pt, rt = c.env.obj_pose("tray")
            return handle_poses(c, ids, pt[ids], rt[ids], c.p["grasp_dz"][ids] + c.p["approach_h"][ids])

        def descend(c, ids):
            p, r = self.hold(ids)
            return p - UP * c.p["approach_h"][ids][:, None, None], r

        def offsets(c, ids):
            for arm in (0, 1):
                self.record_offset(f"arm{arm}", "tray", np.full(len(ids), arm), ids)

        def both_carry(c, ids, p_obj, r_obj):
            p, r = np.zeros((len(ids), 2, 3)), np.zeros((len(ids), 2, 3, 3))
            for arm in (0, 1):
                p[:, arm], r[:, arm] = self.carry_target(f"arm{arm}", p_obj, r_obj, ids)
            return p, r

        def lift(c, ids):
            pt, rt = c.env.obj_pose("tray")
            # level the tray while lifting: keep only its yaw
            return both_carry(c, ids, pt[ids] + UP * c.p["lift_h"][ids][:, None], G.rot_z(G.yaw_of(rt[ids])))

        def move(c, ids):
            gp, gr = c.env.goal_obj_pos[ids], c.env.goal_obj_rot[ids]
            return both_carry(c, ids, gp + UP * c.p["lift_h"][ids][:, None], gr)

        def lower(c, ids):
            gp, gr = c.env.goal_obj_pos[ids], c.env.goal_obj_rot[ids]
            return both_carry(c, ids, gp + UP * c.p["place_dz"][ids][:, None], gr)

        def retreat(c, ids):
            p, r = self.hold(ids)
            return p + UP * 0.08, r

        return [
            Phase("approach", approach, grip=all_open, settle=0.1),
            Phase("descend", descend, speed=0.10, settle=0.15),
            Phase("grasp", lambda c, ids: self.hold(ids), grip=_grip_close(hh[0], "squeeze", both), settle="settle",
                  on_exit=offsets),
            Phase("lift", lift),
            Phase("move", move),
            Phase("lower", lower, speed=0.06, settle=0.2),
            Phase("release", lambda c, ids: self.hold(ids), grip=_grip_open(both), settle="settle"),
            Phase("retreat", retreat),
        ]

    def metrics_init(self):
        n = self.env.n
        self.max_tilt = np.zeros(n)
        self.min_z_air = np.full(n, np.inf)

    def metrics_step(self, active):
        pt, rt = self.env.obj_pose("tray", noisy=False)
        names = [ph.name for ph in self.phases]
        c = self.ctx
        air = active & (c.phase >= names.index("lift")) & (c.phase < names.index("lower"))
        self.max_tilt[air] = np.maximum(self.max_tilt[air], G.tilt_angle(rt[air]))
        self.min_z_air[air] = np.minimum(self.min_z_air[air], pt[air, 2])

    def results(self, timeout):
        env = self.env
        pt, rt = env.obj_pose("tray", noisy=False)
        zt = env.spec.station["table"]["height"] + COOP["tray_half"][2]
        e_xy = np.linalg.norm(pt[:, :2] - env.goal_obj_pos[:, :2], axis=-1)
        dyaw = np.abs(np.angle(np.exp(1j * (G.yaw_of(rt) - G.yaw_of(env.goal_obj_rot)))))
        resting = np.abs(pt[:, 2] - zt) < 0.004
        ok = ((e_xy < 0.01) & (dyaw < np.radians(3)) & (self.max_tilt < np.radians(5)) & resting
              & ~self.hit_env & ~self.hit_arms & ~self.fail & ~timeout)
        return {"success": ok, "pos_err": e_xy, "yaw_err": dyaw, "max_tilt": self.max_tilt, "hit_env": self.hit_env,
                "hit_arms": self.hit_arms, "timeout": timeout, "time": self.phase_t.sum(1)}


# ═════════════════════════════════════════════════════════════════════════════
class Insert(Scenario):
    """One arm holds the block with the hole in the air, the other inserts the peg (1.5 mm clearance a side)."""
    name = "insert"
    PARAMS = {
        "approach_h": (0.06, 0.03, 0.10),
        "sleeve_dz": (0.014, 0.004, 0.022),    # tool centre above the block centre (away from the entrance)
        "peg_dz": (0.017, 0.012, 0.032),       # tool centre below the peg top (smaller: the peg sticks out further)
        "squeeze": (0.006, 0.002, 0.012),
        "lift_h": (0.10, 0.06, 0.16),
        "present_x": (0.46, 0.40, 0.55),
        "present_y": (0.05, 0.00, 0.10),       # block centre towards the holder's side
        "present_z": (1.00, 0.92, 1.10),
        "standoff": (0.04, 0.02, 0.06),
        "gap": (0.006, 0.002, 0.012),          # stop before the entrance for the final alignment
        "align_t": (0.8, 0.3, 1.5),            # s of visual servoing before inserting
        "depth": (0.026, 0.020, 0.035),
        "insert_v": (0.02, 0.008, 0.04),       # m/s
        "release_gap": (0.006, 0.003, 0.012),  # the inserter opens only this far past the peg when letting go
        "speed": (0.25, 0.12, 0.40),
        "settle": (0.35, 0.15, 0.60),
    }

    def build(self):
        hh, r_peg, ph = COOP["sleeve_half_h"], COOP["peg_r"], COOP["peg_half_l"]
        all_open = lambda c, ids: np.full((len(ids), 2), OPEN)
        holder = lambda c, ids: np.stack([self.lead(ids)[0] == 0, self.lead(ids)[0] == 1], -1)
        inserter = lambda c, ids: np.stack([self.lead(ids)[1] == 0, self.lead(ids)[1] == 1], -1)
        k_ = lambda ids: np.arange(len(ids))

        def approach(c, ids, dz_extra=None):
            h, i = self.lead(ids)
            dz = c.p["approach_h"][ids] if dz_extra is None else dz_extra
            ps, rs = c.env.obj_pose("sleeve")
            pp, rp = c.env.obj_pose("peg")
            _, rt = self.tool_now(ids)
            p, r = self.hold(ids)
            p[k_(ids), h] = ps[ids] + rs[ids][:, :, 2] * 0.0 + UP * (c.p["sleeve_dz"][ids] + dz)[:, None]
            r[k_(ids), h] = G.tool_down(rs[ids][:, :, 0], rt[k_(ids), h])
            top = pp[ids] + UP * ph
            p[k_(ids), i] = top - UP * (c.p["peg_dz"][ids] - dz)[:, None]
            r[k_(ids), i] = G.tool_down(np.tile(np.array([1.0, 0, 0]), (len(ids), 1)), rt[k_(ids), i])
            return p, r

        def descend(c, ids):
            p, r = self.hold(ids)
            return p - UP * c.p["approach_h"][ids][:, None, None], r

        def offsets(c, ids):
            h, i = self.lead(ids)
            self.record_offset("sleeve", "sleeve", h, ids)
            self.record_offset("peg", "peg", i, ids)

        def lift(c, ids):
            p, r = self.hold(ids)
            return p + UP * c.p["lift_h"][ids][:, None, None], r

        def hole_frame(c, ids, measured=True):
            """Presented block: centre and insertion direction u (from the inserter towards the holder)."""
            h, _ = self.lead(ids)
            sgn = self.side_sign(h)
            if measured:
                ps, rs = c.env.obj_pose("sleeve")
                centre, axis = ps[ids], rs[ids][:, :, 2]
                u = -axis * np.sign(np.sum(-axis * np.stack([np.zeros(len(ids)), sgn, np.zeros(len(ids))], -1), -1))[:, None]
                # u must point towards the holder (+sgn·y)
                u = np.where((np.sum(u * np.stack([np.zeros(len(ids)), sgn, np.zeros(len(ids))], -1), -1) < 0)[:, None], -u, u)
                return centre, u
            centre = np.stack([c.p["present_x"][ids], sgn * c.p["present_y"][ids], c.p["present_z"][ids]], -1)
            u = np.stack([np.zeros(len(ids)), sgn, np.zeros(len(ids))], -1)
            return centre, u

        def peg_target(c, ids, tip_along):
            """Peg pose with its tip at entrance + tip_along·u, axis along u; returns the inserter's tool target."""
            _, i = self.lead(ids)
            centre, u = hole_frame(c, ids, measured=True)
            entrance = centre - u * hh
            tip = entrance + u * tip_along[:, None]
            z_p = -u                                         # the peg's +z points back towards its top
            pp, rp = c.env.obj_pose("peg")
            r_peg = G.frame_from_zy(z_p, rp[ids][:, :, 1])
            p_peg = tip + z_p * ph
            # visual servoing: map the peg error onto the tool with the *current* measured grasp
            pt, rt = c.env.tcp()
            gi_p, gi_r = G.inverse(pp[ids], rp[ids])
            off = G.compose(gi_p, gi_r, pt[ids, i], rt[ids, i])
            return G.compose(p_peg, r_peg, off[0], off[1])

        def present(c, ids):
            h, i = self.lead(ids)
            sgn = self.side_sign(h)
            centre, u = hole_frame(c, ids, measured=False)
            # block axis (its +z) pointing to the holder, so the open end faces the inserter
            ps, rs = c.env.obj_pose("sleeve")
            r_blk = G.frame_from_zy(u, np.tile(UP, (len(ids), 1)))
            p, r = self.hold(ids)
            p[k_(ids), h], r[k_(ids), h] = self.carry_target("sleeve", centre, r_blk, ids)
            # inserter: peg in front of the planned entrance, axis along u
            entrance = centre - u * hh
            tip = entrance - u * c.p["standoff"][ids][:, None]
            z_p = -u
            pp, rp = c.env.obj_pose("peg")
            r_peg = G.frame_from_zy(z_p, rp[ids][:, :, 1])
            p[k_(ids), i], r[k_(ids), i] = self.carry_target("peg", tip + z_p * ph, r_peg, ids)
            return p, r

        def align(c, ids):
            _, i = self.lead(ids)
            tp, tr = peg_target(c, ids, -c.p["gap"][ids])
            p, r = self.hold(ids)
            p[k_(ids), i], r[k_(ids), i] = tp, tr
            return p, r

        def insert(c, ids):
            _, i = self.lead(ids)
            prog = np.clip(c.t[ids] * c.p["insert_v"][ids], 0, None) - c.p["gap"][ids]
            tp, tr = peg_target(c, ids, np.minimum(prog, c.p["depth"][ids]))
            p, r = self.hold(ids)
            p[k_(ids), i], r[k_(ids), i] = tp, tr
            return p, r

        def retreat(c, ids):
            h, i = self.lead(ids)
            p, r = self.hold(ids)
            centre, u = hole_frame(c, ids, measured=False)
            p[k_(ids), i] -= u * 0.08
            return p, r

        return [
            Phase("approach", approach, grip=all_open, settle=0.1),
            Phase("descend", descend, speed=0.10, settle=0.15),
            Phase("grasp", lambda c, ids: self.hold(ids), grip=lambda c, ids: np.where(
                holder(c, ids), COOP["hole_half"] + COOP["wall"] - c.p["squeeze"][ids][:, None],
                r_peg - c.p["squeeze"][ids][:, None]), settle="settle", on_exit=offsets),
            Phase("lift", lift),
            Phase("present", present),
            Phase("align", align, servo=True, duration=lambda c, ids: c.p["align_t"][ids]),
            Phase("insert", insert, servo=True,
                  duration=lambda c, ids: (c.p["depth"][ids] + c.p["gap"][ids]) / c.p["insert_v"][ids] + 0.3),
            Phase("release", lambda c, ids: self.hold(ids), grip=lambda c, ids: np.where(
                inserter(c, ids), r_peg + c.p["release_gap"][ids][:, None], c.env.grip[ids]), settle="settle"),
            Phase("retreat", retreat, speed=0.10, settle=0.3),
        ]

    def results(self, timeout):
        env = self.env
        ps, rs = env.obj_pose("sleeve", noisy=False)
        pp, rp = env.obj_pose("peg", noisy=False)
        axis = rs[:, :, 2]
        # peg tip = the end of the peg that is inside / nearest the block
        ends = np.stack([pp + rp[:, :, 2] * COOP["peg_half_l"], pp - rp[:, :, 2] * COOP["peg_half_l"]], 1)
        d = ends - ps[:, None, :]
        along = np.sum(d * axis[:, None, :], -1)
        radial = np.linalg.norm(d - along[..., None] * axis[:, None, :], axis=-1)
        k = np.argmin(np.abs(along), axis=1)
        a_tip, r_tip = along[np.arange(env.n), k], radial[np.arange(env.n), k]
        depth = a_tip + COOP["sleeve_half_h"]              # distance of the tip past the entrance (axis → holder)
        held = np.linalg.norm(ps[:, :2] - self.ctx.end_p[np.arange(env.n), self.env.role][:, :2], axis=-1) < 0.05
        ok = (depth > 0.018) & (r_tip < COOP["hole_half"]) & held & ~self.hit_env & ~self.hit_arms & ~self.fail & ~timeout
        return {"success": ok, "depth": depth, "radial": r_tip, "hit_env": self.hit_env, "hit_arms": self.hit_arms,
                "timeout": timeout, "time": self.phase_t.sum(1)}


SCENARIOS = {"handover": Handover, "carry": Carry, "insert": Insert}
