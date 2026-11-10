"""Address book of the compiled model: where each arm lives in qpos / qvel / ctrl / sensordata."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..spec import SIDES, RobotSpec

NJ = 7


@dataclass
class ArmIndex:
    side: str
    qadr: np.ndarray        # (7,) addresses in qpos
    dadr: np.ndarray        # (7,) addresses in qvel
    c_pos: np.ndarray       # (7,) ctrl addresses of the position set-points
    c_vel: np.ndarray       # (7,) ctrl addresses of the velocity set-points
    c_ff: np.ndarray        # (7,) ctrl addresses of the torque feed-forward
    c_grip: int             # ctrl address of the gripper opening command
    act: np.ndarray         # (7,) actuator ids
    q_finger: np.ndarray    # (2,) qpos addresses of the jaws
    tcp: int                # site id of the tool centre point
    base: int               # body id of the arm base
    bodies: np.ndarray      # body ids link1 … link7
    s_tau: np.ndarray       # (7,) sensordata addresses of the joint torques
    s_hit: int              # sensordata address of the "arm touches something" flag
    target: int             # mocap id of the target marker (−1 if absent)


class RobotIndex:
    def __init__(self, model: mujoco.MjModel, spec: RobotSpec, prefix: str = ""):
        self.model = model
        self.arms: dict[str, ArmIndex] = {}
        for side in SIDES:
            n = f"{prefix}{side}_"
            jids = [model.joint(f"{n}{j.name}").id for j in spec.joints]
            aids = np.array([model.actuator(f"{n}{j.name}").id for j in spec.joints])
            cadr = model.actuator_ctrladr[aids]
            assert np.all(model.actuator_ctrlnum[aids] == 3), "arm drives must expose pos / vel / ff inputs"
            fj = [model.joint(f"{n}{f}").id for f in ("finger_a", "finger_b")]
            bodies = np.array([model.body(f"{n}link{k}").id for k in range(1, 8)])
            tgt_name = f"{prefix}{side}_target"
            try:
                target = int(model.body_mocapid[model.body(tgt_name).id])
            except KeyError:
                target = -1
            self.arms[side] = ArmIndex(
                side=side,
                qadr=model.jnt_qposadr[jids].copy(), dadr=model.jnt_dofadr[jids].copy(),
                c_pos=cadr.copy(), c_vel=cadr + 1, c_ff=cadr + 2,
                c_grip=int(model.actuator_ctrladr[model.actuator(f"{n}grip").id]), act=aids,
                q_finger=model.jnt_qposadr[fj].copy(), tcp=model.site(f"{n}tcp").id, base=model.body(f"{n}base").id,
                bodies=bodies,
                s_tau=np.array([model.sensor_adr[model.sensor(f"{n}{j.name}_tau").id] for j in spec.joints]),
                s_hit=int(model.sensor_adr[model.sensor(f"{n}hit").id]), target=target)
        a = [self.arms[s] for s in SIDES]
        cat = lambda f: np.concatenate([getattr(x, f) for x in a])
        self.qadr, self.dadr = cat("qadr"), cat("dadr")                  # (14,) right then left
        self.c_pos, self.c_vel, self.c_ff = cat("c_pos"), cat("c_vel"), cat("c_ff")
        self.c_grip = np.array([x.c_grip for x in a])
        self.q_finger = cat("q_finger")
        self.s_tau = cat("s_tau")
        self.s_hit = np.array([x.s_hit for x in a])
        self.tcp = np.array([x.tcp for x in a])
        self.lo = np.tile(spec.arr("lo"), 2)
        self.hi = np.tile(spec.arr("hi"), 2)

    def __getitem__(self, side: str) -> ArmIndex:
        return self.arms[side]
