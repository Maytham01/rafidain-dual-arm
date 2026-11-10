"""Single source of truth loader.

Everything in the project (CAD, mass properties, MuJoCo model, controllers,
learning environment, firmware tables) reads the robot through this module, so
a dimension is changed in exactly one place: ``spec/robot.yaml``.
"""
from __future__ import annotations

import functools
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_DIR = ROOT / "spec"
ASSETS = ROOT / "assets"

SIDES = ("r", "l")          # right arm is nominal, left arm is its mirror image
SIDE_SIGN = {"r": -1.0, "l": 1.0}   # sign of the world-y coordinate of the shoulder
SIDE_NAME = {"r": "furat", "l": "dijla"}   # الفرات (right) · دجلة (left)


# ─────────────────────────────────────────────────────────────────────────────
#  Actuators
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Actuator:
    name: str
    gear_ratio: float
    torque_rated: float
    torque_peak: float
    speed_rated: float
    speed_noload: float
    current_rated: float
    current_peak: float
    pole_pairs: int
    phase_resistance: float
    phase_inductance: float
    mass: float
    diameter: float
    height: float
    encoder_bits: int
    rotor_inertia: float
    friction_coulomb: float
    damping_viscous: float
    mit: dict
    iface: dict
    bus_voltage: float
    torque_constant: float | None = None

    # reflected rotor inertia seen at the joint
    @property
    def armature(self) -> float:
        return self.rotor_inertia * self.gear_ratio**2

    # ── DC-equivalent of the field-oriented drive ───────────────────────────
    # Seen from the DC bus, an FOC drive behaves like a brushed DC motor
    #         V = R·i + K·ω ,   τ = K·i ,   |V| ≤ V_eq = (√3/2)·V_bus   (linear SVPWM range)
    # which is exactly what MuJoCo's <dcmotor> integrates.  K and R are identified
    # from the two operating points every datasheet gives at the bus voltage:
    #         no-load speed            →  K = V_eq / ω_0
    #         rated torque @ rated speed →  R = K·(V_eq − K·ω_r) / τ_r
    # For the two 43-series actuators the line through those two points
    # extrapolates to a stall torque within 8 % of the published *peak* torque
    # (DM-J4340: 28.6 vs 27 N·m, DM-J4310: 7.5 vs 7.0 N·m), i.e. the datasheets
    # are self-consistent with this model.  For the DM-J8009P the line reaches
    # 53 N·m, so there the 40 N·m peak-current limit is the binding one (it is
    # applied as the actuator force range).  A resistance-only model
    # (R = 1.5·R_phase) over-estimates the torque available at speed by a
    # factor of 2–3 and is NOT used.
    @property
    def v_eq(self) -> float:
        return math.sqrt(3.0) / 2.0 * self.bus_voltage

    @property
    def k_motor(self) -> float:
        """Back-EMF / torque constant of the DC-equivalent, at the output [V·s/rad = N·m/A]."""
        return self.v_eq / self.speed_noload

    @property
    def r_eq(self) -> float:
        """Effective resistance of the DC-equivalent [Ω] (fit through the rated point)."""
        k = self.k_motor
        return k * (self.v_eq - k * self.speed_rated) / self.torque_rated

    def torque_available(self, speed: float) -> float:
        """Voltage- and current-limited torque in the motoring quadrant at |speed|."""
        t_v = self.k_motor * (self.v_eq - self.k_motor * abs(speed)) / self.r_eq
        return float(np.clip(t_v, 0.0, self.torque_peak))

    @property
    def speed_at_peak(self) -> float:
        """Highest speed at which the full peak torque is still available [rad/s]."""
        return max(0.0, (self.v_eq - self.torque_peak * self.r_eq / self.k_motor) / self.k_motor)

    @property
    def copper_loss_rated(self) -> float:
        """True I²R loss when holding the rated torque [W] (phase resistance and datasheet K_t)."""
        kt = float(self.torque_constant) if self.torque_constant else self.k_motor
        iq = self.torque_rated / kt
        return 1.5 * self.phase_resistance * iq * iq

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter


# ─────────────────────────────────────────────────────────────────────────────
#  Joints
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Joint:
    index: int
    name: str
    label: str
    at: str                 # S, E or W
    axis: str               # 'y' or 'z' in the arm base frame at the zero pose
    actuator: Actuator
    lo: float
    hi: float
    vel_cmd: float
    kp: float
    kd: float

    @property
    def axis_vec(self) -> np.ndarray:
        return {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[self.axis]

    @property
    def kd_drive(self) -> float:
        """Part of the damping realised inside the drive (MIT Kd is capped by the protocol)."""
        return min(self.kd, self.actuator.mit["kd_max"])

    @property
    def kd_host(self) -> float:
        """Remainder, injected by the host through the torque feed-forward term."""
        return self.kd - self.kd_drive


# ─────────────────────────────────────────────────────────────────────────────
#  Whole robot
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RobotSpec:
    raw: dict
    actuators: dict
    joints: tuple

    # shortcuts ---------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def version(self) -> str:
        return self.raw["version"]

    @property
    def kin(self) -> dict:
        return self.raw["kinematics"]

    @property
    def layout(self) -> dict:
        return self.raw["layout_mm"]

    @property
    def gripper(self) -> dict:
        return self.raw["gripper"]

    @property
    def station(self) -> dict:
        return self.raw["station"]

    @property
    def materials(self) -> dict:
        return self.raw["materials"]

    @property
    def lumped(self) -> dict:
        return self.raw["lumped_mass"]

    @property
    def dt(self) -> float:
        return float(self.raw["timing"]["physics_dt"])

    @property
    def decimation(self) -> int:
        return int(self.raw["timing"]["decimation"])

    @property
    def gripper_actuator(self) -> Actuator:
        return self.actuators[self.gripper["actuator"]]

    @property
    def home(self) -> np.ndarray:
        return np.deg2rad(np.asarray(self.raw["home_deg"], dtype=float))

    @property
    def nj(self) -> int:
        return len(self.joints)

    def density(self, material: str) -> float:
        return float(self.materials[material]["density"])

    # points of the kinematic skeleton in the arm base frame (zero pose) -------
    @property
    def p_s(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.kin["d_bs"]])

    @property
    def p_e(self) -> np.ndarray:
        return self.p_s + np.array([0.0, 0.0, self.kin["l_se"]])

    @property
    def p_w(self) -> np.ndarray:
        return self.p_e + np.array([0.0, 0.0, self.kin["l_ew"]])

    @property
    def l_wt(self) -> float:
        """Wrist centre → TCP."""
        return self.kin["l_wf"] + self.kin["l_ft"]

    @property
    def reach(self) -> float:
        """Shoulder centre → TCP with the arm stretched."""
        return self.kin["l_se"] + self.kin["l_ew"] + self.l_wt

    # arrays over the 7 joints -------------------------------------------------
    def arr(self, attr: str) -> np.ndarray:
        return np.array([getattr(j, attr) for j in self.joints], dtype=float)

    def act_arr(self, attr: str) -> np.ndarray:
        return np.array([getattr(j.actuator, attr) for j in self.joints], dtype=float)

    # mounting of each arm on the torso ---------------------------------------
    def mount(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the arm base frame B in the world: (position of the mount face, 3×3 rotation).

        z_B is the J1 axis.  For the right arm it points laterally outward (−y),
        rotated forward by ``mount_yaw`` and upward by ``mount_pitch``.  The left
        arm is the mirror image through the sagittal (x–z) plane.
        """
        st = self.station
        a = math.radians(st["mount_yaw_deg"])
        b = math.radians(st["mount_pitch_deg"])
        r0 = _rot_x(math.pi / 2)                       # z_B → −y, y_B → +z, x_B → +x
        r1 = _rot_z(a) @ r0                            # swing the axis forward
        fwd = _rot_z(a) @ np.array([1.0, 0.0, 0.0])    # horizontal axis ⟂ to the outward direction
        rot_r = _rot_axis(fwd, -b) @ r1                # lift the axis
        s_r = np.array([st["shoulder_x"], -0.5 * st["shoulder_width"], st["shoulder_height"]])
        pos_r = s_r - self.kin["d_bs"] * rot_r[:, 2]
        if side == "r":
            return pos_r, rot_r
        m = np.diag([1.0, -1.0, 1.0])
        return m @ pos_r, m @ rot_r @ m

    def shoulder_world(self, side: str) -> np.ndarray:
        st = self.station
        return np.array([st["shoulder_x"], SIDE_SIGN[side] * 0.5 * st["shoulder_width"], st["shoulder_height"]])


# ─────────────────────────────────────────────────────────────────────────────
def _rot_x(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_z(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _rot_axis(axis: np.ndarray, t: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def mat2quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix → unit quaternion (w, x, y, z)."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


@functools.lru_cache(maxsize=4)
def load(spec_dir: str | None = None) -> RobotSpec:
    d = pathlib.Path(spec_dir) if spec_dir else SPEC_DIR
    acts_raw: dict[str, Any] = yaml.safe_load((d / "actuators.yaml").read_text(encoding="utf-8"))
    robot_raw: dict[str, Any] = yaml.safe_load((d / "robot.yaml").read_text(encoding="utf-8"))
    bus = float(acts_raw["bus_voltage"])
    fields = set(Actuator.__dataclass_fields__)
    actuators = {}
    for name, a in acts_raw["actuators"].items():
        kw = {k: v for k, v in a.items() if k in fields}
        actuators[name] = Actuator(name=name, bus_voltage=bus, **kw)
    joints = []
    for i, j in enumerate(robot_raw["joints"]):
        lo, hi = (math.radians(v) for v in j["range_deg"])
        joints.append(Joint(index=i, name=j["name"], label=j["label"], at=j["at"], axis=j["axis"],
                            actuator=actuators[j["actuator"]], lo=lo, hi=hi,
                            vel_cmd=float(j["vel_cmd"]), kp=float(j["kp"]), kd=float(j["kd"])))
    return RobotSpec(raw=robot_raw, actuators=actuators, joints=tuple(joints))
