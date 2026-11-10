"""spec + CAD mass properties → MuJoCo model (MJCF).

Three flavours are generated from the same code path, with identical bodies,
joints, inertias, actuators and sensors (so ``qpos``/``ctrl`` are interchangeable):

    sim   primitives only — small and fast, this is what the learner steps
    vis   CAD meshes + PBR materials — hero renders, viewer, videos
    farm  N stations in a grid with coarse meshes — to *watch* the batch learn

Actuation.  Every arm joint is a MuJoCo ``dcmotor`` in the ``pos vel ff``
signature, i.e. exactly the MIT impedance mode of the real drive

        τ = kp (q_des − q) + kd (q̇_des − q̇) + τ_ff

followed by the motor's electrical model, so the commanded torque is limited
by the drive current (peak torque) *and* by the bus voltage (back-EMF →
torque–speed envelope).  See ``spec.Actuator`` for the DC-equivalent mapping.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .. import spec as specmod
from ..spec import SIDES, RobotSpec, mat2quat

MIRROR = np.diag([1.0, -1.0, 1.0])

# ── objects of the cooperation scenarios (metres, kilograms) ─────────────────
COOP_TASKS = ("handover", "carry", "insert")
COOP = dict(
    bar_half=(0.015, 0.10, 0.015), bar_mass=0.20,                      # handover: 30×200×30 mm bar
    tray_half=(0.07, 0.21, 0.006), tray_mass=0.55,                     # carry: 140×420 mm tray with two handles
    handle_half=(0.015, 0.015, 0.03), handle_mass=0.08, handle_y=0.18,
    hole_half=0.011, wall=0.014, sleeve_half_h=0.025, sleeve_mass=0.15,  # insert: 22 mm square hole, 50 mm block
    peg_r=0.0095, peg_half_l=0.045, peg_mass=0.05,                     # Ø19 mm peg, 90 mm long → 1.5 mm clearance a side
)

# PBR materials: rgba, metallic, roughness, emission
MATERIALS = {
    "shell": ((0.93, 0.93, 0.91, 1), 0.0, 0.42, 0.0),
    "alu": ((0.17, 0.18, 0.20, 1), 1.0, 0.45, 0.0),
    "alu6": ((0.62, 0.64, 0.67, 1), 1.0, 0.35, 0.0),
    "carbon": ((0.045, 0.045, 0.05, 1), 0.0, 0.22, 0.0),
    "steel": ((0.74, 0.75, 0.77, 1), 1.0, 0.28, 0.0),
    "dark": ((0.08, 0.08, 0.09, 1), 0.0, 0.55, 0.0),
    "pad": ((0.10, 0.10, 0.11, 1), 0.0, 0.9, 0.0),
    "lens": ((0.02, 0.03, 0.05, 1), 0.0, 0.05, 0.0),
    "motor": ((0.80, 0.24, 0.16, 1), 1.0, 0.40, 0.0),
    "pcb": ((0.05, 0.42, 0.22, 1), 0.0, 0.5, 0.0),
    "accent_r": ((0.02, 0.72, 0.52, 1), 1.0, 0.30, 0.35),   # الفرات — emerald
    "accent_l": ((0.05, 0.42, 0.98, 1), 1.0, 0.30, 0.35),   # دجلة  — blue
    "paint": ((0.90, 0.91, 0.92, 1), 0.0, 0.5, 0.0),
    "frame": ((0.13, 0.14, 0.16, 1), 1.0, 0.5, 0.0),
    "tabletop": ((0.80, 0.77, 0.71, 1), 0.0, 0.65, 0.0),
    "mat": ((0.16, 0.19, 0.22, 1), 0.0, 0.85, 0.0),
    "object": ((0.95, 0.55, 0.10, 1), 0.0, 0.5, 0.0),
    "target_r": ((0.02, 0.85, 0.60, 0.55), 0.0, 0.3, 0.6),
    "target_l": ((0.10, 0.50, 1.00, 0.55), 0.0, 0.3, 0.6),
}
XRAY_ALPHA = 0.16
SEE_THROUGH = ("shell", "alu", "alu6", "carbon", "dark", "accent_r", "accent_l", "paint", "frame")


def _f(v) -> str:
    """Compact number / vector formatting for XML attributes."""
    if isinstance(v, (float, int, np.floating, np.integer)):
        return f"{float(v):.6g}"
    return " ".join(f"{float(x):.6g}" for x in np.asarray(v, dtype=float).ravel())


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """xyaxes of a MuJoCo camera at pos looking at target (cameras look down their −z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    return np.concatenate([right, np.cross(right, f)])


@dataclass
class ModelOptions:
    visual: str = "none"        # none | hi | lo
    task: str = "reach"         # reach | lift
    copies: int = 1
    spacing: tuple = (2.0, 2.2)
    xray: bool = False
    floor: bool = True


class Builder:
    def __init__(self, spec: RobotSpec, mp: dict, opt: ModelOptions):
        self.s, self.mp, self.o = spec, mp, opt
        self.g = mp["gripper"]
        lay = spec.layout
        self.cover = (lay["cup_clear"] + lay["cup_wall"]) / 1000.0
        self.root = ET.Element("mujoco", model=f"{spec.name} {spec.version} [{opt.visual}/{opt.task}]")
        self._names_excl: list[tuple[str, str]] = []

    # ── top level ────────────────────────────────────────────────────────────
    def build(self) -> str:
        s, o = self.s, self.o
        ET.SubElement(self.root, "compiler", angle="radian", meshdir="meshes", autolimits="true")
        opt = ET.SubElement(self.root, "option", timestep=_f(s.dt), integrator="implicitfast")
        if o.task in ("lift",) + COOP_TASKS:
            opt.set("cone", "elliptic")
            opt.set("impratio", "8")
        self._visual()
        self._defaults()
        self._assets()
        self.wb = ET.SubElement(self.root, "worldbody")
        self.contact = ET.SubElement(self.root, "contact")
        self.tendon = ET.SubElement(self.root, "tendon")
        self.equality = ET.SubElement(self.root, "equality")
        self.actuator = ET.SubElement(self.root, "actuator")
        self.sensor = ET.SubElement(self.root, "sensor")
        self._world()
        n = o.copies
        cols = int(math.ceil(math.sqrt(n)))
        for k in range(n):
            pre = "" if n == 1 else f"e{k}_"
            off = np.zeros(3)
            if n > 1:
                r, c = divmod(k, cols)
                rows = int(math.ceil(n / cols))
                off = np.array([(r - (rows - 1) / 2) * o.spacing[0], (c - (cols - 1) / 2) * o.spacing[1], 0.0])
            self._station(pre, off)
        if n == 1:
            self._keyframes()
        ET.indent(self.root, space=" ")
        return ET.tostring(self.root, encoding="unicode")

    def _visual(self):
        v = ET.SubElement(self.root, "visual")
        ET.SubElement(v, "global", offwidth="2560", offheight="1440", azimuth="140", elevation="-22")
        ET.SubElement(v, "quality", shadowsize="8192", offsamples="8")
        ET.SubElement(v, "headlight", ambient="0.32 0.33 0.35", diffuse="0.42 0.42 0.42", specular="0.1 0.1 0.1")
        ET.SubElement(v, "map", znear="0.01", zfar="60", haze="0.35")
        ET.SubElement(v, "rgba", haze="0.86 0.89 0.93 1", fog="0.86 0.89 0.93 1")
        ET.SubElement(v, "scale", framelength="0.12", framewidth="0.008")
        st = ET.SubElement(self.root, "statistic")
        st.set("center", "0.3 0 0.95")
        st.set("extent", "1.3")

    def _defaults(self):
        d = ET.SubElement(self.root, "default")
        col = ET.SubElement(d, "default", {"class": "col"})
        ET.SubElement(col, "geom", group="3", contype="1", conaffinity="1", rgba="0.95 0.35 0.2 0.35",
                      friction="0.8 0.005 0.0001", solref="0.004 1", solimp="0.92 0.98 0.001")
        pad = ET.SubElement(d, "default", {"class": "padcol"})
        ET.SubElement(pad, "geom", group="3", contype="1", conaffinity="1", rgba="0.2 0.2 0.2 0.5",
                      friction=f"{self.s.gripper['pad_friction']} 0.02 0.0005", condim="4",
                      solref="0.004 1", solimp="0.95 0.99 0.001")
        vis = ET.SubElement(d, "default", {"class": "vis"})
        ET.SubElement(vis, "geom", group="2", contype="0", conaffinity="0")
        mk = ET.SubElement(d, "default", {"class": "marker"})
        ET.SubElement(mk, "geom", group="1", contype="0", conaffinity="0")
        ET.SubElement(mk, "site", group="1")

    def _assets(self):
        a = ET.SubElement(self.root, "asset")
        o = self.o
        ET.SubElement(a, "texture", type="skybox", builtin="gradient", rgb1="0.80 0.85 0.92", rgb2="0.94 0.95 0.97",
                      width="512", height="3072")
        ET.SubElement(a, "texture", name="floor", type="2d", builtin="checker", rgb1="0.27 0.29 0.32",
                      rgb2="0.31 0.33 0.36", mark="edge", markrgb="0.42 0.44 0.47", width="512", height="512")
        ET.SubElement(a, "material", name="floor", texture="floor", texrepeat="2 2", texuniform="true",
                      metallic="0", roughness="0.75", reflectance="0.08")
        for name, (rgba, metal, rough, emis) in MATERIALS.items():
            rgba = list(rgba)
            if o.xray and name in SEE_THROUGH:
                rgba[3] = XRAY_ALPHA
            m = ET.SubElement(a, "material", name=name, rgba=_f(rgba), metallic=_f(metal), roughness=_f(rough))
            if emis:
                m.set("emission", _f(emis))
        if o.visual != "none":
            for side in SIDES:
                sy = -0.001 if side == "l" else 0.001
                for body, items in self.mp["manifest"].items():
                    for it in items:
                        if it["internal"] and not o.xray:
                            continue
                        lod = "hi" if it["internal"] else o.visual
                        nm = it["file"][:-4]
                        ET.SubElement(a, "mesh", name=f"{side}_{nm}", file=f"{lod}/{it['file']}",
                                      scale=f"0.001 {sy} 0.001")

    # ── world, station ───────────────────────────────────────────────────────
    def _world(self):
        wb, o = self.wb, self.o
        n = o.copies
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        half = (max(4.0, rows * o.spacing[0] / 2 + 2.0), max(4.0, cols * o.spacing[1] / 2 + 2.0))
        if o.floor:
            ET.SubElement(wb, "geom", name="floor", type="plane", size=f"{half[0]} {half[1]} 0.1", material="floor",
                          contype="1", conaffinity="1", group="0")
        ET.SubElement(wb, "light", name="key", pos="1.6 -1.8 3.2", dir="-0.45 0.5 -0.85", diffuse="0.95 0.93 0.90",
                      specular="0.3 0.3 0.3", castshadow="true", type="directional" if n > 1 else "spot",
                      cutoff="75", exponent="2")
        ET.SubElement(wb, "light", name="fill", pos="-1.2 2.0 2.6", dir="0.4 -0.6 -0.7", diffuse="0.45 0.48 0.55",
                      specular="0.1 0.1 0.1", castshadow="false", type="directional")
        ET.SubElement(wb, "camera", name="overview", pos="1.55 -1.20 1.58", xyaxes=_f(look_at((1.55, -1.20, 1.58), (0.30, 0.0, 0.98))),
                      fovy="40")
        ET.SubElement(wb, "camera", name="front", pos="1.95 0 1.30", xyaxes=_f(look_at((1.95, 0, 1.30), (0.30, 0.0, 0.98))), fovy="40")
        ET.SubElement(wb, "camera", name="top", pos="0.45 0 2.75", xyaxes="0 1 0 -1 0 0", fovy="40")
        ET.SubElement(wb, "camera", name="side", pos="0.35 -2.3 1.15", xyaxes="1 0 0 0 0.08 1", fovy="38")

    def _box(self, parent, name, centre, half, material, collide=True, visible=True):
        if collide:
            ET.SubElement(parent, "geom", {"class": "col"}, name=f"{name}_c", type="box", pos=_f(centre), size=_f(half))
        if visible and self.o.visual != "none":
            ET.SubElement(parent, "geom", {"class": "vis"}, name=f"{name}_v", type="box", pos=_f(centre),
                          size=_f(half), material=material)

    def _station(self, pre: str, off: np.ndarray):
        s, o = self.s, self.o
        st = s.station
        root = ET.SubElement(self.wb, "body", name=f"{pre}station", pos=_f(off))
        hs, wsh = st["shoulder_height"], st["shoulder_width"]
        cab, col, tb = st["cabinet"], st["column"], st["table"]
        # electronics cabinet, column, cross beam, head mast
        self._box(root, f"{pre}cabinet", (cab["centre_x"], 0, cab["size_z"] / 2),
                  (cab["size_x"] / 2, cab["size_y"] / 2, cab["size_z"] / 2), "frame")
        z_col1 = hs - 0.085
        self._box(root, f"{pre}column", (0, 0, (cab["size_z"] + z_col1) / 2),
                  (col["size_x"] / 2, col["size_y"] / 2, (z_col1 - cab["size_z"]) / 2), "paint")
        o_r, r_r = s.mount("r")
        beam_half_y = abs(o_r[1]) - 0.035
        self._box(root, f"{pre}beam", (st["shoulder_x"] - 0.045, 0, hs - 0.03), (0.062, beam_half_y, 0.072), "frame")
        hc = st["head_camera"]
        self._box(root, f"{pre}mast", (0, 0, (hs + 0.04 + hc["height"]) / 2), (0.022, 0.022, (hc["height"] - hs - 0.04) / 2),
                  "paint", collide=False)
        pitch = math.radians(hc["pitch_deg"])
        head = ET.SubElement(root, "body", name=f"{pre}head", pos=_f((hc["x"], 0, hc["height"])),
                             quat=_f((math.cos(pitch / 2), 0, math.sin(pitch / 2), 0)))
        self._box(head, f"{pre}head_cam", (0, 0, 0), (0.014, 0.045, 0.013), "dark", collide=False)
        # camera looks along the head's +x after the pitch: MuJoCo cameras look down −z, x right, y up
        ET.SubElement(head, "camera", name=f"{pre}head_cam", pos="0.016 0 0", xyaxes="0 -1 0 0 0 1", fovy="58")
        for side in SIDES:
            pos, rot = s.mount(side)
            z = rot[:, 2]
            p0 = pos - 0.075 * z
            if o.visual != "none":
                ET.SubElement(root, "geom", {"class": "vis"}, name=f"{pre}{side}_clavicle_v", type="cylinder",
                              fromto=_f(np.concatenate([p0, pos])), size="0.062", material="frame")
            ET.SubElement(root, "geom", {"class": "col"}, name=f"{pre}{side}_clavicle_c", type="cylinder",
                          fromto=_f(np.concatenate([p0, pos])), size="0.062")
        # table
        cx = tb["front_edge_x"] + tb["size_x"] / 2
        self._box(root, f"{pre}table", (cx, 0, tb["height"] - tb["thickness"] / 2),
                  (tb["size_x"] / 2, tb["size_y"] / 2, tb["thickness"] / 2), "tabletop")
        if o.visual != "none":
            ET.SubElement(root, "geom", {"class": "vis"}, name=f"{pre}mat_v", type="box",
                          pos=_f((tb["front_edge_x"] + 0.36, 0, tb["height"] + 0.001)), size="0.30 0.52 0.001", material="mat")
            for ix in (-1, 1):
                for iy in (-1, 1):
                    lx = cx + ix * (tb["size_x"] / 2 - 0.05)
                    ly = iy * (tb["size_y"] / 2 - 0.05)
                    hz = (tb["height"] - tb["thickness"]) / 2
                    ET.SubElement(root, "geom", {"class": "vis"}, name=f"{pre}leg{ix}{iy}_v", type="box",
                                  pos=_f((lx, ly, hz)), size=_f((0.02, 0.02, hz)), material="frame")
        for side in SIDES:
            self._arm(root, pre, side)
            self._excludes(pre, side)
        ET.SubElement(self.contact, "exclude", body1=f"{pre}r_link1", body2=f"{pre}l_link1")
        if o.task == "reach" or o.task in COOP_TASKS:
            for side in SIDES:
                tgt = ET.SubElement(self.wb, "body", name=f"{pre}{side}_target", mocap="true",
                                    pos=_f(off + np.array([0.45, -0.25 if side == "r" else 0.25, 1.0])))
                ET.SubElement(tgt, "geom", {"class": "marker"}, type="sphere", size="0.018", material=f"target_{side}")
                for ax, rgba in (("0.05 0 0", "1 0.2 0.2 0.9"), ("0 0.05 0", "0.2 1 0.2 0.9"), ("0 0 0.05", "0.3 0.4 1 0.9")):
                    ET.SubElement(tgt, "geom", {"class": "marker"}, type="capsule", fromto=f"0 0 0 {ax}", size="0.003", rgba=rgba)
        if o.task == "lift":
            self._lift_object(pre, off)
        elif o.task in COOP_TASKS:
            self._coop_objects(pre, off, o.task)
            ET.SubElement(self.sensor, "contact", name=f"{pre}arm_arm", subtree1=f"{pre}r_link1", subtree2=f"{pre}l_link1",
                          data="found")
            for side in SIDES:
                ET.SubElement(self.sensor, "contact", name=f"{pre}{side}_env_hit", subtree1=f"{pre}{side}_link1",
                              body2=f"{pre}station", data="found")

    def _lift_object(self, pre: str, off: np.ndarray):
        tb = self.s.station["table"]
        half = np.array([0.060, 0.110, 0.055])
        pos = off + np.array([tb["front_edge_x"] + 0.27, 0.0, tb["height"] + half[2] + 0.001])
        b = ET.SubElement(self.wb, "body", name=f"{pre}object", pos=_f(pos))
        ET.SubElement(b, "freejoint", name=f"{pre}object")
        ET.SubElement(b, "geom", {"class": "col"}, name=f"{pre}object_c", type="box", size=_f(half), mass="0.45",
                      friction="1.0 0.01 0.0005", condim="4", group="2", material="object", rgba="0.95 0.55 0.10 1")
        for sgn, side in ((-1, "r"), (1, "l")):
            ET.SubElement(b, "site", name=f"{pre}object_{side}", pos=_f((0, sgn * half[1], 0)), size="0.008",
                          rgba="1 1 1 0.6", group="1")
        tgt = ET.SubElement(self.wb, "body", name=f"{pre}goal", mocap="true", pos=_f(pos + np.array([0, 0, 0.22])))
        ET.SubElement(tgt, "geom", {"class": "marker"}, type="box", size=_f(half), rgba="0.2 0.9 0.5 0.18")
        ET.SubElement(self.sensor, "contact", name=f"{pre}r_grasp", subtree1=f"{pre}r_link7", body2=f"{pre}object",
                      data="found force", reduce="netforce")
        ET.SubElement(self.sensor, "contact", name=f"{pre}l_grasp", subtree1=f"{pre}l_link7", body2=f"{pre}object",
                      data="found force", reduce="netforce")
        ET.SubElement(self.sensor, "contact", name=f"{pre}object_table", body1=f"{pre}object", body2=f"{pre}station",
                      data="found")

    # ── cooperation scenarios ────────────────────────────────────────────────
    def _free_box_body(self, name, pos, geoms, ghost=False):
        b = ET.SubElement(self.wb, "body", name=name, pos=_f(pos), **({"mocap": "true"} if ghost else {}))
        if not ghost:
            ET.SubElement(b, "freejoint", name=name)
        for g in geoms:
            attrs = {k: (_f(v) if not isinstance(v, str) else v) for k, v in g.items()}
            if ghost:
                attrs.update({"class": "marker", "rgba": "0.15 0.85 0.45 0.22", "name": attrs["name"] + "_ghost"})
                attrs.pop("mass", None)
                attrs.pop("material", None)
                attrs.pop("friction", None)
                attrs.pop("condim", None)
            else:
                attrs.setdefault("friction", "0.9 0.01 0.0005")
                attrs.setdefault("condim", "4")
                attrs.setdefault("material", "object")
                attrs.update({"group": "2", "contype": "1", "conaffinity": "1", "solref": "0.004 1",
                              "solimp": "0.95 0.99 0.001"})
            ET.SubElement(b, "geom", attrs)
        return b

    def _coop_objects(self, pre: str, off: np.ndarray, task: str):
        tb = self.s.station["table"]
        x0, zt = tb["front_edge_x"] + 0.25, tb["height"]
        if task == "handover":
            bar = [dict(name=f"{pre}bar_g", type="box", size=COOP["bar_half"], mass=COOP["bar_mass"])]
            self._free_box_body(f"{pre}bar", off + (x0, -0.30, zt + COOP["bar_half"][2]), bar)
            self._free_box_body(f"{pre}bar_goal", off + (x0, 0.30, zt + COOP["bar_half"][2]), bar, ghost=True)
        elif task == "carry":
            hx, hy, hz = COOP["tray_half"]
            hh = COOP["handle_half"]
            g = [dict(name=f"{pre}tray_base", type="box", size=(hx, hy, hz), mass=COOP["tray_mass"])]
            for k, sgn in (("r", -1), ("l", 1)):
                g.append(dict(name=f"{pre}tray_h{k}", type="box", size=hh, mass=COOP["handle_mass"],
                              pos=(0, sgn * COOP["handle_y"], hz + hh[2])))
            self._free_box_body(f"{pre}tray", off + (x0, 0.0, zt + hz), g)
            self._free_box_body(f"{pre}tray_goal", off + (x0 + 0.05, 0.0, zt + hz), g, ghost=True)
        elif task == "insert":
            ri, t, h = COOP["hole_half"], COOP["wall"], COOP["sleeve_half_h"]
            ro = ri + t
            m = COOP["sleeve_mass"] / 4
            walls = [dict(name=f"{pre}sleeve_w{i}", type="box", mass=m, material="alu6", size=s_, pos=p_)
                     for i, (s_, p_) in enumerate((((ro, t / 2, h), (0, ri + t / 2, 0)), ((ro, t / 2, h), (0, -ri - t / 2, 0)),
                                                   ((t / 2, ri, h), (ri + t / 2, 0, 0)), ((t / 2, ri, h), (-ri - t / 2, 0, 0))))]
            self._free_box_body(f"{pre}sleeve", off + (x0, 0.24, zt + h), walls)
            peg = [dict(name=f"{pre}peg_g", type="cylinder", size=(COOP["peg_r"], COOP["peg_half_l"]), mass=COOP["peg_mass"],
                        material="accent_r")]
            self._free_box_body(f"{pre}peg", off + (x0, -0.24, zt + COOP["peg_half_l"]), peg)

    # ── one arm ──────────────────────────────────────────────────────────────
    def _vec(self, side: str, v) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return MIRROR @ v if side == "l" else v

    def _hinge_axis(self, side: str, axis: np.ndarray) -> np.ndarray:
        # a rotation axis is a pseudo-vector: its mirror image is −M·a
        return -(MIRROR @ axis) if side == "l" else axis

    def _inertial(self, parent, body: str, side: str):
        d = self.mp["bodies"][body]
        ixx, iyy, izz, ixy, ixz, iyz = d["fullinertia"]
        com = np.array(d["com"])
        if side == "l":
            com = MIRROR @ com
            ixy, iyz = -ixy, -iyz
        ET.SubElement(parent, "inertial", pos=_f(com), mass=_f(d["mass"]), fullinertia=_f((ixx, iyy, izz, ixy, ixz, iyz)))

    def _meshes(self, parent, pre: str, body: str, side: str, tag: str):
        if self.o.visual == "none":
            return
        for it in self.mp["manifest"][body]:
            if it["internal"] and not self.o.xray:
                continue
            mat = it["mat"]
            if mat == "accent":
                mat = f"accent_{side}"
            nm = it["file"][:-4]
            ET.SubElement(parent, "geom", {"class": "vis"}, name=f"{pre}{side}_{tag}_{nm.split('__')[1]}_v", type="mesh",
                          mesh=f"{side}_{nm}", material=mat)

    def _col(self, parent, name, side, typ, **kw):
        attrs = {"class": kw.pop("cls", "col"), "name": f"{name}_c", "type": typ}
        if "fromto" in kw:
            a, b = kw.pop("fromto")
            attrs["fromto"] = _f(np.concatenate([self._vec(side, a), self._vec(side, b)]))
        if "pos" in kw:
            attrs["pos"] = _f(self._vec(side, kw.pop("pos")))
        attrs["size"] = _f(kw.pop("size"))
        ET.SubElement(parent, "geom", attrs)

    def _arm(self, station, pre: str, side: str):
        s, g = self.s, self.g
        lay = s.layout
        J = s.joints
        cov = self.cover
        ro = [j.actuator.radius + cov for j in J]
        hh = [j.actuator.height for j in J]
        n = f"{pre}{side}_"
        pos, rot = s.mount(side)
        wall = lay["wall_plate"] / 1000.0
        ear_s, ear_e, ear_w = (lay[k] / 1000.0 for k in ("ear_shoulder", "ear_elbow", "ear_wrist"))
        ut, ft = lay["upper_tube"], lay["fore_tube"]
        l_se, l_ew = s.kin["l_se"], s.kin["l_ew"]

        base = ET.SubElement(station, "body", name=f"{n}base", pos=_f(pos), quat=_f(mat2quat(rot)))
        self._inertial(base, "base", side)
        self._meshes(base, pre, "base", side, "base")
        self._col(base, f"{n}base", side, "cylinder", fromto=((0, 0, 0), (0, 0, lay["base_flange"]["t"] / 1000 + hh[0] - 0.004)),
                  size=[ro[0] + 0.001])

        def body(parent, name, p, joint_i):
            b = ET.SubElement(parent, "body", name=f"{n}{name}", pos=_f(self._vec(side, p)))
            j = J[joint_i]
            a = j.actuator
            ET.SubElement(b, "joint", name=f"{n}{j.name}", type="hinge", axis=_f(self._hinge_axis(side, j.axis_vec)),
                          range=_f((j.lo, j.hi)), armature=_f(a.armature), damping=_f(a.damping_viscous),
                          frictionloss=_f(a.friction_coulomb))
            self._inertial(b, name, side)
            self._meshes(b, pre, name, side, name)
            return b

        l1 = body(base, "link1", (0, 0, s.kin["d_bs"]), 0)
        self._col(l1, f"{n}l1_cup", side, "cylinder", fromto=((0, -(ear_s + hh[1] + wall), 0), (0, -(ear_s + 0.002), 0)), size=[ro[1] + 0.001])
        l2 = body(l1, "link2", (0, 0, 0), 1)
        self._col(l2, f"{n}l2_ball", side, "sphere", pos=(0, 0, 0), size=[0.040])
        z3 = lay["j3_z0"] / 1000.0
        self._col(l2, f"{n}l2_cup", side, "cylinder", fromto=((0, 0, z3 - wall), (0, 0, z3 + hh[2])), size=[ro[2] + 0.001])
        l3 = body(l2, "link3", (0, 0, 0), 2)
        self._col(l3, f"{n}l3_tube", side, "capsule", fromto=((0, 0, ut["z0"] / 1000 + 0.012), (0, 0, ut["z1"] / 1000 - 0.012)),
                  size=[ut["od"] / 2000 + 0.0025])
        self._col(l3, f"{n}l3_cup", side, "cylinder", fromto=((0, -(ear_e + hh[3] + wall), l_se), (0, -(ear_e + 0.002), l_se)),
                  size=[ro[3] + 0.001])
        self._col(l3, f"{n}l3_pod", side, "box", pos=(-(ut["od"] / 2000 + 0.0065), 0, 0.171), size=[0.0075, 0.016, 0.035])
        l4 = body(l3, "link4", (0, 0, l_se), 3)
        self._col(l4, f"{n}l4_ball", side, "sphere", pos=(0, 0, 0), size=[0.035])
        z5 = lay["j5_z0"] / 1000.0
        self._col(l4, f"{n}l4_cup", side, "cylinder", fromto=((0, 0, z5 - wall), (0, 0, z5 + hh[4])), size=[ro[4] + 0.001])
        l5 = body(l4, "link5", (0, 0, 0), 4)
        self._col(l5, f"{n}l5_tube", side, "capsule", fromto=((0, 0, ft["z0"] / 1000 + 0.012), (0, 0, ft["z1"] / 1000 - 0.012)),
                  size=[ft["od"] / 2000 + 0.0025])
        self._col(l5, f"{n}l5_cup", side, "cylinder", fromto=((0, -(ear_w + hh[5] + wall), l_ew), (0, -(ear_w + 0.002), l_ew)),
                  size=[ro[5] + 0.001])
        self._col(l5, f"{n}l5_pod", side, "box", pos=(-(ft["od"] / 2000 + 0.0065), 0, 0.154), size=[0.0075, 0.015, 0.032])
        l6 = body(l5, "link6", (0, 0, l_ew), 5)
        self._col(l6, f"{n}l6_ball", side, "sphere", pos=(0, 0, 0), size=[0.035])
        z7 = lay["j7_z0"] / 1000.0
        self._col(l6, f"{n}l6_cup", side, "cylinder", fromto=((0, 0, z7 - wall), (0, 0, z7 + hh[6])), size=[ro[6] + 0.001])
        l7 = body(l6, "link7", (0, 0, 0), 6)

        # tool: flange, gripper body, camera
        zf, zb1 = g["z_fl"] / 1000, g["z_body1"] / 1000
        hx, hy = g["bx"] / 2000, g["by"] / 2000
        self._col(l7, f"{n}flange", side, "cylinder", fromto=((0, 0, z7 + hh[6] + 0.0005), (0, 0, zf)), size=[0.0315])
        self._col(l7, f"{n}grip_body", side, "box", pos=(0, 0, (zf + zb1) / 2), size=[hx, hy, (zb1 - zf) / 2])
        self._col(l7, f"{n}grip_cam", side, "box", pos=(g["cam_x"] / 1000, 0, g["cam_z"] / 1000 - 0.012), size=[0.021, 0.021, 0.014])
        ET.SubElement(l7, "site", name=f"{n}flange", pos=_f((0, 0, zf)), size="0.004", group="4")
        ET.SubElement(l7, "site", name=f"{n}tcp", pos=_f((0, 0, g["z_tcp"] / 1000)), size="0.005", rgba="1 0.85 0.1 0.8", group="1")
        # wrist camera: looks along the tool axis, tilted 15° towards the TCP
        tilt = math.radians(15.0)
        cz = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])      # camera +z points backwards (it looks down −z)
        cx_ = self._vec(side, (0.0, 1.0, 0.0))
        cy_ = np.cross(cz, cx_)
        ET.SubElement(l7, "camera", name=f"{n}wrist_cam", pos=_f(self._vec(side, (g["cam_x"] / 1000, 0, g["cam_z"] / 1000 + 0.002))),
                      xyaxes=_f(np.concatenate([cx_, cy_])), fovy="58")
        # two jaws: the second is the first one turned 180° about the tool axis
        fx, fy, pad = g["fx"] / 2000, g["fy"] / 1000, g["pad"] / 1000
        zj0, zj1 = zb1 - 0.0027, g["z_tip"] / 1000
        for tag, quat in (("finger_a", None), ("finger_b", (0, 0, 0, 1))):
            attrs = dict(name=f"{n}{tag}", pos="0 0 0")
            if quat:
                attrs["quat"] = _f(quat)
            fb = ET.SubElement(l7, "body", attrs)
            ET.SubElement(fb, "joint", name=f"{n}{tag}", type="slide", axis=_f(self._vec(side, (0, 1, 0))),
                          range=_f((0.0, g["travel"] / 1000)), armature="6.0", damping="25", frictionloss="1.5")
            self._inertial(fb, "finger", side)
            if self.o.visual != "none":
                for it in self.mp["manifest"]["finger"]:
                    if it["internal"] and not self.o.xray:
                        continue
                    nm = it["file"][:-4]
                    ET.SubElement(fb, "geom", {"class": "vis"}, name=f"{n}{tag}_{nm.split('__')[1]}_v", type="mesh",
                                  mesh=f"{side}_{nm}", material=it["mat"])
            self._col(fb, f"{n}{tag}", side, "box", cls="padcol", pos=(0, (pad + fy) / 2, (zj0 + zj1) / 2),
                      size=[fx, (pad + fy) / 2, (zj1 - zj0) / 2])

        # ── actuators: MIT-mode drives on the seven joints ────────────────────
        for j in J:
            a = j.actuator
            ET.SubElement(self.actuator, "dcmotor", name=f"{n}{j.name}", joint=f"{n}{j.name}", input="pos vel ff",
                          motorconst=f"{_f(a.k_motor)} {_f(a.k_motor)}", resistance=_f(a.r_eq),
                          controller=f"{_f(j.kp)} 0 {_f(j.kd)} 0 0 {_f(a.v_eq)}", saturation=f"{_f(a.torque_peak)} 0 0")
        # gripper: one motor, both jaws geared together by the pinion
        gr = s.gripper
        ten = ET.SubElement(self.tendon, "fixed", name=f"{n}grip")
        ET.SubElement(ten, "joint", joint=f"{n}finger_a", coef="0.5")
        ET.SubElement(ten, "joint", joint=f"{n}finger_b", coef="0.5")
        ET.SubElement(self.equality, "joint", name=f"{n}grip_sync", joint1=f"{n}finger_a", joint2=f"{n}finger_b",
                      polycoef="0 1 0 0 0", solref="0.004 1", solimp="0.95 0.99 0.001")
        ET.SubElement(self.actuator, "position", name=f"{n}grip", tendon=f"{n}grip", kp=_f(2 * gr["kp"]), kv=_f(2 * gr["kd"]),
                      ctrlrange=_f((0.0, gr["finger_travel"])), forcerange=_f((-2 * gr["force_limit"], 2 * gr["force_limit"])))

        # ── sensors ──────────────────────────────────────────────────────────
        for j in J:
            ET.SubElement(self.sensor, "actuatorfrc", name=f"{n}{j.name}_tau", actuator=f"{n}{j.name}")
        ET.SubElement(self.sensor, "contact", name=f"{n}hit", subtree1=f"{n}link1", data="found")

    def _excludes(self, pre: str, side: str):
        n = f"{pre}{side}_"
        pairs = [("base", "link1"), ("base", "link2"), ("base", "link3"), ("link1", "link3"), ("link2", "link4"),
                 ("link3", "link5"), ("link4", "link6"), ("link5", "link7"), ("link6", "finger_a"), ("link6", "finger_b"),
                 ("finger_a", "finger_b")]
        for a, b in pairs:
            ET.SubElement(self.contact, "exclude", body1=f"{n}{a}", body2=f"{n}{b}")
        ET.SubElement(self.contact, "exclude", body1=f"{pre}station", body2=f"{n}link1")
        ET.SubElement(self.contact, "exclude", body1=f"{pre}station", body2=f"{n}link2")

    def _keyframes(self):
        s = self.s
        kf = ET.SubElement(self.root, "keyframe")
        q_arm = list(s.home) + [0.02, 0.02]
        qpos = q_arm + q_arm
        ctrl = []
        for _ in SIDES:
            for q in s.home:
                ctrl += [q, 0.0, 0.0]
            ctrl += [0.02]
        attrs = dict(name="home")
        if self.o.task == "lift":
            tb = s.station["table"]
            qpos = qpos + [tb["front_edge_x"] + 0.27, 0.0, tb["height"] + 0.056, 1, 0, 0, 0]
        elif self.o.task in COOP_TASKS:
            for b in self.wb.findall("body"):
                if b.find("freejoint") is not None:
                    qpos = qpos + [float(v) for v in b.get("pos").split()] + [1, 0, 0, 0]
        attrs["qpos"] = _f(qpos)
        attrs["ctrl"] = _f(ctrl)
        ET.SubElement(kf, "key", attrs)


# ─────────────────────────────────────────────────────────────────────────────
def load_massprops() -> dict:
    p = specmod.ASSETS / "massprops.json"
    if not p.exists():
        raise FileNotFoundError("assets/massprops.json is missing — run:  python -m rafidain.cad.build")
    return json.loads(p.read_text(encoding="utf-8"))


def make_xml(opt: ModelOptions | None = None, **kw) -> str:
    opt = opt or ModelOptions(**kw)
    return Builder(specmod.load(), load_massprops(), opt).build()


def write_all() -> dict:
    """Write the standard model files into assets/ and return their paths."""
    out = {}
    for name, opt in {
        "rafidain_sim.xml": ModelOptions(visual="none", task="reach"),
        "rafidain_vis.xml": ModelOptions(visual="hi", task="reach"),
        "rafidain_xray.xml": ModelOptions(visual="hi", task="reach", xray=True),
        "rafidain_lift_sim.xml": ModelOptions(visual="none", task="lift"),
        "rafidain_lift_vis.xml": ModelOptions(visual="hi", task="lift"),
    }.items():
        p = specmod.ASSETS / name
        p.write_text(make_xml(opt), encoding="utf-8")
        out[name] = p
    return out


def coop_path(task: str, kind: str = "sim") -> str:
    """Model of one cooperation scenario (kind: sim | vis | xray)."""
    p = specmod.ASSETS / f"rafidain_coop_{task}_{kind}.xml"
    opt = ModelOptions(visual="none" if kind == "sim" else "hi", task=task, xray=(kind == "xray"))
    p.write_text(make_xml(opt), encoding="utf-8")
    return str(p)


def model_path(kind: str = "sim", task: str = "reach") -> str:
    name = {("sim", "reach"): "rafidain_sim.xml", ("vis", "reach"): "rafidain_vis.xml",
            ("xray", "reach"): "rafidain_xray.xml", ("sim", "lift"): "rafidain_lift_sim.xml",
            ("vis", "lift"): "rafidain_lift_vis.xml"}[(kind, task)]
    p = specmod.ASSETS / name
    if not p.exists():
        write_all()
    return str(p)


def farm_path(n: int, task: str = "reach") -> str:
    p = specmod.ASSETS / f"rafidain_farm_{task}_{n}.xml"
    p.write_text(make_xml(ModelOptions(visual="lo", task=task, copies=n)), encoding="utf-8")
    return str(p)


if __name__ == "__main__":
    for k, v in write_all().items():
        print("wrote", v)
