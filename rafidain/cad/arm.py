"""Parametric CAD of one RAFIDAIN R7 arm (right arm; the left one is its mirror).

Every body is modelled in its own frame, which is also the frame of the
corresponding MuJoCo body, so meshes and inertias drop into the simulator
without any further transform:

    base   : arm base frame B (origin on the mount face, +z = J1 axis)
    link1-3: origin at the shoulder centre S
    link4-5: origin at the elbow centre E
    link6-7: origin at the wrist centre W
    finger : same frame as link7 (the jaw slides along +y; the second jaw is
             the same part turned 180° about the tool axis)

Design language
    · every joint is a self-contained module: a 7075 back plate carries the
      stator, a slotted PA12-CF cover protects the motor and lets it breathe,
      an anodised accent ring marks the rotating seam;
    · pitch joints (J2, J4, J6) are cantilevered on the crossed-roller output
      bearing so the three shoulder axes and the three wrist axes intersect
      exactly (true spherical shoulder and wrist → closed-form kinematics);
    · links are roll-wrapped carbon tubes bonded into aluminium collars;
    · electronics live in two sealed pods on the back of the upper arm and of
      the forearm, cables run inside the tubes.
All dimensions are millimetres.
"""
from __future__ import annotations

from dataclasses import dataclass

import cadquery as cq

from ..spec import RobotSpec
from . import prims
from .prims import bolt_heads, box, cap_shell, cover_cup, cyl, holes, place, ring, tube, union, wedge_yz

# visual material → structural material that provides the density
MAT_DENSITY = {"alu": "al7075", "alu6": "al6061", "shell": "pa12cf", "dark": "pa12cf",
               "carbon": "cf_tube", "steel": "steel", "pad": "tpu", "accent": "al6061"}


@dataclass
class Comp:
    name: str
    mat: str                      # alu | alu6 | shell | dark | carbon | steel | pad | accent | motor | pcb | lens | cable
    shape: cq.Workplane
    mass: float | None = None     # fixed mass [kg]; otherwise density of the material × volume
    internal: bool = False        # hidden under a cover → only drawn in x-ray views
    visual: bool = True
    structural: bool = True       # receives the fastener allowance


def _mm(v: float) -> float:
    return 1000.0 * v


def frustum(r0: float, r1: float, z0: float, z1: float) -> cq.Workplane:
    return prims.cone(r0, r1, (0, 0, z0), (0, 0, z1))


class ArmCad:
    """Builds the components of every body of the arm from the spec."""

    def __init__(self, spec: RobotSpec):
        self.spec = spec
        lay = spec.layout
        self.cw, self.cc = lay["cup_wall"], lay["cup_clear"]
        self.wall_t, self.ear_t, self.fl_t = lay["wall_plate"], lay["ear_plate"], lay["flange_plate"]
        self.d_bs, self.l_se, self.l_ew = _mm(spec.kin["d_bs"]), _mm(spec.kin["l_se"]), _mm(spec.kin["l_ew"])
        self.l_wf, self.l_ft = _mm(spec.kin["l_wf"]), _mm(spec.kin["l_ft"])
        self.act = [j.actuator for j in spec.joints]
        self.cable = spec.lumped["cable_per_metre"]

    # ── helpers ──────────────────────────────────────────────────────────────
    def _rh(self, i: int) -> tuple[float, float]:
        a = self.act[i]
        return _mm(a.radius), _mm(a.height)

    def _ro(self, i: int) -> float:
        """Outer radius of the cover of joint i."""
        return self._rh(i)[0] + self.cc + self.cw

    def _bore(self, i: int) -> float:
        """Window in the stator back plate (inside the stator bolt circle)."""
        return 0.5 * _mm(self.act[i].iface["stator_pcd"]) - (13.0 if self._rh(i)[0] > 40 else 11.0)

    def _side_wall(self, i: int, ear: float, centre_z: float) -> cq.Workplane:
        _, h = self._rh(i)
        return place(cyl(self._ro(i), (0, 0, -self.wall_t), (0, 0, 0)), "y", (0.0, -(ear + h), centre_z))

    def _side_module(self, i: int, ear: float, centre_z: float, tag: str) -> list[Comp]:
        """Cantilevered pitch joint: axis +y through (0, ·, centre_z), output face at y = −ear."""
        r, h = self._rh(i)
        a = self.act[i]
        ro = self._ro(i)
        org = (0.0, -(ear + h), centre_z)
        pcd, nb = _mm(a.iface["stator_pcd"]), a.iface["stator_bolts"]
        head = 3.4 if a.iface["stator_bolt"] == "M4" else 2.7
        return [
            Comp(f"{tag}_motor", "motor", place(cyl(r, (0, 0, 0), (0, 0, h)), "y", org), mass=a.mass,
                 internal=True, structural=False),
            Comp(f"{tag}_wall", "alu", self._side_wall(i, ear, centre_z).cut(
                place(cyl(self._bore(i), (0, 0, -self.wall_t - 1), (0, 0, 1)), "y", org))),
            Comp(f"{tag}_cup", "shell",
                 place(cover_cup(r + self.cc, self.cw, h - 2.0, slots=14 if r > 40 else 10), "y", org)),
            Comp(f"{tag}_ring", "accent", place(ring(ro + 0.9, r + self.cc, h - 5.2, h - 2.0), "y", org)),
            Comp(f"{tag}_bolts", "steel",
                 place(bolt_heads(pcd, nb, head, -self.wall_t - 2.4, -self.wall_t), "y", org), structural=False),
        ]

    def _inline_module(self, i: int, z0: float, tag: str) -> list[Comp]:
        """Roll joint: axis +z, stator back face at z0, output face at z0 + h."""
        r, h = self._rh(i)
        a = self.act[i]
        ro = self._ro(i)
        return [
            Comp(f"{tag}_motor", "motor", cyl(r, (0, 0, z0), (0, 0, z0 + h)), mass=a.mass,
                 internal=True, structural=False),
            Comp(f"{tag}_back", "alu", cyl(ro, (0, 0, z0 - self.wall_t), (0, 0, z0)).cut(
                cyl(self._bore(i), (0, 0, z0 - self.wall_t - 1), (0, 0, z0 + 1)))),
            Comp(f"{tag}_cup", "shell", cover_cup(r + self.cc, self.cw, h - 2.0, slots=10).translate((0, 0, z0))),
            Comp(f"{tag}_ring", "accent", ring(ro + 0.9, r + self.cc, z0 + h - 5.2, z0 + h - 2.0)),
        ]

    def _cable(self, tag: str, p0, p1) -> Comp:
        length = sum((a - b) ** 2 for a, b in zip(p0, p1)) ** 0.5
        return Comp(f"{tag}_cable", "cable", cyl(4.0, p0, p1), mass=self.cable * length / 1000.0,
                    internal=True, visual=False, structural=False)

    def _pod(self, tag: str, r_tube: float, z0: float, z1: float, half_w: float, pcb_mass: float) -> list[Comp]:
        """Electronics pod on the −x (back) side of a carbon tube, with its PCB."""
        depth = 13.0
        x_out = -(r_tube + depth)
        body = box(x_out, -(r_tube - 6.0), -half_w, half_w, z0, z1).cut(cyl(r_tube, (0, 0, z0 - 5), (0, 0, z1 + 5)))
        cavity = box(x_out + 1.8, -(r_tube + 1.2), -half_w + 2.0, half_w - 2.0, z0 + 2.0, z1 - 2.0)
        lid = box(x_out - 1.2, x_out, -half_w + 2.5, half_w - 2.5, z0 + 3.0, z1 - 3.0)
        pcb = box(x_out + 5.0, x_out + 6.6, -half_w + 3.0, half_w - 3.0, z0 + 4.0, z1 - 4.0)
        return [
            Comp(f"{tag}_pod", "shell", body.cut(cavity)),
            Comp(f"{tag}_lid", "lens", lid, mass=0.006, structural=False),
            Comp(f"{tag}_pcb", "pcb", pcb, mass=pcb_mass, internal=True, structural=False),
        ]

    def _ball_bracket(self, ear: float, r_ear: float, z0: float, half_w: float) -> cq.Workplane:
        """7075 angle bracket: ear bolted on a pitch output + wall + rib up to a roll-motor back plate."""
        y_e1 = -ear + self.ear_t
        ear_disc = place(cyl(r_ear, (0, 0, 0), (0, 0, self.ear_t)), "y", (0, -ear, 0))
        z_top = z0 - self.wall_t
        wall = box(-half_w, half_w, y_e1, y_e1 + 8.0, -14.0, z_top)
        rib = wedge_yz([(y_e1 + 8.0, z_top), (y_e1 + 8.0, -8.0), (-4.0, z_top)], -3.0, 3.0)
        return union(ear_disc, wall, rib)

    # ── bodies ───────────────────────────────────────────────────────────────
    def base(self) -> list[Comp]:
        bf = self.spec.layout["base_flange"]
        r, h = self._rh(0)
        a = self.act[0]
        ro = self._ro(0)
        t = bf["t"]
        flange = cyl(bf["r"], (0, 0, 0), (0, 0, t)).cut(holes(bf["pcd"], bf["bolts"], 3.3, -1, t + 1, phase_deg=30))
        cup = cover_cup(r + self.cc, self.cw, h - 4.0, slots=14).translate((0, 0, t))
        boss = box(-(ro + 11.0), -(ro - 8.0), -16, 16, t + 5.0, t + 36.0).cut(cyl(r + self.cc, (0, 0, t), (0, 0, t + 40.0)))
        plug_a = cyl(5.5, (-(ro + 14.0), -7.5, t + 20.0), (-(ro + 11.0), -7.5, t + 20.0))
        plug_b = cyl(4.0, (-(ro + 14.0), 7.5, t + 20.0), (-(ro + 11.0), 7.5, t + 20.0))
        return [
            Comp("mount_flange", "alu6", flange),
            Comp("mount_bolts", "steel", bolt_heads(bf["pcd"], bf["bolts"], 5.0, t, t + 6.0, phase_deg=30), structural=False),
            Comp("j1_motor", "motor", cyl(r, (0, 0, t), (0, 0, t + h)), mass=a.mass, internal=True, structural=False),
            Comp("j1_cup", "shell", cup),
            Comp("j1_ring", "accent", ring(ro + 0.9, r + self.cc, t + h - 7.2, t + h - 4.0)),
            Comp("io_boss", "dark", boss),
            Comp("io_plugs", "steel", plug_a.union(plug_b), structural=False),
        ]

    def link1(self) -> list[Comp]:
        """Shoulder yoke — rotates about z_B (J1), carries the J2 actuator. Frame: S."""
        bf = self.spec.layout["base_flange"]
        h1 = self._rh(0)[1]
        _, h2 = self._rh(1)
        ear = self.spec.layout["ear_shoulder"]
        zo = bf["t"] + h1 + 0.3 - self.d_bs                 # lower face of the output disc (S frame)
        y_w1 = -(ear + h2)                                   # stator back face
        y_w0 = y_w1 - self.wall_t
        a1 = self.act[0]
        disc = cyl(46.0, (0, 0, zo), (0, 0, zo + self.fl_t))
        web_v = box(-32, 32, y_w0, y_w1, zo, -24.0)
        web_h = box(-32, 32, y_w0, 0.0, zo, zo + self.fl_t)
        gus = [wedge_yz([(y_w1, zo + self.fl_t), (-50.0, zo + self.fl_t), (y_w1, -46.0)], x0, x0 + 6.0)
               for x0 in (-32.0, 26.0)]
        window = box(-20, 20, y_w1 + 8.0, -52.0, zo - 1.0, zo + self.fl_t + 1.0)
        yoke = union(disc, web_v, web_h, *gus).cut(self._side_wall(1, ear, 0.0)).cut(window)
        comps = self._side_module(1, ear, 0.0, "j2")
        comps += [
            Comp("yoke", "alu", yoke),
            Comp("j1_out_bolts", "steel",
                 bolt_heads(_mm(a1.iface["output_pcd"]), a1.iface["output_bolts"], 3.4, zo + self.fl_t, zo + self.fl_t + 2.4),
                 structural=False),
            self._cable("l1", (0, y_w1 + 10, -55), (0, -20, -55)),
        ]
        return comps

    def link2(self) -> list[Comp]:
        """Shoulder ball — rotates about y (J2), carries the J3 actuator. Frame: S."""
        ear = self.spec.layout["ear_shoulder"]
        z0 = self.spec.layout["j3_z0"]
        y_e1 = -ear + self.ear_t
        cap = cap_shell(40.0, self.cw, (0, 0, 0), (-41, 41, y_e1, 41, -41, z0 - self.wall_t))
        comps = self._inline_module(2, z0, "j3")
        comps += [
            Comp("bracket", "alu", self._ball_bracket(ear, 34.0, z0, 20.0)),
            Comp("cap", "shell", cap),
            self._cable("l2", (0, 10, -10), (0, 10, 12)),
        ]
        return comps

    def _tube_link(self, i_flange: int, z_flange: float, tube_key: str, tag: str) -> tuple[list[Comp], cq.Workplane]:
        """Flange + bonded carbon tube + distal collar (common to the upper arm and the forearm)."""
        tb = self.spec.layout[tube_key]
        ro_t, ri_t = tb["od"] / 2, tb["id"] / 2
        rc = ro_t + 2.0
        r_fl = self._rh(i_flange)[0] + 1.0
        z1 = z_flange + self.fl_t
        flange = cyl(r_fl, (0, 0, z_flange), (0, 0, z1)).cut(cyl(9.0, (0, 0, z_flange - 1), (0, 0, z1 + 1)))
        neck = frustum(r_fl, rc, z1, z1 + 8.0).cut(frustum(r_fl - 3.0, ro_t - 2.0, z1 - 0.01, z1 + 8.01))
        prox = tube(rc, ro_t, (0, 0, z1 + 8.0), (0, 0, tb["z0"] + 26.0))
        dist = tube(rc, ro_t, (0, 0, tb["z1"] - 24.0), (0, 0, tb["z1"] + 10.0))
        cap = cyl(rc, (0, 0, tb["z1"] + 10.0), (0, 0, tb["z1"] + 13.0)).cut(
            cyl(11.0, (0, 0, tb["z1"] + 9.0), (0, 0, tb["z1"] + 14.0)))
        a = self.act[i_flange]
        envelope = cyl(rc, (0, 0, tb["z1"] - 24.0), (0, 0, tb["z1"] + 13.0))
        comps = [
            Comp(f"{tag}_fittings", "alu", union(flange, neck, prox, dist, cap)),
            Comp(f"{tag}_tube", "carbon", tube(ro_t, ri_t, (0, 0, tb["z0"]), (0, 0, tb["z1"]))),
            Comp(f"{tag}_out_bolts", "steel",
                 bolt_heads(_mm(a.iface["output_pcd"]), a.iface["output_bolts"], 2.7, z1, z1 + 2.0), structural=False),
        ]
        return comps, envelope

    def _yoke_link(self, i_roll: int, i_pitch: int, z0_key: str, tube_key: str, ear_key: str, length: float,
                   half_w: float, tag: str, pod: tuple) -> list[Comp]:
        """Upper arm / forearm: flange on a roll output, carbon tube, cantilevered pitch joint at the far end."""
        lay = self.spec.layout
        z_fl = lay[z0_key] + self._rh(i_roll)[1] + 0.3
        tb = lay[tube_key]
        ear = lay[ear_key]
        h = self._rh(i_pitch)[1]
        y_w1 = -(ear + h)
        y_w0 = y_w1 - self.wall_t
        z_b0 = tb["z1"]
        comps, collar = self._tube_link(i_roll, z_fl, tube_key, tag)
        bridge_a = box(-half_w, half_w, y_w0, y_w1, z_b0, length)
        bridge_b = box(-half_w, half_w, y_w0, -(tb["od"] / 2 - 6.0), z_b0, z_b0 + 13.0)
        parts = [bridge_a, bridge_b]
        gus_top = length - self._ro(i_pitch) - 2.0
        if gus_top - (z_b0 + 13.0) > 6.0:
            parts.append(wedge_yz([(y_w1, z_b0 + 13.0), (y_w1, gus_top), (y_w1 + 30.0, z_b0 + 13.0)], -3.0, 3.0))
        yoke = union(*parts).cut(self._side_wall(i_pitch, ear, length)).cut(collar)
        comps += self._side_module(i_pitch, ear, length, f"j{i_pitch + 1}")
        comps += [Comp(f"{tag}_yoke", "alu", yoke)]
        pod_tag, pz0, pz1, phw, pmass = pod
        comps += self._pod(pod_tag, tb["od"] / 2, pz0, pz1, phw, pmass)
        comps += [self._cable(tag, (0, 0, z_fl + 10), (0, 0, length - 40))]
        return comps

    def link3(self) -> list[Comp]:
        """Upper arm — rotates about z (J3), carries the J4 actuator at the elbow. Frame: S."""
        return self._yoke_link(2, 3, "j3_z0", "upper_tube", "ear_elbow", self.l_se, 18.0, "ua",
                               ("spine", 136.0, 206.0, 16.0, self.spec.lumped["spine_board"]))

    def link4(self) -> list[Comp]:
        """Elbow ball — rotates about y (J4), carries the J5 actuator. Frame: E."""
        ear = self.spec.layout["ear_elbow"]
        z0 = self.spec.layout["j5_z0"]
        y_e1 = -ear + self.ear_t
        cap = cap_shell(35.0, self.cw, (0, 0, 0), (-36, 36, y_e1, 36, -36, z0 - self.wall_t))
        comps = self._inline_module(4, z0, "j5")
        comps += [
            Comp("bracket", "alu", self._ball_bracket(ear, 30.0, z0, 18.0)),
            Comp("cap", "shell", cap),
            self._cable("l4", (0, 10, -10), (0, 10, 12)),
        ]
        return comps

    def link5(self) -> list[Comp]:
        """Forearm — rotates about z (J5), carries the J6 actuator at the wrist. Frame: E."""
        return self._yoke_link(4, 5, "j5_z0", "fore_tube", "ear_wrist", self.l_ew, 16.0, "fa",
                               ("tool", 122.0, 186.0, 15.0, self.spec.lumped["tool_board"]))

    def link6(self) -> list[Comp]:
        """Wrist ball — rotates about y (J6), carries the J7 actuator. Frame: W."""
        ear = self.spec.layout["ear_wrist"]
        z0 = self.spec.layout["j7_z0"]
        y_e1 = -ear + self.ear_t
        cap = cap_shell(35.0, self.cw, (0, 0, 0), (-36, 36, y_e1, 36, -36, z0 - self.wall_t))
        comps = self._inline_module(6, z0, "j7")
        comps += [
            Comp("bracket", "alu", self._ball_bracket(ear, 30.0, z0, 18.0)),
            Comp("cap", "shell", cap),
            self._cable("l6", (0, 10, -10), (0, 10, 12)),
        ]
        return comps

    # gripper geometry shared by link7 / finger / the MJCF generator -----------
    def gripper_dims(self) -> dict:
        g = self.spec.gripper
        travel = _mm(g["finger_travel"])
        fx, fy, fz = (_mm(g["finger"][k]) for k in "xyz")
        bx, bz = _mm(g["body"]["x"]), _mm(g["body"]["z"])
        z_fl = self.l_wf                                    # tool flange plane
        z_body1 = z_fl + bz                                 # distal face of the body
        return dict(travel=travel, fx=fx, fy=fy, fz=fz, pad=2.0, bx=bx, bz=bz,
                    by=2.0 * (travel + fy + 2.0 + 1.5), z_fl=z_fl, z_body1=z_body1,
                    z_tip=z_body1 + fz, z_tcp=self.l_wf + self.l_ft, cam_x=bx / 2 + 29.0, cam_z=z_body1 - 8.0)

    def link7(self) -> list[Comp]:
        """Tool flange (ISO 9409-1-50-4-M6) and gripper body — rotates about z (J7). Frame: W."""
        g = self.gripper_dims()
        ga = self.spec.gripper_actuator
        rg, hg = _mm(ga.radius), _mm(ga.height)
        z_out = self.spec.layout["j7_z0"] + self._rh(6)[1] + 0.3
        zf = g["z_fl"]
        hx, hy = g["bx"] / 2, g["by"] / 2
        zb1 = g["z_body1"]
        adapter = tube(26.0, 15.0, (0, 0, z_out), (0, 0, zf - 6.0))
        iso = cyl(31.5, (0, 0, zf - 6.0), (0, 0, zf)).cut(holes(50.0, 4, 3.3, zf - 7, zf + 1, phase_deg=45))
        iso = iso.cut(cyl(12.5, (0, 0, zf - 7.0), (0, 0, zf + 1)))
        base_plate = box(-hx, hx, -hy, hy, zf, zf + 4.0).cut(union(
            box(-hx + 8.0, hx - 8.0, 36.0, hy - 6.0, zf + 1.2, zf + 5.0),
            box(-hx + 8.0, hx - 8.0, -hy + 6.0, -36.0, zf + 1.2, zf + 5.0)))
        z_m0 = zf + 4.0
        shell = box(-hx, hx, -hy, hy, z_m0, zb1).cut(
            box(-hx + 2.5, hx - 2.5, -hy + 2.5, hy - 2.5, z_m0 - 1.0, zb1 - 2.5))
        slot = box(-g["fx"] / 2 - 1.0, g["fx"] / 2 + 1.0, -hy + 2.5, hy - 2.5, zb1 - 3.5, zb1 + 1.0)
        shell = shell.cut(slot)
        pinion = cyl(_mm(self.spec.gripper["pinion_radius"]), (0, 0, z_m0 + hg + 0.2), (0, 0, z_m0 + hg + 7.0))
        strip = union(box(-hx - 0.8, -hx, -hy + 8.0, hy - 8.0, z_m0 + 20.0, z_m0 + 23.0),
                      box(hx, hx + 0.8, -hy + 8.0, -24.0, z_m0 + 20.0, z_m0 + 23.0),
                      box(hx, hx + 0.8, 24.0, hy - 8.0, z_m0 + 20.0, z_m0 + 23.0))
        # close-range RGB-D camera (42 × 42 × 23 mm) looking along the tool axis, tilted 15° towards the TCP
        zc = g["cam_z"]
        xc = hx + 8.0
        cam = box(xc, xc + 42.0, -21.0, 21.0, zc - 23.0, zc)
        lens = union(cyl(5.0, (xc + 21.0, -9.0, zc), (xc + 21.0, -9.0, zc + 1.5)),
                     cyl(5.0, (xc + 21.0, 9.0, zc), (xc + 21.0, 9.0, zc + 1.5)))
        tilt = dict(axisStartPoint=(xc, 0, zc - 23.0), axisEndPoint=(xc, 1, zc - 23.0), angleDegrees=-15.0)
        cam_bracket = box(hx, xc + 4.0, -12.0, 12.0, zc - 27.0, zc - 21.0)
        return [
            Comp("tool_flange", "alu6", union(adapter, iso)),
            Comp("grip_plate", "alu", base_plate),
            Comp("grip_motor", "motor", cyl(rg, (0, 0, z_m0), (0, 0, z_m0 + hg)), mass=ga.mass, internal=True, structural=False),
            Comp("grip_shell", "shell", shell),
            Comp("grip_pinion", "steel", pinion, internal=True),
            Comp("grip_strip", "accent", strip, structural=False),
            Comp("cam_bracket", "alu", cam_bracket),
            Comp("wrist_cam", "dark", cam.rotate(**tilt), mass=self.spec.lumped["wrist_camera"], structural=False),
            Comp("wrist_cam_lens", "lens", lens.rotate(**tilt), mass=0.001, structural=False),
            self._cable("l7", (0, 0, z_out), (0, 0, zf + 10)),
        ]

    def finger(self) -> list[Comp]:
        """One jaw (closed position), with its rack. Frame: W (same as link7)."""
        g = self.gripper_dims()
        ga = self.spec.gripper_actuator
        hx = g["fx"] / 2
        zb1, z1 = g["z_body1"], g["z_tip"]
        y0, y1 = g["pad"], g["pad"] + g["fy"]
        z_pin = g["z_fl"] + 4.0 + _mm(ga.height)
        rp = _mm(self.spec.gripper["pinion_radius"])
        jaw = box(-hx, hx, y0, y1, zb1 - 2.7, z1)
        tip = wedge_yz([(y0, z1), (y1, z1), (y0, z1 + 6.0)], -hx, hx)
        pocket = box(-hx + 5.0, hx - 5.0, y0 + 3.0, y1 + 1.0, zb1 + 8.0, z1 - 10.0)
        pad = box(-hx + 1.5, hx - 1.5, 0.0, y0, g["z_tcp"] - 22.0, z1 + 2.0)
        carriage = box(-hx, rp + 7.0, y0, y1, zb1 - 4.8, zb1 - 2.7)
        rack = box(rp, rp + 7.0, -(g["travel"] + 2.5), y1 - 2.0, z_pin + 0.2, zb1 - 4.8)
        return [
            Comp("jaw", "alu", jaw.union(tip).cut(pocket)),
            Comp("pad", "pad", pad, structural=False),
            Comp("carriage", "alu", carriage, internal=True),
            Comp("rack", "steel", rack, internal=True),
        ]

    def all_bodies(self) -> dict[str, list[Comp]]:
        return {"base": self.base(), "link1": self.link1(), "link2": self.link2(), "link3": self.link3(),
                "link4": self.link4(), "link5": self.link5(), "link6": self.link6(), "link7": self.link7(),
                "finger": self.finger()}

    # origin of each body frame expressed in the arm base frame at the zero pose [mm]
    def body_origin(self, body: str) -> tuple[float, float, float]:
        s, e, w = self.d_bs, self.d_bs + self.l_se, self.d_bs + self.l_se + self.l_ew
        return {"base": (0, 0, 0), "link1": (0, 0, s), "link2": (0, 0, s), "link3": (0, 0, s),
                "link4": (0, 0, e), "link5": (0, 0, e), "link6": (0, 0, w), "link7": (0, 0, w),
                "finger": (0, 0, w)}[body]
