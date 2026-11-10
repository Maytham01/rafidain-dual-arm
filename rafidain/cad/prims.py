"""Small, robust CadQuery helpers (millimetres).

Only primitives and booleans are used — no fragile lofts or fillets — so the
whole arm rebuilds deterministically from the spec in a few seconds.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import cadquery as cq
import numpy as np
from cadquery import Vector as V


def W(solid) -> cq.Workplane:
    return cq.Workplane("XY").newObject([solid])


def cyl(r: float, p0, p1) -> cq.Workplane:
    """Solid cylinder of radius r between two points."""
    p0, p1 = V(*p0), V(*p1)
    d = p1 - p0
    return W(cq.Solid.makeCylinder(r, d.Length, p0, d.normalized()))


def cone(r0: float, r1: float, p0, p1) -> cq.Workplane:
    p0, p1 = V(*p0), V(*p1)
    d = p1 - p0
    return W(cq.Solid.makeCone(r0, r1, d.Length, p0, d.normalized()))


def tube(ro: float, ri: float, p0, p1) -> cq.Workplane:
    p0v, p1v = V(*p0), V(*p1)
    d = (p1v - p0v).normalized()
    inner = cyl(ri, (p0v - d * 1.0).toTuple(), (p1v + d * 1.0).toTuple())
    return cyl(ro, p0, p1).cut(inner)


def box(x0, x1, y0, y1, z0, z1) -> cq.Workplane:
    return W(cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0)))


def sphere(r: float, c=(0, 0, 0)) -> cq.Workplane:
    return cq.Workplane("XY").sphere(r).translate(c)


def wedge_yz(pts, x0: float, x1: float) -> cq.Workplane:
    """Prism whose profile is a polygon in the (y, z) plane, spanning x0…x1."""
    return cq.Workplane("YZ").polyline(list(pts)).close().extrude(x1 - x0).translate((x0, 0, 0))


def wedge_xz(pts, y0: float, y1: float) -> cq.Workplane:
    """Prism whose profile is a polygon in the (x, z) plane, spanning y0…y1."""
    # the 'XZ' workplane normal is −y, so extrude backwards from y1
    return cq.Workplane("XZ").polyline(list(pts)).close().extrude(y1 - y0).translate((0, y1, 0))


def union(*parts: cq.Workplane) -> cq.Workplane:
    out = parts[0]
    for p in parts[1:]:
        out = out.union(p)
    return out


def polar_z(part: cq.Workplane, n: int, phase_deg: float = 0.0) -> list[cq.Workplane]:
    """n copies of a part rotated about the z axis."""
    return [part.rotate((0, 0, 0), (0, 0, 1), phase_deg + 360.0 * k / n) for k in range(n)]


def to_axis(part: cq.Workplane, axis: str) -> cq.Workplane:
    """Re-orient a part modelled along +z so that its axis becomes +x, +y or +z."""
    if axis == "z":
        return part
    if axis == "y":
        return part.rotate((0, 0, 0), (1, 0, 0), -90.0)      # z → +y
    if axis == "x":
        return part.rotate((0, 0, 0), (0, 1, 0), 90.0)       # z → +x
    raise ValueError(axis)


def place(part: cq.Workplane, axis: str, origin=(0, 0, 0)) -> cq.Workplane:
    return to_axis(part, axis).translate(tuple(origin))


# ── recurring machine elements (modelled along +z, base at z = 0) ───────────
def cover_cup(r_in: float, wall: float, length: float, slots: int = 12, slot_w: float = 2.6,
              margin: float = 9.0) -> cq.Workplane:
    """Thin motor cover with axial cooling slots."""
    ro = r_in + wall
    cup = tube(ro, r_in, (0, 0, 0), (0, 0, length))
    if slots and length > 2 * margin + 4:
        slot = box(r_in - 1.5, ro + 1.5, -slot_w / 2, slot_w / 2, margin, length - margin)
        cutter = polar_z(slot, slots, phase_deg=180.0 / slots)
        cup = cup.cut(union(*cutter))
    return cup


def ring(r_out: float, r_in: float, z0: float, z1: float) -> cq.Workplane:
    return tube(r_out, r_in, (0, 0, z0), (0, 0, z1))


def bolt_heads(pcd: float, n: int, head_r: float, z0: float, z1: float, phase_deg: float = 0.0) -> cq.Workplane:
    """Socket-head cap screws on a pitch circle (heads only)."""
    head = cyl(head_r, (pcd / 2, 0, z0), (pcd / 2, 0, z1))
    return union(*polar_z(head, n, phase_deg))


def holes(pcd: float, n: int, hole_r: float, z0: float, z1: float, phase_deg: float = 0.0) -> cq.Workplane:
    return bolt_heads(pcd, n, hole_r, z0, z1, phase_deg)


def cap_shell(r: float, wall: float, centre, clip_box) -> cq.Workplane:
    """Spherical joint cap (hollow), clipped to a box given as (x0,x1,y0,y1,z0,z1)."""
    shell = sphere(r, centre).cut(sphere(r - wall, centre))
    return shell.intersect(box(*clip_box))


# ── mass properties ──────────────────────────────────────────────────────────
@dataclass
class MassProps:
    """Mass [kg], centre of mass [m] and inertia tensor about the COM [kg·m²] in the body frame."""
    mass: float
    com: np.ndarray
    inertia: np.ndarray

    @staticmethod
    def zero() -> "MassProps":
        return MassProps(0.0, np.zeros(3), np.zeros((3, 3)))

    def __add__(self, other: "MassProps") -> "MassProps":
        m = self.mass + other.mass
        if m <= 0:
            return MassProps.zero()
        c = (self.mass * self.com + other.mass * other.com) / m
        inertia = np.zeros((3, 3))
        for p in (self, other):
            d = p.com - c
            inertia += p.inertia + p.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return MassProps(m, c, inertia)

    def mirrored_y(self) -> "MassProps":
        s = np.diag([1.0, -1.0, 1.0])
        return MassProps(self.mass, s @ self.com, s @ self.inertia @ s)

    def translated(self, offset) -> "MassProps":
        return MassProps(self.mass, self.com + np.asarray(offset, dtype=float), self.inertia.copy())

    def as_dict(self) -> dict:
        i = self.inertia
        return {"mass": float(self.mass), "com": [float(v) for v in self.com],
                "fullinertia": [float(i[0, 0]), float(i[1, 1]), float(i[2, 2]),
                                float(i[0, 1]), float(i[0, 2]), float(i[1, 2])]}

    @staticmethod
    def from_dict(d: dict) -> "MassProps":
        ixx, iyy, izz, ixy, ixz, iyz = d["fullinertia"]
        return MassProps(d["mass"], np.array(d["com"], dtype=float),
                         np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float))


def shape_of(part) -> cq.Shape:
    if isinstance(part, cq.Workplane):
        vals = part.vals()
        return vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    return part


def solid_props(part, density: float | None = None, mass: float | None = None) -> MassProps:
    """Mass properties of a solid modelled in millimetres.

    Give either a density [kg/m³] or a fixed mass [kg] spread uniformly over the shape.
    """
    s = shape_of(part)
    vol = s.Volume() * 1e-9                                   # m³
    c = cq.Shape.centerOfMass(s)
    com = np.array([c.x, c.y, c.z]) * 1e-3
    unit = np.array(cq.Shape.matrixOfInertia(s), dtype=float) * 1e-15   # ∫r² dV in m⁵
    if mass is None:
        if density is None:
            raise ValueError("need a density or a mass")
        mass = density * vol
        rho = density
    else:
        rho = mass / vol
    return MassProps(float(mass), com, rho * unit)


# ── meshing ──────────────────────────────────────────────────────────────────
def tessellate(parts, tol: float, ang: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one or several parts → (vertices [n,3] in mm, triangles [m,3])."""
    if not isinstance(parts, (list, tuple)):
        parts = [parts]
    vs, ts, off = [], [], 0
    for p in parts:
        s = shape_of(p)
        v, t = s.tessellate(tol, ang)
        if not t:
            continue
        v = np.array([(a.x, a.y, a.z) for a in v], dtype=np.float64)
        t = np.array(t, dtype=np.int64)
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(vs), np.vstack(ts)


def write_stl(path, verts: np.ndarray, tris: np.ndarray) -> int:
    """Binary STL. Returns the number of triangles written."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-12
    a, b, c, n, ln = a[keep], b[keep], c[keep], n[keep], ln[keep]
    n = n / ln[:, None]
    rec = np.zeros(len(a), dtype=[("n", "<f4", 3), ("a", "<f4", 3), ("b", "<f4", 3), ("c", "<f4", 3), ("attr", "<u2")])
    rec["n"], rec["a"], rec["b"], rec["c"] = n, a, b, c
    with open(path, "wb") as f:
        f.write(b"RAFIDAIN R7 generated mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(rec)))
        f.write(rec.tobytes())
    return len(rec)


def interference(a, b) -> float:
    """Volume [mm³] shared by two parts (0 when they do not interpenetrate)."""
    sa, sb = shape_of(a), shape_of(b)
    ba, bb = sa.BoundingBox(), sb.BoundingBox()
    if (ba.xmax < bb.xmin or bb.xmax < ba.xmin or ba.ymax < bb.ymin or bb.ymax < ba.ymin
            or ba.zmax < bb.zmin or bb.zmax < ba.zmin):
        return 0.0
    try:
        common = sa.intersect(sb)
        return float(common.Volume())
    except Exception:
        return float("nan")
