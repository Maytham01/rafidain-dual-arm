"""spec → CAD → meshes + mass properties + STEP + fit checks.

    python -m rafidain.cad.build            # everything
    python -m rafidain.cad.build --no-step  # skip the STEP assembly (faster)

Outputs (all under ``assets/``):
    meshes/hi/<body>__<mat>.stl      fine tessellation  (hero renders, single station)
    meshes/lo/<body>__<mat>.stl      coarse tessellation (the many-copies farm view)
    meshes/hi/<body>__x_<mat>.stl    internal parts (motors, PCBs) for x-ray views
    massprops.json                   mass / COM / inertia of every body, from the solids
    cad/components.json              per-component bill of mass
    cad/rafidain_r7_arm.step         coloured STEP assembly of one arm (zero pose)
"""
from __future__ import annotations

import argparse
import json
import time

import cadquery as cq
import numpy as np

from .. import spec as specmod
from .arm import MAT_DENSITY, ArmCad, Comp
from .prims import MassProps, interference, solid_props, tessellate, write_stl

LOD = {"hi": (0.06, 0.25), "lo": (0.45, 0.65)}

# colours used in the STEP file and (as PBR materials) in the simulator
MAT_RGB = {
    "shell": (0.93, 0.93, 0.91), "alu": (0.17, 0.18, 0.20), "alu6": (0.62, 0.64, 0.67),
    "carbon": (0.05, 0.05, 0.06), "steel": (0.72, 0.73, 0.75), "accent": (0.05, 0.72, 0.56),
    "dark": (0.09, 0.09, 0.10), "pad": (0.12, 0.12, 0.13), "lens": (0.02, 0.03, 0.05),
    "motor": (0.80, 0.24, 0.16), "pcb": (0.05, 0.40, 0.20),
}

# pairs of bodies that are checked for interpenetration at the zero pose
NEIGHBOURS = [("base", "link1"), ("link1", "link2"), ("link2", "link3"), ("link3", "link4"),
              ("link4", "link5"), ("link5", "link6"), ("link6", "link7"), ("link7", "finger"),
              ("base", "link2"), ("link1", "link3"), ("link2", "link4"), ("link3", "link5"),
              ("link4", "link6"), ("link5", "link7")]


def comp_props(spec, c: Comp) -> MassProps:
    if c.mass is not None:
        return solid_props(c.shape, mass=c.mass)
    p = solid_props(c.shape, density=spec.density(MAT_DENSITY[c.mat]))
    if c.structural:
        f = 1.0 + spec.lumped["fasteners_fraction"]
        p = MassProps(p.mass * f, p.com, p.inertia * f)
    return p


def build(step: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    spec = specmod.load()
    arm = ArmCad(spec)
    bodies = arm.all_bodies()
    out = specmod.ASSETS
    for d in ("meshes/hi", "meshes/lo", "cad"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for old in list((out / "meshes" / "hi").glob("*.stl")) + list((out / "meshes" / "lo").glob("*.stl")):
        old.unlink()

    massprops, components, manifest = {}, [], {}
    for body, comps in bodies.items():
        total = MassProps.zero()
        for c in comps:
            p = comp_props(spec, c)
            total = total + p
            components.append({"body": body, "name": c.name, "material": c.mat, "mass_g": round(1000 * p.mass, 2),
                               "internal": c.internal})
        massprops[body] = total.as_dict()

        groups: dict[tuple[bool, str], list] = {}
        for c in comps:
            if c.visual:
                groups.setdefault((c.internal, c.mat), []).append(c.shape)
        manifest[body] = []
        for (internal, mat), shapes in sorted(groups.items()):
            name = f"{body}__{'x_' if internal else ''}{mat}.stl"
            ntri = {}
            for lod, (tol, ang) in LOD.items():
                if internal and lod == "lo":
                    continue
                v, t = tessellate(shapes, tol, ang)
                ntri[lod] = write_stl(out / "meshes" / lod / name, v, t)
            manifest[body].append({"file": name, "mat": mat, "internal": internal, "tris": ntri})
        if verbose:
            print(f"  {body:7s} {1000 * total.mass:8.1f} g   com [mm] {np.round(1000 * total.com, 1)}   "
                  f"{sum(m['tris'].get('hi', 0) for m in manifest[body]):6d} tris")

    # ── fit checks ───────────────────────────────────────────────────────────
    checks = []
    for body, comps in bodies.items():                       # motors must fit inside their covers
        for m in (c for c in comps if c.mat in ("motor", "pcb")):
            worst = max((interference(m.shape, o.shape) for o in comps
                         if o is not m and o.mat not in ("motor", "pcb", "cable")), default=0.0)
            checks.append({"check": f"{body}:{m.name} clear of the structure", "value_mm3": round(worst, 3),
                           "ok": bool(worst < 1.0)})
    for a, b in NEIGHBOURS:                                   # neighbouring bodies must not interpenetrate
        oa, ob = np.array(arm.body_origin(a)), np.array(arm.body_origin(b))
        worst = 0.0
        for ca in bodies[a]:
            if ca.mat == "cable":
                continue
            sa = ca.shape.translate(tuple(oa - ob))
            for cb in bodies[b]:
                if cb.mat == "cable":
                    continue
                worst = max(worst, interference(sa, cb.shape))
        checks.append({"check": f"{a} ↔ {b} no interference (zero pose)", "value_mm3": round(worst, 3),
                       "ok": bool(worst < 1.0)})
    n_ok = sum(c["ok"] for c in checks)

    # ── STEP assembly (one arm, zero pose) ───────────────────────────────────
    if step:
        assy = cq.Assembly(name="RAFIDAIN_R7_arm")
        for body, comps in bodies.items():
            sub = cq.Assembly(name=body, loc=cq.Location(cq.Vector(*arm.body_origin(body))))
            for c in comps:
                if not c.visual:
                    continue
                rgb = MAT_RGB.get(c.mat, (0.5, 0.5, 0.5))
                sub.add(c.shape, name=f"{body}_{c.name}", color=cq.Color(*rgb, 1.0))
            assy.add(sub)
        assy.save(str(out / "cad" / "rafidain_r7_arm.step"))

    arm_mass = sum(massprops[b]["mass"] for b in massprops if b != "finger") + 2 * massprops["finger"]["mass"]
    summary = {"arm_mass_kg": round(arm_mass, 4),
               "moving_mass_kg": round(arm_mass - massprops["base"]["mass"], 4),
               "checks_passed": n_ok, "checks_total": len(checks)}
    (out / "massprops.json").write_text(json.dumps(
        {"bodies": massprops, "manifest": manifest, "summary": summary, "gripper": arm.gripper_dims()}, indent=1),
        encoding="utf-8")
    (out / "cad" / "components.json").write_text(json.dumps(
        {"components": components, "checks": checks}, indent=1, ensure_ascii=False), encoding="utf-8")
    if verbose:
        for c in checks:
            if not c["ok"]:
                print("  FAIL", c["check"], c["value_mm3"], "mm³")
        print(f"  arm mass {arm_mass:.3f} kg (moving {summary['moving_mass_kg']:.3f} kg) · "
              f"fit checks {n_ok}/{len(checks)} · {time.time() - t0:.1f} s")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-step", action="store_true")
    args = ap.parse_args()
    build(step=not args.no_step)
