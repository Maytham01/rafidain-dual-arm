"""Rebuild everything that is derived from spec/*.yaml, in dependency order.

    python scripts/build_all.py                       # CAD → models → budgets → figures → firmware tables
    python scripts/build_all.py --policy runs/reach_v5/model_last.pt   # + firmware weights, ONNX and parity check

A changed dimension in spec/robot.yaml propagates to the STEP file, the meshes,
the inertias, the MuJoCo models, the torque budget, the firmware tables and the
learning environment.  (A trained policy is only valid for the robot it was
trained on: retrain after changing the robot.)
"""
import argparse
import subprocess
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable


def step(title, *args):
    t = time.time()
    print(f"\n── {title} " + "─" * max(4, 60 - len(title)), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)
    print(f"   ({time.time() - t:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--no-step", action="store_true", help="skip the STEP assembly")
    a = ap.parse_args()
    step("CAD: solids, meshes, mass properties, fit checks", "-m", "rafidain.cad.build", *(["--no-step"] if a.no_step else []))
    step("MuJoCo models", "-m", "rafidain.model.mjcf")
    step("Torque budget and payload", "-m", "rafidain.analysis.budget")
    step("Figures", "scripts/make_figures.py")
    step("Firmware tables" + (" + weights + ONNX" if a.policy else ""), "-m", "rafidain.export.firmware",
         *(["--policy", a.policy] if a.policy else []))
    step("Firmware parity against the simulator", "-m", "rafidain.export.verify", *(["--policy", a.policy] if a.policy else []))
    step("Tests", "-m", "pytest", "-q")
