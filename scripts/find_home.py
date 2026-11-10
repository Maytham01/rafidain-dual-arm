"""Search a good, collision-free, well-conditioned home pose and print it (degrees).

The result is frozen into spec/robot.yaml (home_deg); rerun after changing the kinematics.
"""
import numpy as np
import mujoco

from rafidain import spec as S
from rafidain.control.kinematics import manipulability, solve_ik, tcp_jacobian, tcp_pose
from rafidain.model import mjcf
from rafidain.model.index import RobotIndex


def main(n_seeds: int = 400, seed: int = 0):
    sp = S.load()
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("sim"))
    d = mujoco.MjData(m)
    idx = RobotIndex(m, sp)
    r, l = idx["r"], idx["l"]
    tb = sp.station["table"]
    t = np.radians(20.0)
    p_des = np.array([tb["front_edge_x"] + 0.26, -0.20, tb["height"] + 0.24])
    z = np.array([np.sin(t), 0.0, -np.cos(t)])
    best = None
    rng = np.random.default_rng(seed)
    lo, hi = sp.arr("lo"), sp.arr("hi")
    for ysign in (-1.0, 1.0):
        y = np.array([0.0, ysign, 0.0])
        r_des = np.column_stack([np.cross(y, z), y, z])
        for _ in range(n_seeds):
            q0 = rng.uniform(lo, hi)
            d.qpos[:] = 0.0
            q, ok, ep, er = solve_ik(m, d, r, p_des, r_des, q0=q0, q_rest=q0, null_gain=0.05)
            if not ok:
                continue
            d.qpos[:] = 0.02
            d.qpos[r.qadr] = q
            d.qpos[l.qadr] = q
            mujoco.mj_forward(m, d)
            if d.ncon:
                continue
            margin = float(np.min(np.minimum(q - lo, hi - q) / (hi - lo)))
            if margin < 0.10:
                continue
            w = manipulability(tcp_jacobian(m, d, r))
            elbow = d.xpos[r.bodies[3]]
            shoulder = d.xpos[r.bodies[0]]
            outward = shoulder[1] - elbow[1]            # > 0: elbow outside the shoulder (right arm)
            drop = shoulder[2] - elbow[2]               # > 0: elbow below the shoulder
            score = w * 10.0 + margin * 3.0 + min(outward, 0.10) * 3.0 + min(drop, 0.15) * 2.0
            if best is None or score > best[0]:
                best = (score, q.copy(), w, margin, outward, drop, ysign)
    score, q, w, margin, outward, drop, ysign = best
    qd = np.round(np.degrees(q))
    d.qpos[:] = 0.02
    d.qpos[r.qadr] = np.radians(qd)
    d.qpos[l.qadr] = np.radians(qd)
    mujoco.mj_forward(m, d)
    p, rm = tcp_pose(d, r)
    print("home_deg:", [float(v) for v in qd])
    print(f"score {score:.3f}  manipulability {w:.4f}  limit margin {margin:.2f}  elbow outward {outward:.3f} m  below {drop:.3f} m  finger-axis sign {ysign:+.0f}")
    print("TCP right:", np.round(p, 3), " tool axis:", np.round(rm[:, 2], 3), " contacts:", d.ncon)


if __name__ == "__main__":
    main()
