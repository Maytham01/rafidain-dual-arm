"""Fast regression tests of the whole chain (spec → CAD outputs → model → control → env)."""
import json

import mujoco
import numpy as np
import pytest

from rafidain import spec as S
from rafidain.control.kinematics import rot_error, rotvec_from_mat, mat_from_rotvec, tcp_jacobian
from rafidain.control.task_space import task_to_joint
from rafidain.model import mjcf
from rafidain.model.index import RobotIndex

SP = S.load()


@pytest.fixture(scope="module")
def model():
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("sim"))
    return m, mujoco.MjData(m), RobotIndex(m, SP)


def test_actuator_model_reproduces_datasheet_points():
    for a in SP.actuators.values():
        assert abs(a.v_eq / a.k_motor - a.speed_noload) < 1e-9                       # no-load speed
        t = a.k_motor * (a.v_eq - a.k_motor * a.speed_rated) / a.r_eq
        assert abs(t - a.torque_rated) < 1e-9                                         # rated point
        assert a.k_motor * a.v_eq / a.r_eq >= a.torque_peak * 0.95                   # peak reachable at stall


def test_cad_fit_checks_all_pass():
    c = json.loads((S.ASSETS / "cad" / "components.json").read_text(encoding="utf-8"))["checks"]
    assert c and all(x["ok"] for x in c), [x for x in c if not x["ok"]]


def test_kinematic_skeleton(model):
    m, d, idx = model
    mujoco.mj_kinematics(m, d)
    for side in ("r", "l"):
        s, e = d.xpos[m.body(f"{side}_link1").id], d.xpos[m.body(f"{side}_link4").id]
        w, t = d.xpos[m.body(f"{side}_link6").id], d.site_xpos[idx[side].tcp]
        assert np.allclose(s, SP.shoulder_world(side), atol=1e-12)
        assert np.isclose(np.linalg.norm(e - s), SP.kin["l_se"]) and np.isclose(np.linalg.norm(w - e), SP.kin["l_ew"])
        assert np.isclose(np.linalg.norm(t - w), SP.l_wt)


def test_left_arm_is_exact_mirror(model):
    m, d, idx = model
    rng = np.random.default_rng(0)
    mir = np.diag([1.0, -1.0, 1.0])
    for _ in range(50):
        q = rng.uniform(SP.arr("lo"), SP.arr("hi"))
        d.qpos[idx["r"].qadr] = q
        d.qpos[idx["l"].qadr] = q
        mujoco.mj_kinematics(m, d)
        pr, pl = d.site_xpos[idx["r"].tcp], d.site_xpos[idx["l"].tcp]
        rr, rl = d.site_xmat[idx["r"].tcp].reshape(3, 3), d.site_xmat[idx["l"].tcp].reshape(3, 3)
        assert np.allclose(mir @ pr, pl, atol=1e-12) and np.allclose(mir @ rr @ mir, rl, atol=1e-12)
    assert np.isclose(m.body_subtreemass[m.body("r_base").id], m.body_subtreemass[m.body("l_base").id])


def test_home_pose_is_collision_free(model):
    m, d, _ = model
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    assert d.ncon == 0


def test_rotvec_log_exp_roundtrip():
    rng = np.random.default_rng(1)
    for ang in list(rng.uniform(0, np.pi, 200)) + [0.0, 1e-7, np.pi - 1e-6, np.pi]:
        ax = rng.normal(size=3)
        v = ax / np.linalg.norm(ax) * ang
        w = rotvec_from_mat(mat_from_rotvec(v))
        assert np.allclose(mat_from_rotvec(w), mat_from_rotvec(v), atol=1e-7)


def test_task_layer_tracks_commanded_twist(model):
    """Away from singularities and with posture pull off, the layer realises the commanded twist."""
    m, d, idx = model
    rng = np.random.default_rng(2)
    arm = idx["r"]
    dt = SP.dt * SP.decimation
    for _ in range(30):
        q = rng.uniform(SP.arr("lo") * 0.6, SP.arr("hi") * 0.6)
        d.qpos[arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jac = tcp_jacobian(m, d, arm)
        if np.linalg.svd(jac, compute_uv=False)[-1] < 0.15:
            continue
        a = np.r_[rng.uniform(-0.05, 0.05, 6), -1.0]                   # small twist, posture off
        dq = task_to_joint(jac, a, q, SP.home, dt, np.full(7, 10.0))
        from rafidain.control.task_space import V_LIN, W_ANG
        want = np.r_[a[:3] * V_LIN, a[3:6] * W_ANG] * dt
        assert np.allclose(jac @ dq, want, atol=0.03 * np.abs(want).max() + 1e-6)


def test_environment_runs_and_holds(model):
    from rafidain.envs.dual_arm import DualArmEnv, EnvConfig
    env = DualArmEnv(EnvConfig(num_envs=16, seed=0, p_reset_home=1.0, action_space="joint", residual=False))  # zero = hold
    obs, critic = env.reset()
    assert obs.shape == (16, env.obs_dim) and critic.shape == (16, env.critic_dim)
    for _ in range(25):
        obs, critic, r, term, trunc, info = env.step(np.zeros((16, 14)))
        assert np.isfinite(obs).all() and np.isfinite(r).all()
    q = env.qpos[:, env.idx.qadr]
    assert np.abs(env.q_des - q).max() < 0.05
