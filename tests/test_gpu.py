"""GPU path: the PyTorch control layer equals the NumPy one, and the GPU environment behaves like the CPU one."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
pytest.importorskip("mujoco_warp")

from rafidain import spec as S                                     # noqa: E402
from rafidain.control import kinematics as K                       # noqa: E402
from rafidain.control import task_space as TS                      # noqa: E402
from rafidain.control import torch_ops as T                        # noqa: E402
from rafidain.coop import geometry as G                            # noqa: E402

SP = S.load()
cuda = lambda x: torch.as_tensor(np.asarray(x), device="cuda")


def test_rotations_match_numpy():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(2000, 3)) * 2.0
    v[:10] = v[:10] / np.linalg.norm(v[:10], axis=1, keepdims=True) * (np.pi - 1e-6)    # near π
    r = G.exp_so3(v)
    assert np.allclose(T.rotvec(cuda(r)).cpu().numpy(), K.rotvec_from_mat(r), atol=1e-6)
    assert np.allclose(T.mat_to_quat(cuda(r)).cpu().numpy(), G.mat_to_quat(r), atol=1e-9)


def test_task_layer_matches_numpy():
    rng = np.random.default_rng(1)
    k = 512
    jac = rng.normal(size=(k, 6, 7)) * 0.4
    a = rng.uniform(-1.2, 1.2, (k, 7))
    lo, hi = SP.arr("lo") + 0.03, SP.arr("hi") - 0.03
    q = rng.uniform(lo, hi, (k, 7))
    base = np.clip(q + rng.normal(0, 0.05, (k, 7)), lo, hi)
    dq_lim = SP.arr("vel_cmd") * 0.02
    ref = TS.task_to_joint(jac, a, q, SP.home, 0.02, dq_lim, base=base, lo=lo, hi=hi)
    out = T.task_to_joint(cuda(jac), cuda(a), cuda(q), cuda(SP.home), 0.02, cuda(dq_lim), cuda(base), cuda(lo), cuda(hi))
    assert np.allclose(out.cpu().numpy(), ref, atol=1e-6)


def test_gpu_env_matches_cpu_statistics():
    from rafidain.envs.dual_arm import EnvConfig
    from rafidain.envs.gpu_env import DualArmEnvGPU
    env = DualArmEnvGPU(EnvConfig(num_envs=512, seed=5))
    env.reset()
    succ = []
    for _ in range(420):
        _, _, r, _, _, info = env.step(torch.zeros(512, 14, device="cuda"))
        assert torch.isfinite(r).all()
        if info["goal_done"].any():
            succ.append(info["success"][info["goal_done"]])
    s = np.concatenate(succ).mean()
    assert 0.5 < s < 0.8, s        # the classical controller reaches ≈ 0.61–0.65 on the CPU reference
