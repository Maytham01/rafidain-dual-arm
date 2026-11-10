"""Cooperation scenarios: each one runs end to end on a few randomised stations and mostly succeeds."""
import numpy as np
import pytest

from rafidain.coop import geometry as G
from rafidain.coop.env import CoopConfig, CoopEnv
from rafidain.coop.scenarios import SCENARIOS


def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    r = G.exp_so3(rng.normal(size=(500, 3)) * 2.5)
    assert np.allclose(G.quat_to_mat(G.mat_to_quat(r)), r, atol=1e-12)


@pytest.mark.parametrize("task", list(SCENARIOS))
def test_scenario_runs(task):
    env = CoopEnv(CoopConfig(task=task, num_envs=12, seed=3, domain_rand=True))
    res = SCENARIOS[task](env).run(max_s=40)
    assert not res["timeout"].any()
    assert res["success"].mean() >= 0.5, {k: v for k, v in res.items() if k != "time"}
