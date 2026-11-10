"""Train the bimanual policy on N parallel copies of the station.

    python scripts/train.py --envs 1024 --iters 1500 --name reach_v1
"""
import argparse
import pathlib

from rafidain.learn.ppo import PPOConfig, train

ROOT = pathlib.Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--name", default="reach_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None, help="warm start from a checkpoint's weights (fresh optimisers)")
    ap.add_argument("--no-dr", action="store_true", help="disable domain randomisation")
    ap.add_argument("--gpu", action="store_true", help="simulate on the GPU (MuJoCo Warp); use thousands of --envs")
    a = ap.parse_args()
    cfg = PPOConfig(iterations=a.iters, gpu=a.gpu, env=dict(num_envs=a.envs, seed=a.seed, domain_rand=not a.no_dr))
    out = train(ROOT / "runs" / a.name, cfg, resume=a.resume, init_from=a.init_from)
    print("saved", out)
