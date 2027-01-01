"""
Training/capacity_probe.py — measures how hard the navigation policy is to represent.
====================================================================================
Design: docs/CAPACITY_PROBE_PREREGISTRATION.md. Settings: configs/capacity_probe.yaml.

For one trained symmetric PPO agent ("teacher"), fit copies with one hidden layer of
increasing width to (a) its policy and (b) its value function, and record the smallest
width that is good enough. A shuffled-action target on the same states calibrates the
probe: it must need far more width than the real policy, or the probe cannot see "hard".

    python -m Training.capacity_probe run --cell p2_strict_sym --seed 100   # pilot
    python -m Training.capacity_probe sweep --stage claim                   # 5 cells x 10 seeds
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from Training.seeds import MAIN_SEEDS, seed_everything
from Training.trainer_common import make_vec_env, parse_config_file, raw_eval_env

PREREG = Path("docs/CAPACITY_PROBE_PREREGISTRATION.md")
CONFIG = Path("configs/capacity_probe.yaml")
COLLECT_SEED, HELDOUT_SEED, DAGGER_SEED, SUCCESS_SEED = 1_000_000, 2_000_000, 3_000_000, 4_000_000
COLUMNS = ("stage", "cell", "seed", "obs_dim", "teacher_success", "target", "width", "n_params",
           "score", "success", "n_states")


# ---- data -----------------------------------------------------------------------------
def rollout(env, act: Callable[[np.ndarray], int], n: int, base_seed: int, eps: float = 0.0,
            rng: np.random.Generator | None = None) -> tuple[np.ndarray, float]:
    """Play n episodes. Returns every visited observation and the success rate."""
    obs_all, wins = [], 0
    for i in range(n):
        obs, info = env.reset(seed=base_seed + i)
        done = False
        while not done:
            obs_all.append(np.asarray(obs, np.float32).copy())
            a = act(obs)
            if eps and rng.random() < eps:
                a = int(rng.integers(env.action_space.n))
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        wins += bool(info.get("reached_target", False))
    return np.stack(obs_all), wins / n


def teacher_outputs(model, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch
    with torch.no_grad():
        t = torch.as_tensor(obs)
        acts = model.policy.get_distribution(t).distribution.probs.argmax(-1).numpy()
        vals = model.policy.predict_values(t).flatten().numpy()
    return acts, vals


# ---- copies ---------------------------------------------------------------------------
def make_net(n_in: int, width: int, n_out: int):
    import torch.nn as nn
    if width == 0:
        return nn.Linear(n_in, n_out)
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, n_out))


def fit(net, x: np.ndarray, y: np.ndarray, cfg: dict[str, Any], classify: bool, seed: int):
    import torch
    g = torch.Generator().manual_seed(seed)
    X, Y = torch.as_tensor(x), torch.as_tensor(y)
    if classify:
        Y = Y.long()                       # NumPy < 2 on Windows defaults to int32
    opt = torch.optim.Adam(net.parameters(), lr=cfg["fit_lr"])
    steps = cfg["fit_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)
    loss_fn = torch.nn.CrossEntropyLoss() if classify else torch.nn.MSELoss()
    for _ in range(steps):
        idx = torch.randint(len(X), (min(cfg["fit_batch"], len(X)),), generator=g)
        out = net(X[idx])
        loss = loss_fn(out if classify else out.squeeze(-1), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net


def agreement(net, x: np.ndarray, y: np.ndarray) -> float:
    import torch
    with torch.no_grad():
        return float((net(torch.as_tensor(x)).argmax(-1).numpy() == y).mean())


def r_squared(net, x: np.ndarray, y: np.ndarray) -> float:
    import torch
    with torch.no_grad():
        e = net(torch.as_tensor(x)).squeeze(-1).numpy() - y
    return float(1 - (e ** 2).mean() / y.var())


def act_with(net) -> Callable[[np.ndarray], int]:
    import torch

    def act(obs):
        with torch.no_grad():
            return int(net(torch.as_tensor(np.asarray(obs, np.float32))).argmax())
    return act


def shuffled_labels(x: np.ndarray, n_actions: int, seed: int) -> np.ndarray:
    """One random action per DISTINCT observation: same inputs, no structure to exploit."""
    _, inv = np.unique(x, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return np.random.default_rng(seed).integers(n_actions, size=inv.max() + 1)[inv]


def n_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


# ---- one teacher ----------------------------------------------------------------------
def train_teacher(cell: str, seed: int, out: Path):
    from stable_baselines3 import PPO
    from Training.ppo_training import build_ppo_model, load_config
    cfg = load_config(f"configs/{cell}.yaml")
    path = out / "teachers" / f"{cell}_seed{seed}.zip"
    if path.exists():
        return cfg, PPO.load(path, device="cpu")
    model = build_ppo_model(cfg, make_vec_env(seed, cfg), seed, tensorboard_log=None)
    model.verbose = 0
    model.learn(cfg["env_steps"])
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return cfg, model


def probe(cell: str, seed: int, stage: str, teachers: Path) -> list[dict[str, Any]]:
    import torch
    torch.set_num_threads(1)
    pc = parse_config_file(CONFIG)
    seed_everything(seed)
    cfg, model = train_teacher(cell, seed, teachers)
    model.policy.set_training_mode(False)
    env = raw_eval_env(cfg)
    n_act = int(env.action_space.n)
    rng = np.random.default_rng(seed)

    def teacher(obs):
        return int(model.predict(obs, deterministic=True)[0])

    def evaluate(act):
        return rollout(env, act, pc["success_episodes"], SUCCESS_SEED)[1]

    t_success = evaluate(teacher)
    x, _ = rollout(env, teacher, pc["episodes"], COLLECT_SEED, pc["explore_eps"], rng)
    xh, _ = rollout(env, teacher, pc["heldout_episodes"], HELDOUT_SEED, pc["explore_eps"], rng)
    a, v = teacher_outputs(model, x)
    ah, vh = teacher_outputs(model, xh)
    mu, sd = v.mean(), v.std()
    shuf = shuffled_labels(x, n_act, seed)

    rows = []

    def row(target, width, net, score, success=""):
        rows.append(dict(stage=stage, cell=cell, seed=seed, obs_dim=x.shape[1],
                         teacher_success=t_success, target=target, width=width,
                         n_params=n_params(net), score=round(score, 4), success=success,
                         n_states=len(np.unique(x, axis=0))))

    for w in pc["widths"]:
        best: dict[str, tuple] = {}
        for r in range(pc["restarts"]):
            torch.manual_seed(1000 * seed + 10 * w + r)
            # (a) policy, with DAgger rounds; copy chosen by held-out agreement, never by success
            dx, da = x, a
            for k in range(pc["dagger_rounds"] + 1):
                net = fit(make_net(x.shape[1], w, n_act), dx, da, pc, True, r)
                cand = (agreement(net, xh, ah), net)
                if "policy" not in best or cand[0] > best["policy"][0]:
                    best["policy"] = cand
                if k < pc["dagger_rounds"]:
                    nx, _ = rollout(env, act_with(net), pc["dagger_episodes"],
                                    DAGGER_SEED + 1000 * k)
                    dx, da = np.vstack([dx, nx]), np.concatenate([da, teacher_outputs(model, nx)[0]])
            # (b) value function, standardised
            net = fit(make_net(x.shape[1], w, 1), x, ((v - mu) / sd).astype(np.float32), pc, False, r)
            cand = (r_squared(net, xh, (vh - mu) / sd), net)
            if "value" not in best or cand[0] > best["value"][0]:
                best["value"] = cand
            # (c) calibration: structureless target, scored on the states it was fitted to
            net = fit(make_net(x.shape[1], w, n_act), x, shuf, pc, True, r)
            cand = (agreement(net, x, shuf), net)
            if "shuffled" not in best or cand[0] > best["shuffled"][0]:
                best["shuffled"] = cand
        row("policy", w, best["policy"][1], best["policy"][0], evaluate(act_with(best["policy"][1])))
        row("value", w, best["value"][1], best["value"][0])
        row("shuffled", w, best["shuffled"][1], best["shuffled"][0])
    return rows


# ---- runner ---------------------------------------------------------------------------
def prereg_is_frozen(path: Path = PREREG) -> bool:
    return any(ln.startswith("**Status:** FROZEN") for ln in path.read_text(encoding="utf-8").splitlines())


def check_stage(stage: str, seed: int) -> None:
    if stage == "claim" and not prereg_is_frozen():
        raise SystemExit(f"{PREREG} is not FROZEN; claim-grade runs are blocked.")
    if (stage == "claim") != (seed in MAIN_SEEDS) or (stage == "gate" and seed < 100):
        raise SystemExit(f"{stage} seeds: claim uses {MAIN_SEEDS}, gate uses >= 100; got {seed}")


def csv_path(out: str, stage: str) -> Path:
    return Path(out) / ("claim_grade" if stage == "claim" else "gate") / "capacity_probe.csv"


def finished(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(r["cell"], int(r["seed"])) for r in csv.DictReader(f)}


def run_one(cell: str, seed: int, stage: str, out: str, teachers: str) -> None:
    check_stage(stage, seed)
    path = csv_path(out, stage)
    if (cell, seed) in finished(path):
        raise SystemExit(f"already in {path}: {cell} seed={seed}")
    t0 = time.time()
    rows = probe(cell, seed, stage, Path(teachers))
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:             # all rows of a teacher in one write
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"{cell} seed={seed} teacher={rows[0]['teacher_success']:.2f} "
          f"{time.time() - t0:.0f}s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r, s = sub.add_parser("run"), sub.add_parser("sweep")
    cells = parse_config_file(CONFIG)["cells"]
    for q in (r, s):
        q.add_argument("--stage", choices=("gate", "claim"), default="gate")
        q.add_argument("--seed", type=int, default=100)
        q.add_argument("--output-dir", default="results/csv")
        q.add_argument("--teachers", default="runs/capacity_probe")
    r.add_argument("--cell", choices=cells, required=True)
    s.add_argument("--cell", choices=cells, help="one cell only, to split work over terminals")
    a = p.parse_args()
    if a.cmd == "run":
        run_one(a.cell, a.seed, a.stage, a.output_dir, a.teachers)
        return 0
    todo = [(c, sd) for sd in (MAIN_SEEDS if a.stage == "claim" else (a.seed,))
            for c in cells if a.cell in (None, c)]
    for _, sd in todo:
        check_stage(a.stage, sd)
    for i, (c, sd) in enumerate(todo, 1):
        if (c, sd) in finished(csv_path(a.output_dir, a.stage)):
            continue
        print(f"[{i}/{len(todo)}]", end=" ", flush=True)
        rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "Training.capacity_probe", "run",
                             "--cell", c, "--seed", str(sd), "--stage", a.stage,
                             "--output-dir", a.output_dir, "--teachers", a.teachers]).returncode
        if rc:
            print(f"failed: {c} seed={sd}; re-run to resume")
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
