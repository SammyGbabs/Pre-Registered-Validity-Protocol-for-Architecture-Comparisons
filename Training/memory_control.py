"""
Training/memory_control.py — runner for the RL positive control (memory gap).
=============================================================================
Design: docs/RL_POSITIVE_CONTROL_PREREGISTRATION.md. Hyperparameters: configs/mc_*.yaml.

    # one run (gates and pilots use seeds >= 100)
    python -m Training.memory_control run --config configs/mc_lstm.yaml --gap 10 --seed 100
    # every rung for all three agents, one gate seed
    python -m Training.memory_control sweep --stage gate
    # 180 claim-grade runs; refuses to start until the pre-registration is FROZEN
    python -m Training.memory_control sweep --stage claim

Rows are appended to <output-dir>/{gate,claim_grade}/. Re-issuing a sweep skips finished
runs. Runs take minutes, so an interrupted one restarts instead of using checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from Training.seeds import MAIN_SEEDS, RunSpec, seed_everything

PREREG = Path("docs/RL_POSITIVE_CONTROL_PREREGISTRATION.md")
AGENTS = ("mc_ff_k4", "mc_ff_k8", "mc_lstm")
ACTIVE_AGENTS = ("mc_ff_k4", "mc_lstm")
STAGE_DIR = {"gate": "gate", "claim": "claim_grade"}
GATE_SEED_MIN = 100
SOLVED = 1.0
COLUMNS = ("stage", "mode", "agent", "algo", "stack_k", "gap", "seed", "env_steps", "n_params",
           "success_rate", "ctx0", "ctx1", "ctx2", "ctx3", "steps_to_solved", "wall_s", "run_name")


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("algo") not in ("ppo", "recurrent_ppo"):
        raise ValueError(f"{path}: algo must be ppo or recurrent_ppo, got {cfg.get('algo')!r}")
    if cfg["algo"] == "recurrent_ppo" and cfg["stack_k"] != 1:
        raise ValueError(f"{path}: the recurrent agent must not also get a frame stack")
    return cfg


def prereg_is_frozen(path: Path = PREREG) -> bool:
    return any(ln.startswith("**Status:** FROZEN") for ln in path.read_text(encoding="utf-8").splitlines())


def check_stage(stage: str, seed: int) -> None:
    if stage == "claim":
        if not prereg_is_frozen():
            raise SystemExit(f"{PREREG} is not FROZEN; claim-grade runs are blocked.")
        if seed not in MAIN_SEEDS:
            raise SystemExit(f"claim-grade seeds are {MAIN_SEEDS}, got {seed}")
    elif seed < GATE_SEED_MIN:
        raise SystemExit(f"gate seeds must be >= {GATE_SEED_MIN}, got {seed}")


def csv_path(out: str | Path, stage: str, mode: str) -> Path:
    return Path(out) / STAGE_DIR[stage] / f"rl_memory_control_{mode}.csv"


def finished(path: Path) -> set[tuple[str, int, int]]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(r["agent"], int(r["gap"]), int(r["seed"])) for r in csv.DictReader(f)}


def set_forget_bias(policy, value: float) -> None:
    """Start the LSTM forget gates open. PyTorch's default (bias near 0) keeps about half of
    the state per step, so almost nothing survives a 10-step gap at initialisation."""
    import torch
    with torch.no_grad():
        for lstm in (policy.lstm_actor, policy.lstm_critic):
            forget = slice(lstm.hidden_size, 2 * lstm.hidden_size)   # gate order: i, f, g, o
            lstm.bias_ih_l0[forget] = value
            lstm.bias_hh_l0[forget] = 0.0


def evaluate(model, make_env) -> list[float]:
    """Deterministic success on each of the four contexts: an exact score, not a sample."""
    import numpy as np
    from Environment.memory_gap import CONTEXTS
    env, scores = make_env(), []
    for c in range(len(CONTEXTS)):
        obs, _ = env.reset(seed=0, options={"context": c})
        state, start, done, info = None, np.ones(1, bool), False, {}
        while not done:
            a, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            obs, _, term, trunc, info = env.step(int(a))
            start, done = np.zeros(1, bool), term or trunc
        scores.append(float(info["is_success"]))
    return scores


def run_one(cfg: dict[str, Any], gap: int, seed: int, mode: str, stage: str, out: str,
            total_steps: int | None = None) -> dict[str, Any]:
    check_stage(stage, seed)
    path = csv_path(out, stage, mode)
    if (cfg["config_id"], gap, seed) in finished(path):
        raise SystemExit(f"already in {path}: {cfg['config_id']} d={gap} seed={seed}")
    if total_steps is not None and stage == "claim":
        raise SystemExit("--total-steps is for gates only")

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    from Environment.memory_gap import MemoryGapEnv
    from Training.trainer_common import resolve_activation

    torch.set_num_threads(1)                      # small nets: faster and reproducible
    seed_everything(seed)

    def make_env():
        return MemoryGapEnv(gap, cfg["stack_k"], mode, cfg["max_steps"])

    policy_kwargs = {"net_arch": cfg["net_arch"],
                     "activation_fn": resolve_activation(cfg["activation_fn"])}
    if cfg["algo"] == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        cls, policy = RecurrentPPO, "MlpLstmPolicy"
        policy_kwargs["lstm_hidden_size"] = cfg["lstm_hidden"]
    else:
        cls, policy = PPO, "MlpPolicy"
    model = cls(policy, DummyVecEnv([make_env] * cfg["n_envs"]), learning_rate=lambda left: left * cfg["lr"],
                n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
                gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"], clip_range=cfg["clip_range"],
                ent_coef=cfg["ent_coef"], policy_kwargs=policy_kwargs, seed=seed, device="cpu")
    if cfg["algo"] == "recurrent_ppo":
        set_forget_bias(model.policy, cfg["lstm_forget_bias"])

    history: list[tuple[int, float]] = []

    class Eval(BaseCallback):
        next_at = cfg["eval_freq"]

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_at:
                self.next_at += cfg["eval_freq"]
                history.append((self.num_timesteps, sum(evaluate(self.model, make_env)) / 4))
            return True

    t0 = time.time()
    model.learn(total_steps or cfg["env_steps"][mode], callback=Eval())
    ctx = evaluate(model, make_env)               # the endpoint is the FINAL policy, not the best
    algo = cfg["algo"]
    spec = RunSpec(algo, f"{cfg['config_id']}_{mode}_d{gap}", seed)
    row = dict(stage=stage, mode=mode, agent=cfg["config_id"], algo=algo, stack_k=cfg["stack_k"],
               gap=gap, seed=seed, env_steps=model.num_timesteps,
               n_params=sum(p.numel() for p in model.policy.parameters()),
               success_rate=sum(ctx) / 4, **{f"ctx{i}": s for i, s in enumerate(ctx)},
               steps_to_solved=next((n for n, s in history if s >= SOLVED), -1),
               wall_s=round(time.time() - t0, 1), run_name=spec.run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"{spec.run_name}: success={row['success_rate']:.2f} solved_at={row['steps_to_solved']} "
          f"params={row['n_params']} {row['wall_s']}s", flush=True)
    return row


def build_queue(stage: str, mode: str, seed: int = GATE_SEED_MIN,
                agent: str | None = None) -> list[tuple[str, int, int]]:
    """Seed-major order, so an interrupted sweep leaves complete ladders behind."""
    seeds = MAIN_SEEDS if stage == "claim" else (seed,)
    agents = AGENTS if mode == "passive" else ACTIVE_AGENTS
    agents = tuple(a for a in agents if agent in (None, a))
    return [(a, g, s) for s in seeds for a in agents
            for g in load_config(f"configs/{a}.yaml")["rungs"][mode]]


def sweep(args: argparse.Namespace) -> int:
    queue = build_queue(args.stage, args.mode, args.seed, args.agent)
    if args.dry_run:
        for a, g, s in queue:
            print(f"{a} d={g} seed={s}")
        print(f"{len(queue)} runs (dry run)")
        return 0
    for _, _, s in queue:
        check_stage(args.stage, s)
    for i, (a, g, s) in enumerate(queue, 1):
        if (a, g, s) in finished(csv_path(args.output_dir, args.stage, args.mode)):
            continue
        print(f"[{i}/{len(queue)}]", end=" ", flush=True)
        rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "Training.memory_control", "run",
                             "--config", f"configs/{a}.yaml", "--gap", str(g), "--seed", str(s),
                             "--mode", args.mode, "--stage", args.stage,
                             "--output-dir", args.output_dir]).returncode
        if rc:
            print(f"failed: {a} d={g} seed={s}; re-run to resume")
            return rc
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r, s = sub.add_parser("run"), sub.add_parser("sweep")
    for q in (r, s):
        q.add_argument("--mode", choices=("passive", "active"), default="passive")
        q.add_argument("--stage", choices=tuple(STAGE_DIR), default="gate")
        q.add_argument("--output-dir", default="results/csv")
        q.add_argument("--seed", type=int, default=GATE_SEED_MIN)
    r.add_argument("--config", required=True)
    r.add_argument("--gap", type=int, required=True)
    r.add_argument("--total-steps", type=int, default=None)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--agent", choices=AGENTS, help="one agent only, to split work over processes")
    args = p.parse_args()
    if args.cmd == "sweep":
        return sweep(args)
    run_one(load_config(args.config), args.gap, args.seed, args.mode, args.stage,
            args.output_dir, args.total_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
