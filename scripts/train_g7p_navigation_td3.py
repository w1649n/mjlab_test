"""Train G7P goal navigation with TD3, as in DRL-robot-navigation.

  uv run python scripts/train_g7p_navigation_td3.py
  uv run python scripts/train_g7p_navigation_td3.py --steps 60000 --run-name long

Writes checkpoints, the settings and TensorBoard logs to
``logs/td3/g7p_navigation/<time>``. Watch or evaluate a checkpoint with
``scripts/play_g7p_navigation_td3.py``.

One step is one decision of every environment, followed by ``--updates-per-step``
gradient updates. By default a decision is one environment step, so the policy runs at
the 20 Hz of the robot's Nav2 controller. The updates matter more than the data: with
half of them per second of driving, the policy learned to avoid obstacles but
not to drive to the goal.

Exploration follows DRL-robot-navigation: Gaussian noise on the action whose standard
deviation falls from ``--noise-start`` to ``--noise-end``. Its trick of forcing random
actions near obstacles is left out.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.navigation.mdp import GoalCommand
from mjlab.tasks.navigation.navigation_env_cfg import g7p_navigation_env_cfg
from mjlab.tasks.navigation.td3 import Collector, ReplayBuffer, Td3, Td3Cfg
from mjlab.utils.os import dump_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ("goal_reached", "collision", "tipped", "time_out")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--steps", type=int, default=40_000, help="Decisions per env.")
  parser.add_argument(
    "--action-repeat",
    type=int,
    default=1,
    help="Environment steps (0.05 s) an action is held for. 1 decides at 20 Hz, "
    "like the robot's Nav2 controller.",
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--random-steps", type=int, default=100)
  parser.add_argument("--updates-per-step", type=int, default=8)
  parser.add_argument("--noise-start", type=float, default=1.0)
  parser.add_argument("--noise-end", type=float, default=0.1)
  parser.add_argument("--noise-decay-steps", type=int, help="Default: half of --steps.")
  parser.add_argument("--discount", type=float, default=Td3Cfg.discount)
  parser.add_argument("--batch-size", type=int, default=Td3Cfg.batch_size)
  parser.add_argument("--learning-rate", type=float, default=Td3Cfg.learning_rate)
  parser.add_argument("--save-interval", type=int, default=5000)
  parser.add_argument("--log-interval", type=int, default=500)
  parser.add_argument("--run-name", default="")
  parser.add_argument(
    "--goal-progress-weight",
    type=float,
    help="Weight of the reward for approaching the goal. 0 leaves only the rewards of "
    "DRL-robot-navigation.",
  )
  args = parser.parse_args()

  torch.manual_seed(args.seed)
  env_cfg = g7p_navigation_env_cfg()
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  # Without it, the observation after a time-out would belong to the next episode.
  env_cfg.auto_reset = False
  if args.goal_progress_weight is not None:
    env_cfg.rewards["goal_progress"].weight = args.goal_progress_weight
  td3_cfg = Td3Cfg(
    discount=args.discount,
    batch_size=args.batch_size,
    learning_rate=args.learning_rate,
  )

  name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.run_name:
    name += f"_{args.run_name}"
  log_dir = REPO_ROOT / "logs" / "td3" / "g7p_navigation" / name
  (log_dir / "params").mkdir(parents=True)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  settings = {"td3": asdict(td3_cfg), "train": vars(args)}
  (log_dir / "params" / "agent.json").write_text(json.dumps(settings, indent=2) + "\n")
  writer = SummaryWriter(str(log_dir))

  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  collector = Collector(env, OUTCOMES, args.action_repeat, td3_cfg.discount)
  goal = env.command_manager.get_term("goal")
  assert isinstance(goal, GoalCommand)
  obs_dim, action_dim = collector.obs.shape[1], env.action_manager.total_action_dim
  agent = Td3(obs_dim, action_dim, td3_cfg, args.device)
  buffer = ReplayBuffer(td3_cfg.buffer_size, obs_dim, action_dim, args.device)

  def save(step: int) -> None:
    checkpoint = {
      **agent.state_dict(),
      "step": step,
      "obs_dim": obs_dim,
      "action_dim": action_dim,
      "hidden_dims": td3_cfg.hidden_dims,
      "action_repeat": args.action_repeat,
    }
    torch.save(checkpoint, log_dir / f"model_{step}.pt")

  returns: deque[float] = deque(maxlen=1000)
  lengths: deque[float] = deque(maxlen=1000)
  outcomes: deque[int] = deque(maxlen=1000)
  decay_steps = args.noise_decay_steps or args.steps // 2
  info: dict[str, float] = {}
  start = time.time()

  for step in range(1, args.steps + 1):
    fraction = min(step / decay_steps, 1.0)
    noise_std = args.noise_start + fraction * (args.noise_end - args.noise_start)
    obs = collector.obs
    if step <= args.random_steps:
      action = torch.empty(env.num_envs, action_dim, device=env.device).uniform_(-1, 1)
    else:
      action = agent.act(obs, noise_std)
    next_obs, reward, bootstrap = collector.step(action)
    buffer.add(obs, action, reward, next_obs, bootstrap)

    _, outcome, length, total = collector.pop_episodes()
    outcomes.extend(outcome.tolist())
    lengths.extend(length.tolist())
    returns.extend(total.tolist())

    if step > args.random_steps:
      for _ in range(args.updates_per_step):
        info.update(agent.update(buffer))

    if step % args.log_interval == 0 and outcomes:
      rates = {n: outcomes.count(i) / len(outcomes) for i, n in enumerate(OUTCOMES)}
      mean_return = sum(returns) / len(returns)
      writer.add_scalar("Episode/return", mean_return, step)
      writer.add_scalar("Episode/length", sum(lengths) / len(lengths), step)
      for name, rate in rates.items():
        writer.add_scalar(f"Outcome/{name}", rate, step)
      for key, value in info.items():
        writer.add_scalar(f"Loss/{key}", value, step)
      writer.add_scalar("Train/noise_std", noise_std, step)
      writer.add_scalar("Train/max_goal_distance", goal.max_goal_distance, step)
      speed = step * env.num_envs * args.action_repeat / (time.time() - start)
      print(
        f"step {step:6d}  return {mean_return:7.1f}  goal {rates['goal_reached']:.2f}"
        f"  collision {rates['collision']:.2f}  time_out {rates['time_out']:.2f}"
        f"  q {info.get('q', 0.0):6.1f}  noise {noise_std:.2f}"
        f"  goal<={goal.max_goal_distance:.1f}m  {speed:.0f} steps/s",
        flush=True,
      )
    if step % args.save_interval == 0 or step == args.steps:
      save(step)

  writer.close()
  env.close()
  print(f"written: {log_dir}")


if __name__ == "__main__":
  main()
