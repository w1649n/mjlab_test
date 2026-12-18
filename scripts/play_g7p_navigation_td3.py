"""Watch or evaluate a TD3 checkpoint of G7P goal navigation.

  uv run python scripts/play_g7p_navigation_td3.py \
    --checkpoint logs/td3/g7p_navigation/<run>/model_<step>.pt
  uv run python scripts/play_g7p_navigation_td3.py --checkpoint ... --episodes 1000

With ``--episodes`` nothing is shown: that many episodes run without exploration noise
and their outcomes are printed. ``--onnx`` also writes the actor next to the
checkpoint ("obs" [N, obs_dim] -> "actions" [N, 2]).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import cast

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.navigation.navigation_env_cfg import g7p_navigation_env_cfg
from mjlab.tasks.navigation.td3 import Actor, Collector
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

OUTCOMES = ("goal_reached", "collision", "tipped", "time_out")


def load_actor(path: Path, device: str) -> tuple[Actor, int]:
  """The actor of a checkpoint and the number of steps it holds an action for."""
  checkpoint = torch.load(path, map_location=device, weights_only=True)
  actor = Actor(
    checkpoint["obs_dim"], checkpoint["action_dim"], tuple(checkpoint["hidden_dims"])
  )
  actor.load_state_dict(checkpoint["actor"])
  return actor.to(device).eval(), checkpoint.get("action_repeat", 1)


@torch.no_grad()
def evaluate(
  env: ManagerBasedRlEnv, actor: Actor, action_repeat: int, episodes: int
) -> dict[str, float]:
  """Run ``episodes`` episodes and return the share of each outcome.

  Stopping as soon as enough episodes have ended would favor short ones. So every
  environment contributes the same number of episodes, its first ones.
  """
  per_env = -(-episodes // env.num_envs)
  collector = Collector(env, OUTCOMES, action_repeat)
  finished = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  counts = torch.zeros(len(OUTCOMES), device=env.device)
  steps = torch.zeros((), device=env.device)
  while (finished < per_env).any():
    collector.step(actor(collector.obs))
    env_ids, outcome, length, _ = collector.pop_episodes()
    counted = finished[env_ids] < per_env
    counts += torch.nn.functional.one_hot(outcome[counted], len(OUTCOMES)).sum(dim=0)
    steps += length[counted].sum()
    finished.index_add_(0, env_ids, torch.ones_like(env_ids))
  total = counts.sum()
  result = {name: (counts[i] / total).item() for i, name in enumerate(OUTCOMES)}
  result["episodes"] = total.item()
  result["mean_episode_s"] = (steps / total).item() * env.step_dt
  return result


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--episodes", type=int, default=0)
  parser.add_argument("--num-envs", type=int)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="auto")
  parser.add_argument("--onnx", action="store_true")
  args = parser.parse_args()

  actor, action_repeat = load_actor(args.checkpoint, args.device)
  if args.onnx:
    path = args.checkpoint.with_suffix(".onnx")
    obs_dim = actor.layer_1.in_features
    torch.onnx.export(
      actor,
      (torch.zeros(1, obs_dim, device=args.device),),
      str(path),
      input_names=["obs"],
      output_names=["actions"],
      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
      opset_version=17,
      dynamo=False,
    )
    print(f"written: {path}")

  env_cfg = g7p_navigation_env_cfg(play=True)
  env_cfg.seed = args.seed
  if args.episodes > 0:
    env_cfg.scene.num_envs = args.num_envs or 256
    env_cfg.auto_reset = False
    env = ManagerBasedRlEnv(env_cfg, device=args.device)
    results = evaluate(env, actor, action_repeat, args.episodes)
    for name, value in results.items():
      print(f"{name:>15s}: {value:.3f}")
    env.close()
    return

  env_cfg.scene.num_envs = args.num_envs or 1
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device=args.device))

  held = torch.zeros(env.num_envs, 2, device=args.device)
  calls = 0

  def policy(obs: torch.Tensor) -> torch.Tensor:
    # Decide every ``action_repeat`` steps and hold the action in between. The
    # wrapper hands over all observation groups, indexed by name.
    nonlocal held, calls
    if calls % action_repeat == 0:
      with torch.no_grad():
        held = actor(cast("dict[str, torch.Tensor]", obs)["actor"])
    calls += 1
    return held

  viewer = args.viewer
  if viewer == "auto":
    has_display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    viewer = "native" if has_display else "viser"
  if viewer == "native":
    NativeMujocoViewer(env, policy).run()
  else:
    ViserPlayViewer(env, policy).run()
  env.close()


if __name__ == "__main__":
  main()
