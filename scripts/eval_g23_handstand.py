"""Evaluate a G23 handstand checkpoint headless and record a demo video.

Groups of environments run the play configuration for ``--duration`` seconds:

* ``push_<F>``: zero command; horizontal torso pushes of F newtons in a random
  direction for 0.12 s at 6, 10 and 14 s.
* ``cmd_<name>``: a velocity command from 5 s on, no pushes.

Environment 0 is a demo filmed for the video: it stands up, takes 60 N pushes at
6 and 10 s, walks forward from 13 s and turns from 17 s.

The stand pose is: torso within ~25 deg of vertical (``g . g_target > 0.9``) and
no lifted foot on the ground. Writes a JSON summary and prints a table.

With ``--terrain`` the groups ``<terrain>_L<n>`` instead start on the center
platform of a slope or stair tile of level n (1-based; stairs n cm, slopes 1-15
deg over levels 1-10), walk forward at 0.3 m/s from 3 s, which takes them across
the slope or stairs, and take a 60 N push at 10 s. The demo starts on stairs
going up at level 7.

Run with MUJOCO_GL=egl for the video:
  MUJOCO_GL=egl uv run python scripts/eval_g23_handstand.py --checkpoint <pt>
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import mediapy as media
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.handstand import mdp
from mjlab.tasks.handstand.config.g23.env_cfgs import (
  syncai_g23_handstand_env_cfg,
  syncai_g23_handstand_rough_env_cfg,
)
from mjlab.tasks.handstand.handstand_env_cfg import NOSE_UP_GRAVITY
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

TASK_ID = "Mjlab-Handstand-Flat-SyncAI-G23"
PUSH_FORCES = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
PUSH_TIMES = (6.0, 10.0, 14.0)
PUSH_DURATION = 0.12
COMMANDS = {
  "forward_0.3": (0.3, 0.0, 0.0),
  "backward_0.3": (-0.3, 0.0, 0.0),
  "left_0.2": (0.0, 0.2, 0.0),
  "turn_0.5": (0.0, 0.0, 0.5),
}
COMMAND_START = 5.0
REACH_DEADLINE = 5.0
DEMO_PUSHES = ((6.0, 60.0), (10.0, 60.0))
DEMO_COMMANDS = ((13.0, (0.3, 0.0, 0.0)), (17.0, (0.0, 0.0, 0.5)))
TERRAIN_TYPES = ("slope_down", "slope_up", "stairs_down", "stairs_up")
TERRAIN_LEVELS = (0, 3, 6, 9)  # Rows, 0-based.
TERRAIN_COMMAND = (0.3, 0.0, 0.0)
TERRAIN_COMMAND_START = 3.0
TERRAIN_PUSH = (10.0, 60.0)
TERRAIN_DEMO = ("stairs_up", 6)
LIFTED_LEG_JOINTS = (r"FL_.*_joint", r"FR_.*_joint")
LIFTED_SITES = ("FL", "FR")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--per-group", type=int, default=32)
  parser.add_argument("--duration", type=float, default=20.0)
  parser.add_argument("--out", default=None, help="JSON path (default: by ckpt)")
  parser.add_argument("--video", default=None, help="MP4 path (default: by ckpt)")
  parser.add_argument("--no-video", action="store_true")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--terrain", action="store_true", help="Slope/stair groups")
  args = parser.parse_args()

  ckpt = Path(args.checkpoint)
  tag = f"eval_{'terrain_' if args.terrain else ''}{ckpt.stem}"
  out_path = Path(args.out) if args.out else ckpt.with_name(f"{tag}.json")
  video_path = Path(args.video) if args.video else ckpt.with_name(f"{tag}.mp4")
  torch.manual_seed(args.seed)
  device = "cuda" if torch.cuda.is_available() else "cpu"

  groups = ["demo"]
  if args.terrain:
    for kind in TERRAIN_TYPES:
      for level in TERRAIN_LEVELS:
        groups += [f"{kind}_L{level + 1}"] * args.per_group
  else:
    for force in PUSH_FORCES:
      groups += [f"push_{force:g}"] * args.per_group
    for name in COMMANDS:
      groups += [f"cmd_{name}"] * args.per_group
  num_envs = len(groups)
  group_names = list(dict.fromkeys(groups))
  group_idx = torch.tensor([group_names.index(g) for g in groups], device=device)

  if args.terrain:
    cfg = syncai_g23_handstand_rough_env_cfg(play=True)
  else:
    cfg = syncai_g23_handstand_env_cfg(play=True)
  cfg.scene.num_envs = num_envs
  # Keep neighbours out of the demo camera.
  cfg.scene.env_spacing = 6.0
  cfg.seed = args.seed
  render_mode = None if args.no_video else "rgb_array"
  env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
  agent_cfg = load_rl_cfg(TASK_ID)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK_ID)
  assert runner_cls is not None
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  if args.terrain:
    # Put each env on the center platform of its group's tile.
    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None
    assert terrain.env_origins is not None
    for i, g in enumerate(groups):
      if g == "demo":
        kind, level = TERRAIN_DEMO
      else:
        kind, level_str = g.rsplit("_L", 1)
        level = int(level_str) - 1
      terrain.terrain_levels[i] = level
      terrain.terrain_types[i] = TERRAIN_TYPES.index(kind)
    terrain.env_origins[:] = terrain.terrain_origins[
      terrain.terrain_levels, terrain.terrain_types
    ]
    env.reset()

  robot = env.scene["robot"]
  torso_ids, _ = robot.find_bodies("TORSO")
  lifted_joint_ids, _ = robot.find_joints(LIFTED_LEG_JOINTS)
  lifted_site_ids, _ = robot.find_sites(LIFTED_SITES)
  twist = env.command_manager.get_term("twist")
  assert isinstance(twist, UniformVelocityCommand)

  # Per-env schedules.
  pushes: list[tuple[int, int, float]] = []  # (env, step, force)
  commands: list[tuple[int, int, tuple[float, float, float]]] = []
  dt = env.step_dt
  for i, g in enumerate(groups):
    if args.terrain:
      commands.append((i, round(TERRAIN_COMMAND_START / dt), TERRAIN_COMMAND))
      pushes.append((i, round(TERRAIN_PUSH[0] / dt), TERRAIN_PUSH[1]))
    elif g == "demo":
      pushes += [(i, round(t / dt), f) for t, f in DEMO_PUSHES]
      commands += [(i, round(t / dt), c) for t, c in DEMO_COMMANDS]
    elif g.startswith("push_"):
      force = float(g.split("_")[1])
      if force > 0:
        pushes += [(i, round(t / dt), force) for t in PUSH_TIMES]
    else:
      commands.append((i, round(COMMAND_START / dt), COMMANDS[g[4:]]))
  push_at: dict[int, list[tuple[int, float]]] = {}
  for i, step, force in pushes:
    push_at.setdefault(step, []).append((i, force))
  command_at: dict[int, list[tuple[int, tuple[float, float, float]]]] = {}
  for i, step, cmd in commands:
    command_at.setdefault(step, []).append((i, cmd))
  push_steps = max(1, round(PUSH_DURATION / dt))
  release_at: dict[int, list[int]] = {}

  num_steps = round(args.duration / dt)
  reach_step = round(REACH_DEADLINE / dt)
  alive = torch.ones(num_envs, dtype=torch.bool, device=device)
  fell_step = torch.full((num_envs,), num_steps, device=device)
  first_stand = torch.full((num_envs,), -1, device=device)
  stand_count = torch.zeros(num_envs, device=device)
  eval_count = torch.zeros(num_envs, device=device)
  joint_vel_sq = torch.zeros(num_envs, device=device)
  joint_vel_n = torch.zeros(num_envs, device=device)
  foot_height_sum = torch.zeros(num_envs, device=device)
  track_err_sum = torch.zeros(num_envs, device=device)
  track_n = torch.zeros(num_envs, device=device)
  current_cmd = torch.zeros(num_envs, 3, device=device)
  frames: list[np.ndarray] = []

  obs = wrapped.get_observations()
  for step in range(num_steps):
    for i, cmd in command_at.get(step, []):
      twist.set_manual_command(i, cmd)
      current_cmd[i] = torch.tensor(cmd, device=device)
    if step in push_at:
      ids = torch.tensor([i for i, _ in push_at[step]], device=device)
      mag = torch.tensor([f for _, f in push_at[step]], device=device)
      angle = torch.rand(len(ids), device=device) * 2 * math.pi
      force = torch.zeros(len(ids), 1, 3, device=device)
      force[:, 0, 0] = mag * torch.cos(angle)
      force[:, 0, 1] = mag * torch.sin(angle)
      robot.write_external_wrench_to_sim(
        force, torch.zeros_like(force), env_ids=ids, body_ids=torso_ids
      )
      release_at.setdefault(step + push_steps, []).extend(ids.tolist())
    if step in release_at:
      ids = torch.tensor(release_at.pop(step), device=device)
      zeros = torch.zeros(len(ids), 1, 3, device=device)
      robot.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=torso_ids)

    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, extras = wrapped.step(actions)
    if render_mode is not None and step % 2 == 0:
      frame = env.render()
      if frame is not None:
        frames.append(frame)

    time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
    fell = dones.bool() & ~time_outs & alive
    fell_step[fell] = step
    alive &= ~fell

    standing = mdp.in_stand_pose(env, NOSE_UP_GRAVITY, "lifted_feet_contact", 0.9)
    standing &= alive
    newly = standing & (first_stand < 0)
    first_stand[newly] = step
    if step >= reach_step:
      eval_count += 1.0
      stand_count += standing.float()
      vel = robot.data.joint_vel[:, lifted_joint_ids]
      joint_vel_sq += torch.where(standing, vel.square().mean(-1), 0.0)
      joint_vel_n += standing.float()
      height = robot.data.site_pos_w[:, lifted_site_ids, 2].mean(-1)
      foot_height_sum += torch.where(standing, height, 0.0)
      if step >= round((COMMAND_START + 1.0) / dt):
        yaw = mdp.facing_yaw(env, NOSE_UP_GRAVITY)
        vel_w = robot.data.root_link_lin_vel_w
        vx = torch.cos(yaw) * vel_w[:, 0] + torch.sin(yaw) * vel_w[:, 1]
        vy = -torch.sin(yaw) * vel_w[:, 0] + torch.cos(yaw) * vel_w[:, 1]
        wz = robot.data.root_link_ang_vel_w[:, 2]
        err = (
          (current_cmd[:, 0] - vx).square()
          + (current_cmd[:, 1] - vy).square()
          + (current_cmd[:, 2] - wz).square()
        ).sqrt()
        track_err_sum += torch.where(standing, err, 0.0)
        track_n += standing.float()

  summary: dict[str, dict[str, float]] = {}
  for gi, name in enumerate(group_names):
    m = group_idx == gi
    n = int(m.sum())
    reached = (first_stand[m] >= 0) & (first_stand[m] <= reach_step)
    jv_n = joint_vel_n[m].sum().clamp(min=1)
    summary[name] = {
      "n": n,
      "reach_rate": reached.float().mean().item(),
      "reach_time_s": (first_stand[m][first_stand[m] >= 0].float().mean() * dt).item()
      if (first_stand[m] >= 0).any()
      else float("nan"),
      "fall_rate": (fell_step[m] < num_steps).float().mean().item(),
      "stand_frac": (stand_count[m].sum() / eval_count[m].sum().clamp(min=1)).item(),
      "lifted_joint_vel_rms": (joint_vel_sq[m].sum() / jv_n).sqrt().item(),
      "lifted_foot_height": (foot_height_sum[m].sum() / jv_n).item(),
      "track_err": (track_err_sum[m].sum() / track_n[m].sum().clamp(min=1)).item()
      if name.startswith("cmd_")
      else float("nan"),
    }

  result = {"checkpoint": str(ckpt), "duration_s": args.duration, "groups": summary}
  out_path.write_text(json.dumps(result, indent=2))
  header = (
    f"{'group':<18}{'n':>4}{'reach':>7}{'t_reach':>8}{'fall':>6}{'stand':>7}"
    f"{'legvel':>8}{'foot_h':>8}{'trk_err':>8}"
  )
  print(header)
  for name, s in summary.items():
    print(
      f"{name:<18}{s['n']:>4}{s['reach_rate']:>7.2f}{s['reach_time_s']:>8.2f}"
      f"{s['fall_rate']:>6.2f}{s['stand_frac']:>7.2f}"
      f"{s['lifted_joint_vel_rms']:>8.3f}{s['lifted_foot_height']:>8.3f}"
      f"{s['track_err']:>8.3f}"
    )
  print(f"[INFO] Wrote {out_path}")
  if frames:
    media.write_video(str(video_path), frames, fps=round(1 / (2 * dt)))
    print(f"[INFO] Wrote {video_path}")
    # Contact sheet of the demo: 2 rows of key moments.
    times = (1.0, 3.0, 5.0, 6.2, 8.0, 10.2, 12.0, 14.0, 16.0, 19.0)
    picks = [frames[min(round(t / (2 * dt)), len(frames) - 1)] for t in times]
    picks = [f[::2, ::2] for f in picks]
    row = len(picks) // 2
    sheet = np.concatenate(
      [np.concatenate(picks[:row], axis=1), np.concatenate(picks[row:], axis=1)],
      axis=0,
    )
    sheet_path = video_path.with_suffix(".png")
    media.write_image(str(sheet_path), sheet)
    print(f"[INFO] Wrote {sheet_path} (t = {', '.join(f'{t:g}' for t in times)} s)")
  env.close()


if __name__ == "__main__":
  main()
