"""Tests for the G23 two-leg stand (handstand) tasks."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.handstand import mdp
from mjlab.tasks.handstand.config.g23.env_cfgs import syncai_g23_handstand_env_cfg
from mjlab.tasks.handstand.handstand_env_cfg import NOSE_UP_GRAVITY
from mjlab.tasks.registry import list_tasks


@pytest.fixture(scope="module")
def env():
  cfg = syncai_g23_handstand_env_cfg(play=True)
  cfg.scene.num_envs = 2
  cfg.events["reset_base"].params["pose_range"] = {}
  cfg.events["reset_base"].params["velocity_range"] = {}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def _pitch_nose_up(env: ManagerBasedRlEnv, angle: float, yaw: float) -> None:
  """Pitch the robot's nose up by ``angle`` after turning it to ``yaw``."""
  env.reset()
  robot = env.scene["robot"]
  # q = q_yaw * q_pitch, with a negative pitch about y raising the nose.
  cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
  cp, sp = math.cos(-angle / 2), math.sin(-angle / 2)
  quat = torch.tensor([cy * cp, -sy * sp, cy * sp, sy * cp], device=env.device)
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 2] = 1.0
  pose[:, 3:] = quat
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()


def test_tasks_are_registered() -> None:
  tasks = list_tasks()
  for suffix in ("Flat", "Front-Flat", "Rough"):
    assert f"Mjlab-Handstand-{suffix}-SyncAI-G23" in tasks


def test_curriculum_starts_easy_and_play_allows_keyboard_commands() -> None:
  train = syncai_g23_handstand_env_cfg()
  assert "stand_difficulty" in train.curriculum
  twist = train.commands["twist"]
  assert isinstance(twist, mdp.UniformVelocityCommandCfg)
  assert twist.ranges.lin_vel_x == (0.0, 0.0)
  play = syncai_g23_handstand_env_cfg(play=True)
  assert not play.curriculum
  assert "push_robot" not in play.events
  twist = play.commands["twist"]
  assert isinstance(twist, mdp.UniformVelocityCommandCfg)
  assert twist.rel_standing_envs == 1.0
  assert twist.ranges.lin_vel_x == (-0.5, 0.5)


def test_actor_observation_matches_reference(env) -> None:
  obs, _ = env.reset()
  # Angular velocity, gravity, command (3 each) and 12 joint positions,
  # velocities and actions: the reference's 45-D observation.
  assert obs["actor"].shape == (2, 45)


def test_vertical_pose_is_aligned_and_keeps_its_facing(env) -> None:
  yaw = 0.7
  _pitch_nose_up(env, 0.0, yaw)
  assert mdp.gravity_alignment(env, NOSE_UP_GRAVITY).tolist() == pytest.approx(
    [0.5, 0.5], abs=1e-4
  )
  assert mdp.facing_yaw(env, NOSE_UP_GRAVITY).tolist() == pytest.approx(
    [yaw, yaw], abs=1e-4
  )
  _pitch_nose_up(env, math.pi / 2, yaw)
  assert mdp.gravity_alignment(env, NOSE_UP_GRAVITY).tolist() == pytest.approx(
    [1.0, 1.0], abs=1e-4
  )
  assert mdp.facing_yaw(env, NOSE_UP_GRAVITY).tolist() == pytest.approx(
    [yaw, yaw], abs=1e-4
  )
  assert not mdp.flipped_over(env, max_gravity_z=0.5).any()


def test_rollout_runs(env) -> None:
  env.reset()
  actions = torch.zeros(2, env.action_manager.total_action_dim, device=env.device)
  for _ in range(10):
    _, reward, *_ = env.step(actions)
    assert torch.isfinite(reward).all()


def test_resumed_curriculum_waits_a_full_window_before_updating() -> None:
  cfg = syncai_g23_handstand_env_cfg()
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    manager = env.curriculum_manager
    term_cfg = manager._term_cfgs[manager._term_names.index("stand_difficulty")]
    term = term_cfg.func
    term.load_state_dict({"level": 5, "last_rate": 0.9})
    # A resumed run restores the step counter; early resets are all failures.
    env.common_step_counter = 10**6
    params = {**term_cfg.params, "min_episodes": 1}
    term(env, torch.arange(4, device=env.device), **params)
    assert term.state_dict()["level"] == 5
  finally:
    env.close()
