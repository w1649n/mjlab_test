"""Tests for the G7P goal-navigation task and its TD3 trainer."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.navigation import mdp
from mjlab.tasks.navigation.navigation_env_cfg import g7p_navigation_env_cfg
from mjlab.tasks.navigation.td3 import Collector, ReplayBuffer, Td3, Td3Cfg


@pytest.fixture(scope="module")
def env():
  cfg = g7p_navigation_env_cfg(play=True)
  cfg.scene.num_envs = 4
  cfg.auto_reset = False
  cfg.events["reset_base"].params["pose_range"] = {}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def _place(env: ManagerBasedRlEnv) -> mdp.GoalCommand:
  """One obstacle 2 m ahead and to the left, walls 3 m away, robot facing +x."""
  env.reset()
  goal = env.command_manager.get_term("goal")
  assert isinstance(goal, mdp.GoalCommand)
  origin = env.scene.env_origins[:, :2]
  goal.arena_min[:] = origin - 3.0
  goal.arena_max[:] = origin + 3.0
  goal.active[:] = False
  goal.active[:, 0] = True
  goal.center[:, 0] = origin + torch.tensor([2.0, 2.0], device=env.device)
  goal.radius[:, 0] = 0.5
  goal.goal[:] = origin + torch.tensor([0.0, -2.0], device=env.device)
  goal.previous_distance = goal.goal_polar()[0]
  return goal


def test_lidars_sit_on_the_robot_as_in_its_model() -> None:
  model = g7p.get_spec().compile()
  for name, (x, y, z, yaw) in g7p.LIDAR_MOUNTS.items():
    site = model.site(f"lidar_{name}")
    assert site.pos.tolist() == pytest.approx([x, y, z])
    assert site.quat.tolist() == pytest.approx(
      [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], abs=1e-5
    )
  assert model.site("barcode_reader").pos.tolist() == pytest.approx(
    g7p.BARCODE_READER_POS
  )


def test_scan_merges_both_lidars_in_the_base_frame(env) -> None:
  goal = _place(env)
  points, echo = goal.echoes()
  # Each lidar sees 130 degrees to either side of the corner it looks out of, so
  # only the two together see all around the robot.
  bearing = torch.atan2(points[0, :, 1], points[0, :, 0])[echo[0]]
  assert torch.histc(bearing, bins=36, min=-math.pi, max=math.pi).min() > 0
  per_lidar = points.shape[1] // 2
  front = points[0, :per_lidar][echo[0, :per_lidar]]
  assert not ((front[:, 0] < -0.5) & (front[:, 1] < -0.5)).any()
  # Every echo lies on a wall or on the obstacle.
  on_wall = ((points[0].abs() - 3.0).abs() < 1e-3).any(dim=-1)
  center = torch.tensor([2.0, 2.0], device=env.device)
  on_obstacle = ((points[0] - center).norm(dim=-1) - 0.5).abs() < 1e-3
  assert (on_wall | on_obstacle)[echo[0]].all()

  # Sector 0 is on the right, the last one on the left. Ranges count from the base
  # frame's origin, not from a lidar.
  scan = goal.scan()
  assert scan.shape == (4, 20)
  assert scan[0, 0].item() == pytest.approx(3.0, abs=0.02)
  assert scan[0, 19].item() == pytest.approx(3.0, abs=0.02)
  assert scan[0, 15].item() == pytest.approx(math.hypot(2.0, 2.0) - 0.5, abs=0.02)
  assert scan[0, 5].item() > 2.9


def test_goal_bearing_is_positive_to_the_left(env) -> None:
  goal = _place(env)
  distance, bearing = goal.goal_polar()
  assert distance[0].item() == pytest.approx(2.0, abs=0.01)
  assert bearing[0].item() == pytest.approx(-math.pi / 2, abs=0.01)


def test_clearance_is_measured_from_the_outline(env) -> None:
  goal = _place(env)
  length, width = g7p.FOOTPRINT
  # The obstacle at (2, 2) is nearest to the front left corner.
  corner = math.hypot(2.0 - length / 2, 2.0 - width / 2) - 0.5
  assert goal.clearance()[0].item() == pytest.approx(corner, abs=0.01)
  goal.active[:] = False
  assert goal.clearance()[0].item() == pytest.approx(3.0 - length / 2, abs=0.01)
  goal.active[:, 0] = True
  origin = env.scene.env_origins[:, :2]
  goal.center[:, 0] = origin + torch.tensor([0.0, 1.0], device=env.device)
  assert goal.clearance()[0].item() == pytest.approx(1.0 - width / 2 - 0.5, abs=0.01)


def test_reset_leaves_start_and_goal_free(env) -> None:
  for _ in range(20):
    env.reset()
    goal = env.command_manager.get_term("goal")
    assert isinstance(goal, mdp.GoalCommand)
    assert (goal.clearance() > 0.3).all()
    gap = (goal.center - goal.goal[:, None]).norm(dim=-1) - goal.radius
    assert (gap[goal.active] > goal.cfg.goal_clearance).all()
    assert ((goal.goal > goal.arena_min) & (goal.goal < goal.arena_max)).all()


def test_full_forward_action_drives_straight_at_the_speed_limit(env) -> None:
  _place(env)
  action = torch.tensor([[1.0, 0.0]], device=env.device).repeat(4, 1)
  for _ in range(60):
    obs, reward, terminated, _, _ = env.step(action)
  assert not terminated.any()
  robot = env.scene["robot"]
  velocity = robot.data.root_link_lin_vel_b[:, 0]
  torch.testing.assert_close(
    velocity, torch.full_like(velocity, g7p.MAX_VELOCITY[0]), atol=0.05, rtol=0.0
  )
  assert robot.data.heading_w.abs().max() < 0.05
  # Last two observations: the smoothed command as a fraction of its limits.
  expected = torch.tensor([1.0, 0.0], device=env.device).expand(4, 2)
  torch.testing.assert_close(obs["actor"][:, -2:], expected, atol=1e-5, rtol=0.0)
  # Nothing within 1 m, not turning: the reward for driving is left, and the goal
  # (at 2 m to the right, 60 steps ago) is slowly left behind.
  progress = env.reward_manager._step_reward[:, 3]
  assert (reward > 0.0).all() and (reward < 0.25).all()
  torch.testing.assert_close(reward - 0.25, progress, atol=1e-4, rtol=0.0)


def test_smoother_and_wheel_commands_run_at_the_robot_s_rates(env) -> None:
  assert env.step_dt == pytest.approx(1.0 / g7p.CONTROL_RATE)
  _place(env)
  twist = env.action_manager.get_term("twist")
  assert isinstance(twist, mdp.SwerveTwistAction)
  action = torch.tensor([[1.0, 0.0]], device=env.device).repeat(4, 1)
  speeds = []
  for _ in range(20):
    env.step(action)
    speeds.append(twist.smoothed[:, 0].clone())
  # The smoother steps two or three times per command to the wheels ...
  per_tick = g7p.MAX_ACCEL[0] / g7p.SMOOTHER_RATE
  ticks = torch.stack(speeds).diff(dim=0) / per_tick
  assert set(ticks.round().flatten().tolist()) == {2.0, 3.0}
  # ... which adds up to its acceleration limit: 1 s after the start.
  expected = torch.full_like(speeds[-1], g7p.MAX_ACCEL[0])
  torch.testing.assert_close(speeds[-1], expected, atol=per_tick + 1e-6, rtol=0.0)


def test_arriving_and_colliding_end_the_episode_with_their_rewards(env) -> None:
  goal = _place(env)
  origin = env.scene.env_origins[:, :2]
  goal.goal[0] = origin[0] + torch.tensor([0.2, 0.0], device=env.device)
  goal.center[1, 0] = origin[1] + torch.tensor([0.6, 0.0], device=env.device)
  goal.previous_distance = goal.goal_polar()[0]
  _, reward, terminated, timed_out, _ = env.step(-torch.ones(4, 2, device=env.device))
  assert terminated.tolist() == [True, True, False, False]
  assert not timed_out.any()
  assert reward[0] > 99.0
  assert reward[1] < -99.0


def test_collector_ends_a_transition_with_its_episode(env) -> None:
  outcomes = ("goal_reached", "collision", "tipped", "time_out")
  collector = Collector(env, outcomes, action_repeat=4, discount=0.9)
  goal = _place(env)
  origin = env.scene.env_origins[:, :2]
  goal.goal[0] = origin[0] + torch.tensor([0.2, 0.0], device=env.device)
  goal.previous_distance = goal.goal_polar()[0]
  next_obs, reward, bootstrap = collector.step(-torch.ones(4, 2, device=env.device))

  # The first robot arrives in the first of the four steps, the others stand still.
  expected = torch.tensor([0.0, 0.9**4, 0.9**4, 0.9**4], device=env.device)
  torch.testing.assert_close(bootstrap, expected)
  assert 99.0 < reward[0].item() < 101.0
  assert reward[1:].abs().max() < 0.1
  env_ids, outcome, length, total = collector.pop_episodes()
  assert (env_ids.tolist(), outcome.tolist(), length.tolist()) == ([0], [0], [1])
  assert total[0].item() == pytest.approx(reward[0].item())
  # Its transition ends at the goal; its next decision starts a new episode.
  scan_range = goal.cfg.scan_range
  assert next_obs[0, 20].item() * scan_range < 0.3
  assert collector.obs[0, 20].item() * scan_range > 0.9


def test_td3_learns_a_one_step_task() -> None:
  torch.manual_seed(0)
  cfg = Td3Cfg(hidden_dims=(32, 32), batch_size=256, learning_rate=3e-3)
  agent = Td3(obs_dim=1, action_dim=1, cfg=cfg, device="cpu")
  buffer = ReplayBuffer(4096, obs_dim=1, action_dim=1, device="cpu")
  # The reward is highest where the action equals the observation.
  obs = torch.rand(4096, 1) * 2.0 - 1.0
  action = torch.rand(4096, 1) * 2.0 - 1.0
  reward = -(action - obs).square().squeeze(1)
  buffer.add(obs, action, reward, obs, torch.zeros(4096))
  for _ in range(600):
    agent.update(buffer)
  test_obs = torch.linspace(-0.8, 0.8, 9)[:, None]
  assert (agent.act(test_obs) - test_obs).abs().max() < 0.15


def test_replay_buffer_wraps_around() -> None:
  buffer = ReplayBuffer(5, obs_dim=1, action_dim=1, device="cpu")
  values = torch.arange(8.0)[:, None]
  for chunk in values.split(4):
    buffer.add(chunk, chunk, chunk[:, 0], chunk, torch.zeros(len(chunk)))
  assert buffer.count == 5
  assert sorted(buffer.obs[:, 0].tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]
