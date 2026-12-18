"""Tests for the G7P route-tracking task."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.route_tracking import mdp
from mjlab.tasks.route_tracking.route_tracking_env_cfg import (
  g7p_route_obstacles_env_cfg,
  g7p_route_people_env_cfg,
  g7p_route_tracking_env_cfg,
)


@pytest.mark.parametrize(
  "twist", [(0.5, 0.0, 0.0), (-0.2, 0.0, 0.0), (0.0, 0.3, 0.0), (0.4, 0.1, -0.5)]
)
def test_swerve_targets_reproduce_twist(twist: tuple[float, float, float]) -> None:
  wheel_xy = torch.tensor(g7p.WHEEL_POSITIONS)
  angle, speed = mdp.swerve_targets(
    torch.tensor([twist]), torch.zeros(1, 4), wheel_xy, g7p.STEER_LIMIT
  )
  assert (angle.abs() <= g7p.STEER_LIMIT).all()
  vx, vy, wz = twist
  expected_x = vx - wz * wheel_xy[:, 1]
  expected_y = vy + wz * wheel_xy[:, 0]
  torch.testing.assert_close((speed * torch.cos(angle))[0], expected_x)
  torch.testing.assert_close((speed * torch.sin(angle))[0], expected_y)


def test_swerve_reverses_instead_of_turning_around() -> None:
  angle, speed = mdp.swerve_targets(
    torch.tensor([[-0.2, 0.0, 0.0]]),
    torch.zeros(1, 4),
    torch.tensor(g7p.WHEEL_POSITIONS),
    g7p.STEER_LIMIT,
  )
  torch.testing.assert_close(angle, torch.zeros(1, 4), atol=1e-6, rtol=0.0)
  assert (speed < 0).all()


@pytest.mark.slow
def test_nominal_controller_follows_gentle_route() -> None:
  cfg = g7p_route_tracking_env_cfg()
  cfg.scene.num_envs = 8
  route_cfg = cfg.commands["route"]
  assert isinstance(route_cfg, mdp.RouteCommandCfg)
  route_cfg.max_curvature = 0.3
  # Half of the robots keep facing along the route, the others are told not to.
  route_cfg.heading_offset_prob = 0.0
  route_cfg.slowdown_prob = 0.0
  route_cfg.jitter_scale_range = (0.0, 0.0)
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    route = env.command_manager.get_term("route")
    assert isinstance(route, mdp.RouteCommand)
    action = torch.zeros(env.num_envs, 3, device=env.device)
    for step in range(300):
      if step == 100:
        route._heading_offset[4:] = 0.4
        route._mood_time_left[:] = 1.0e9
      _, _, terminated, _, _ = env.step(action)
      assert not terminated.any()
    lateral, heading = route.errors()
    assert lateral.abs().max() < 0.3
    assert heading[:4].abs().max() < math.radians(20)
    assert (heading[4:] - 0.4).abs().max() < math.radians(20)
    # Robots that face away from the route still travel along it.
    velocity = env.scene["robot"].data.root_link_lin_vel_b[4:, :2]
    travel = torch.atan2(velocity[:, 1], velocity[:, 0]) + heading[4:]
    assert travel.abs().max() < math.radians(15)
    assert (route.index > 20).all()
  finally:
    env.close()


@pytest.mark.slow
def test_correction_is_ignored_while_the_nominal_controller_does_not_translate() -> (
  None
):
  cfg = g7p_route_tracking_env_cfg()
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    route = env.command_manager.get_term("route")
    twist = env.action_manager.get_term("twist")
    assert isinstance(route, mdp.RouteCommand)
    assert isinstance(twist, mdp.SwerveResidualAction)
    route.speed[0] = 0.0  # The first robot is not asked to go anywhere.
    route._jitter_scale[:] = 0.0
    action = torch.ones(env.num_envs, 3, device=env.device)
    for _ in range(20):
      env.step(action)
    assert twist.smoothed[0, :2].abs().max() < 1e-6
    assert twist.smoothed[1, 0] > 0.1
  finally:
    env.close()


@pytest.mark.slow
def test_obstacles_are_seen_and_end_the_episode_on_contact() -> None:
  cfg = g7p_route_obstacles_env_cfg()
  cfg.scene.num_envs = 2
  cfg.auto_reset = False
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    obstacles = env.command_manager.get_term("obstacles")
    assert isinstance(obstacles, mdp.RouteObstacles)
    obstacles.walls[:] = 1.0e3
    obstacles.active[:] = False
    obstacles._pending[:] = False
    obstacles.active[:, 0] = True
    obstacles.radius[:, 0] = 0.2
    position = env.scene["robot"].data.root_link_pos_w[:, :2]
    heading = env.scene["robot"].data.heading_w
    forward = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)
    distance = torch.tensor([[1.5], [0.5]], device=env.device)
    obstacles.center[:, 0] = position + distance * forward
    obstacles._scan = None  # The scan of this step was taken before the changes.

    clearance = obstacles.clearance()
    expected = distance[:, 0] - g7p.FOOTPRINT[0] / 2 - 0.2
    torch.testing.assert_close(clearance, expected, atol=1e-3, rtol=0.0)
    scan = obstacles.scan()
    ahead = scan.shape[1] // 2
    assert scan[0, ahead].item() == pytest.approx(1.3, abs=0.02)
    assert scan[0, 0].item() == obstacles.cfg.scan_range
    # The rays start at the two lidars on the robot's corners, not at its middle:
    # the front one sees the near side of the obstacle from the left.
    points, echo = obstacles.echoes()
    per_lidar = points.shape[1] // 2
    front, rear = echo[0, :per_lidar], echo[0, per_lidar:]
    assert front.any() and not rear.any()
    seen = points[0, :per_lidar][front]
    torch.testing.assert_close(
      (seen - torch.tensor([1.5, 0.0], device=env.device)).norm(dim=-1),
      torch.full((len(seen),), 0.2, device=env.device),
      atol=1e-4,
      rtol=0.0,
    )
    assert seen[:, 1].mean() > 0.0

    _, _, terminated, _, _ = env.step(torch.zeros(2, 3, device=env.device))
    assert terminated.tolist() == [False, True]
  finally:
    env.close()


@pytest.mark.slow
def test_people_never_walk_into_a_standing_robot() -> None:
  cfg = g7p_route_people_env_cfg()
  cfg.scene.num_envs = 64
  cfg.auto_reset = False
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    obstacles = env.command_manager.get_term("obstacles")
    assert isinstance(obstacles, mdp.RouteObstacles)
    obstacles.active[:] = False
    obstacles._pending[:] = False
    obstacles.walls[:] = 1.0e3
    obstacles._person_trigger[:] = 0
    start = obstacles.center[:, obstacles.person].clone()
    twist = env.action_manager.get_term("twist")
    assert isinstance(twist, mdp.SwerveResidualAction)
    scale = torch.tensor(twist.cfg.scale, device=env.device)
    closest = torch.full((env.num_envs,), 10.0, device=env.device)
    for _ in range(120):
      # Cancel the nominal command.
      nominal = env.command_manager.get_command("route")
      assert nominal is not None
      env.step(-nominal / scale)
      closest = torch.minimum(closest, obstacles.clearance())
    assert (obstacles.center[:, obstacles.person] != start).any()
    assert 0.1 < closest.min() < 0.5
  finally:
    env.close()
