"""Tests for the G7P navigation task set up like DRL-VO."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.drl_vo import mdp
from mjlab.tasks.drl_vo.drl_vo_env_cfg import (
  PEOPLE_RANGE,
  ROBOT_RADIUS,
  SCAN_BINS,
  SCAN_FRAMES,
  SCAN_RANGE,
  SUBGOAL_LOOKAHEAD,
  g7p_drl_vo_env_cfg,
)

_BRAKING = (g7p.MAX_DECEL[:2], 0.15)
_VO = ("route", "obstacles", "robot", SUBGOAL_LOOKAHEAD, 60, PEOPLE_RANGE)
_MARGIN = 0.3


@pytest.fixture(scope="module")
def env():
  cfg = g7p_drl_vo_env_cfg(play=True)
  cfg.scene.num_envs = 3
  cfg.auto_reset = False
  cfg.events["reset_base"].params["pose_range"] = {}
  route = cfg.commands["route"]
  assert isinstance(route, mdp.RouteCommandCfg)
  route.max_curvature = 0.0
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def _clear(env: ManagerBasedRlEnv) -> mdp.RouteObstacles:
  """Robots at rest at the start of a straight route with nothing around them."""
  env.reset()
  obstacles = env.command_manager.get_term("obstacles")
  assert isinstance(obstacles, mdp.RouteObstacles)
  obstacles.walls[:] = 1.0e3
  obstacles.active[:] = False
  obstacles._pending[:] = False
  obstacles._person_pending[:] = False
  return obstacles


def _put_person(
  env: ManagerBasedRlEnv,
  obstacles: mdp.RouteObstacles,
  env_id: int,
  position: tuple[float, float],
  velocity: tuple[float, float],
) -> None:
  """Put a person at ``position`` from the robot, which faces along +x."""
  slot = obstacles.cfg.num_obstacles
  robot = env.scene["robot"].data.root_link_pos_w[env_id, :2]
  obstacles.center[env_id, slot] = robot + torch.tensor(position, device=env.device)
  obstacles.person_velocity[env_id, 0] = torch.tensor(velocity, device=env.device)
  obstacles.radius[env_id, slot] = 0.2
  obstacles.active[env_id, slot] = True


def _drive(env: ManagerBasedRlEnv, forward: float, steps: int) -> dict:
  action = torch.tensor([[forward, 0.0, 0.0]], device=env.device).repeat(
    env.num_envs, 1
  )
  for _ in range(steps):
    obs, *_ = env.step(action)
  return obs


def test_observations_have_the_shapes_the_cnn_model_expects(env) -> None:
  obstacles = _clear(env)
  _drive(env, 0.0, 1)  # The robots stand still.
  _put_person(env, obstacles, 0, (3.0, 0.0), (0.0, 0.0))
  obs = _drive(env, 0.0, 1)
  scan, actor = obs["scan"], obs["actor"]
  assert isinstance(scan, torch.Tensor) and isinstance(actor, torch.Tensor)
  assert scan.shape == (3, 2, SCAN_FRAMES, SCAN_BINS)
  num_people = obstacles.cfg.num_people
  assert actor.shape == (3, 2 + 5 * num_people + 3)
  # The person stands 2.8 m straight ahead of the first robot, in the newest scan.
  ahead = SCAN_BINS // 2
  assert scan[0, 0, -1, ahead].item() == pytest.approx(2.8 / SCAN_RANGE, abs=0.01)
  assert scan[0, 0, -2, ahead].item() == 1.0
  # Older scans still show the walls that were there at the reset.
  assert (scan[1:, :, -2:] == 1.0).all()
  # Sub-goal straight ahead, then the nearest person, then empty slots.
  expected = torch.tensor([1.0, 0.0, 1.0, 3.0 / PEOPLE_RANGE, 0.0, 0.0, 0.0])
  torch.testing.assert_close(actor[0, :7].cpu(), expected, atol=0.02, rtol=0.0)
  assert (actor[0, 7:] == 0.0).all()
  assert (actor[1, 2:] == 0.0).all()


def test_free_heading_leaves_the_velocity_obstacle_of_a_person(env) -> None:
  obstacles = _clear(env)
  _drive(env, 1.0, 40)
  assert (env.scene["robot"].data.root_link_lin_vel_b[:, 0] > 0.3).all()
  # A person stands on the route, one walks towards the robot, one walks away
  # from the route faster than the robot could follow.
  _put_person(env, obstacles, 0, (3.0, 0.0), (0.0, 0.0))
  _put_person(env, obstacles, 1, (3.0, 0.0), (-1.0, 0.0))
  _put_person(env, obstacles, 2, (3.0, 3.0), (0.0, 1.0))
  heading = mdp.vo_free_heading(env, *_VO, ROBOT_RADIUS, _MARGIN)
  # The cone of the standing person: as wide as person, robot and margin together.
  half_angle = math.asin((ROBOT_RADIUS + 0.2 + _MARGIN) / 3.0)
  step = 2.0 * math.pi / 60
  assert half_angle < abs(heading[0].item()) <= half_angle + step
  # Someone who comes closer leaves less room than someone who stands.
  assert abs(heading[1].item()) > abs(heading[0].item())
  assert heading[2].item() == pytest.approx(0.0, abs=1e-4)

  top_speed = g7p.MAX_VELOCITY[0]
  reward = mdp.vo_heading(env, *_VO, ROBOT_RADIUS, _MARGIN, math.pi / 6.0, top_speed)
  speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0] / top_speed
  expected = speed * (math.pi / 6.0 - heading.abs())
  torch.testing.assert_close(reward, expected, atol=0.02, rtol=0.0)


def test_driving_into_an_obstacle_ends_the_episode_with_a_penalty(env) -> None:
  obstacles = _clear(env)
  slot = 0
  origin = env.scene.env_origins[:, :2]
  ahead = torch.tensor([1.2, 0.0], device=env.device)
  obstacles.center[0, slot] = origin[0] + ahead
  obstacles.radius[0, slot] = 0.2
  obstacles.active[0, slot] = True
  action = torch.tensor([[1.0, 0.0, 0.0]], device=env.device).repeat(3, 1)
  for _ in range(80):
    _, reward, terminated, _, _ = env.step(action)
    if terminated.any():
      break
  assert terminated.tolist() == [True, False, False]
  assert env.termination_manager.get_term("collision").tolist() == terminated.tolist()
  # The others are rewarded for their progress and for facing the sub-goal.
  assert reward[0] < -190.0
  assert (reward[1:] > 0.5).all()


def _put_obstacle(
  env: ManagerBasedRlEnv, obstacles: mdp.RouteObstacles, gap: float
) -> None:
  """Put a round obstacle ``gap`` meters in front of every robot, which face +x."""
  robot = env.scene["robot"].data.root_link_pos_w[:, :2]
  ahead = torch.tensor([g7p.FOOTPRINT[0] / 2.0 + gap + 0.2, 0.0], device=env.device)
  obstacles.center[:, 0] = robot + ahead
  obstacles.radius[:, 0] = 0.2
  obstacles.active[:, 0] = True


def test_stopping_clearance_counts_the_way_the_robot_still_covers(env) -> None:
  obstacles = _clear(env)
  _drive(env, 1.0, 60)
  speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
  assert (speed > 0.6).all()
  decel, delay = _BRAKING
  way = speed * delay + speed**2 / (2.0 * decel[0])
  _put_obstacle(env, obstacles, 1.0)
  clearance = mdp.stopping_clearance(env, "obstacles", "robot", *_BRAKING)
  torch.testing.assert_close(clearance, 1.0 - way, atol=0.02, rtol=0.0)
  # The robot cannot stop 0.13 m short of an obstacle that is 0.5 m away.
  _put_obstacle(env, obstacles, 0.5)
  unsafe = mdp.unsafe_speed(env, "obstacles", "robot", 0.13, *_BRAKING, 0.5)
  torch.testing.assert_close(unsafe, 0.13 - (0.5 - way), atol=0.02, rtol=0.0)
  assert (mdp.too_close(env, "obstacles", 0.1) == 0.0).all()
  # With 0.15 m of room, half the top speed is allowed.
  top_speed = g7p.MAX_VELOCITY[0]
  _put_obstacle(env, obstacles, 0.15)
  squeezing = mdp.squeezing_speed(env, "obstacles", "robot", 0.3, top_speed)
  torch.testing.assert_close(squeezing, speed / top_speed - 0.5, atol=0.01, rtol=0.0)
  _put_obstacle(env, obstacles, 0.4)
  assert (mdp.squeezing_speed(env, "obstacles", "robot", 0.3, top_speed) == 0).all()
  # Getting on along the route pays, unless something is nearer than 0.1 m.
  clear = ("route", "obstacles", "robot", 0.1, top_speed)
  paid = mdp.clear_progress(env, *clear)
  torch.testing.assert_close(paid, speed / top_speed, atol=0.02, rtol=0.0)
  _put_obstacle(env, obstacles, 0.05)
  assert (mdp.clear_progress(env, *clear) == 0.0).all()


def test_backing_off_from_an_obstacle_is_not_penalized(env) -> None:
  obstacles = _clear(env)
  _drive(env, -1.0, 40)
  assert (env.scene["robot"].data.root_link_lin_vel_b[:, 0] < -0.05).all()
  _put_obstacle(env, obstacles, 0.2)
  clearance = mdp.stopping_clearance(env, "obstacles", "robot", *_BRAKING)
  torch.testing.assert_close(
    clearance, torch.full_like(clearance, 0.2), atol=1e-3, rtol=0.0
  )
  assert (mdp.unsafe_speed(env, "obstacles", "robot", 0.13, *_BRAKING, 0.5) == 0).all()
  near = ("obstacles", "robot")
  assert (mdp.closing_in(env, *near, 0.15) == 0.0).all()
  assert (mdp.making_room(env, *near, 0.1, 0.1) == 0.0).all()
  # Nearer than 0.1 m costs, even while the robot backs off.
  _put_obstacle(env, obstacles, 0.04)
  close = mdp.too_close(env, "obstacles", 0.1)
  torch.testing.assert_close(close, torch.full_like(close, 0.6), atol=1e-3, rtol=0.0)
  unsafe = mdp.unsafe_speed(env, "obstacles", "robot", 0.13, *_BRAKING, 0.5)
  torch.testing.assert_close(unsafe, torch.full_like(unsafe, 0.09), atol=1e-3, rtol=0.0)
  # Backing off from there pays, and does not count as closing in.
  backwards = -env.scene["robot"].data.root_link_lin_vel_b[:, 0]
  torch.testing.assert_close(
    mdp.making_room(env, *near, 0.1, 0.1), backwards, atol=1e-3, rtol=0.0
  )
  assert (mdp.closing_in(env, *near, 0.15) == 0.0).all()


def test_driving_at_something_near_counts_as_closing_in(env) -> None:
  obstacles = _clear(env)
  _drive(env, 1.0, 20)
  speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
  _put_obstacle(env, obstacles, 0.12)
  closing = mdp.closing_in(env, "obstacles", "robot", 0.15)
  torch.testing.assert_close(closing, speed, atol=1e-3, rtol=0.0)
  assert (mdp.making_room(env, "obstacles", "robot", 0.1, 0.1) == 0.0).all()
  _put_obstacle(env, obstacles, 0.3)
  assert (mdp.closing_in(env, "obstacles", "robot", 0.15) == 0.0).all()
  # What the policy asks for counts as well, before the robot follows.
  asking = ("obstacles", "robot", "twist", 0.1)
  _put_obstacle(env, obstacles, 0.05)
  asked = mdp.asking_to_close_in(env, *asking)
  top_speed = torch.full_like(asked, g7p.MAX_VELOCITY[0])
  torch.testing.assert_close(asked, top_speed)
  # Asking to back off stops the penalty at once, though the robot still rolls on.
  env.step(torch.tensor([[-1.0, 0.0, 0.0]], device=env.device).repeat(3, 1))
  assert (env.scene["robot"].data.root_link_lin_vel_b[:, 0] > 0.1).all()
  _put_obstacle(env, obstacles, 0.05)
  assert (mdp.asking_to_close_in(env, *asking) == 0.0).all()
  assert (mdp.closing_in(env, "obstacles", "robot", 0.15) > 0.1).all()


def test_a_turning_outline_closes_in_with_its_corners() -> None:
  half = torch.tensor([0.4, 0.375])
  # Beside the front left corner, beside the rear left corner, and straight ahead.
  point = torch.tensor([[0.4, 0.475], [-0.4, 0.475], [0.5, 0.0]])
  still = torch.zeros(3, 2)
  # Turning left swings the front to the left and the rear to the right.
  closing = mdp.outline_closing_speed(point, half, still, torch.full((3,), 0.4))
  torch.testing.assert_close(
    closing, torch.tensor([0.16, -0.16, 0.0]), atol=1e-6, rtol=0.0
  )
  # Moving to the left closes in on both things on the left, at any yaw rate.
  left = torch.tensor([[0.0, 0.1]]).repeat(3, 1)
  closing = mdp.outline_closing_speed(point, half, left, torch.zeros(3))
  torch.testing.assert_close(
    closing, torch.tensor([0.1, 0.1, 0.0]), atol=1e-6, rtol=0.0
  )


def test_near_start_puts_an_obstacle_within_the_minimum_gap() -> None:
  cfg = g7p_drl_vo_env_cfg()
  cfg.scene.num_envs = 64
  obstacles_cfg = cfg.commands["obstacles"]
  assert isinstance(obstacles_cfg, mdp.NearStartObstaclesCfg)
  played = g7p_drl_vo_env_cfg(play=True).commands["obstacles"]
  assert isinstance(played, mdp.NearStartObstaclesCfg)
  assert played.near_start_prob == 0.0
  obstacles_cfg.near_start_prob = 1.0
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    obstacles = env.command_manager.get_term("obstacles")
    assert isinstance(obstacles, mdp.NearStartObstacles)
    # The start pose is random, and the gap holds for the pose that was drawn.
    center = obstacles._to_body(obstacles.center)[:, 0]
    gap = obstacles._outline_distance(center) - obstacles.radius[:, 0]
    low, high = obstacles_cfg.near_start_gap
    assert (gap > low - 1e-3).all() and (gap < high + 1e-3).all()
    bearing = torch.atan2(center[:, 1], center[:, 0]).abs()
    assert (bearing < math.radians(140.0)).all()
    assert bearing.min() < math.radians(30.0) and bearing.max() > math.radians(80.0)
    assert obstacles.active[:, 0].all()
    assert not env.termination_manager.get_term("collision").any()
  finally:
    env.close()
