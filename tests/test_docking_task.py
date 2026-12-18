"""Tests for the G7P docking task."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.docking import mdp
from mjlab.tasks.docking.docking_env_cfg import g7p_docking_env_cfg


@pytest.fixture(scope="module")
def env():
  cfg = g7p_docking_env_cfg(play=True)
  cfg.scene.num_envs = 4
  cfg.auto_reset = False
  del cfg.terminations["docked"]  # Tested on its own.
  cfg.events["reset_base"].params["pose_range"] = {}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield env
  env.close()


def _place(
  env: ManagerBasedRlEnv, ahead: float = 0.0, shift: float = 0.0
) -> mdp.StationCommand:
  """Robot at its origin facing +x, the station squarely in front of it.

  The docking line runs through the origin, with the docking pose ``ahead`` of it.
  The plate sits ``shift`` to the robot's right of the middle of the station.
  """
  env.reset()
  station = env.command_manager.get_term("station")
  assert isinstance(station, mdp.StationCommand)
  origin = env.scene.env_origins[:, :2]
  offset = torch.tensor([ahead + station.cfg.target_distance, 0.0], device=env.device)
  station.center[:] = origin + offset
  station.facing[:] = math.pi
  station.plate_shift[:] = shift
  station.short_wing[:] = 0.1
  station.long_wing[:] = 0.3
  station.update_segments()
  return station


def test_robot_at_the_docking_pose_is_docked(env) -> None:
  station = _place(env, shift=0.1)
  for error in station.errors():
    assert error.abs().max() < 1e-3
  assert station.docked().all()
  # Its front is 0.4 m ahead of its center.
  expected = station.cfg.target_distance - g7p.FOOTPRINT[0] / 2.0
  assert station.clearance().tolist() == pytest.approx([expected] * 4, abs=1e-3)


def test_docking_pose_stays_at_the_middle_of_the_station(env) -> None:
  station = _place(env)
  scan = station.scan()
  station.plate_shift[:] = 0.12
  station.update_segments()
  assert station.docked().all()
  assert not torch.allclose(station.scan(), scan)
  # Unless it is told to follow the plate.
  station.cfg.target_follows_plate = True
  _, lateral, _ = station.errors()
  station.cfg.target_follows_plate = False
  assert lateral.tolist() == pytest.approx([-0.12] * 4, abs=1e-3)


def test_scan_shows_the_wing_and_the_notch(env) -> None:
  station = _place(env)
  lidar_x, lidar_y, _, _ = g7p.LIDAR_MOUNTS["front"]
  ahead = station.num_rays // 2
  to_wings = station.cfg.target_distance - lidar_x
  # The lidar is 0.15 m left of the docking line, in front of the short wing.
  assert station.scan()[:, ahead].tolist() == pytest.approx([to_wings] * 4, abs=1e-3)
  # With the fold of the notch right in front of the lidar, the ray reaches into it.
  station.plate_shift[:] = -lidar_y
  station.update_segments()
  depth = station.cfg.station.plate_side * math.cos(station.cfg.station.plate_angle / 2)
  assert station.scan()[:, ahead].tolist() == pytest.approx(
    [to_wings + depth] * 4, abs=1e-3
  )


def test_policy_does_not_see_where_the_plate_is(env) -> None:
  actor = env.observation_manager.active_terms["actor"]
  critic = env.observation_manager.active_terms["critic"]
  assert "errors" not in actor and "plate_shift" not in actor
  assert "errors" in critic and "plate_shift" in critic


@pytest.mark.slow
def test_driving_into_the_station_ends_the_episode(env) -> None:
  _place(env)
  action = torch.zeros(env.num_envs, 3, device=env.device)
  action[:, 0] = 1.0
  for _ in range(100):
    _, _, terminated, _, _ = env.step(action)
    if terminated.any():
      break
  assert terminated.any()
  assert (env.termination_manager.get_term("collision") == terminated).all()


@pytest.mark.slow
def test_proportional_controller_docks(env) -> None:
  """The docking pose can be reached and held within the action's limits."""
  station = _place(env, ahead=1.0, shift=-0.1)
  station.center[:, 1] += 0.2  # The docking line is 0.2 m to the robot's left.
  station.update_segments()
  scale = torch.tensor(env.action_manager.get_term("twist").cfg.scale)
  gain = torch.tensor([1.5, 1.5, 2.0]) / scale
  for _ in range(500):
    distance, lateral, heading = station.errors()
    # Facing the plate, the station frame's +y is the robot's right.
    error = torch.stack((distance, lateral, -heading), dim=-1)
    _, _, terminated, _, _ = env.step(error * gain.to(env.device))
    assert not terminated.any()
  assert station.docked().all()


@pytest.mark.slow
def test_small_actions_leave_the_wheels_alone(env) -> None:
  _place(env)
  twist = env.action_manager.get_term("twist")
  assert isinstance(twist, mdp.SwerveVelocityAction)
  steer_ids, _ = env.scene["robot"].find_joints(g7p.STEER_JOINT_NAMES)
  sign = torch.tensor([1.0, -1.0, 1.0], device=env.device)
  for step in range(40):
    # Changes direction all the time, as the output of a policy at rest does.
    env.step(0.5 * twist.cfg.deadband * sign.roll(step).expand(env.num_envs, 3))
  assert twist.smoothed.abs().max() == 0.0
  steer = env.scene["robot"].data.joint_pos[:, steer_ids]
  assert steer.abs().max() < math.radians(1.0)


@pytest.mark.slow
def test_play_starts_over_once_the_robot_has_stayed_docked() -> None:
  cfg = g7p_docking_env_cfg(play=True)
  cfg.scene.num_envs = 2
  cfg.auto_reset = False
  cfg.events["reset_base"].params["pose_range"] = {}
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    station = _place(env)
    station.center[1, 0] += 0.5  # The second robot is not there yet.
    station.update_segments()
    action = torch.zeros(env.num_envs, 3, device=env.device)
    steps = 0
    while steps < 60:
      _, _, terminated, truncated, _ = env.step(action)
      steps += 1
      if truncated.any():
        break
    assert steps * env.step_dt == pytest.approx(2.0, abs=0.11)
    assert truncated.tolist() == [True, False]
    assert not terminated.any()
  finally:
    env.close()
