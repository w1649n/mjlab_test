"""Observation, reward and termination terms for docking at a V plate."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.tasks.route_tracking.mdp.swerve_action import SwerveAction

from .station_command import StationCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _station(env: ManagerBasedRlEnv, command_name: str) -> StationCommand:
  return cast(StationCommand, env.command_manager.get_term(command_name))


def _offset(station: StationCommand) -> torch.Tensor:
  """Distance of the robot's center from where it has to stop (m)."""
  distance, lateral, _ = station.errors()
  return torch.hypot(distance, lateral)


##
# Observations.
##


def plate_scan(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Range of every lidar ray (m), from right to left. Shape: [B, num_rays]."""
  return _station(env, command_name).scan()


def docking_errors(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Distance, lateral and heading error. Ground truth. Shape: [B, 3]."""
  return _station(env, command_name).command


def plate_shift(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Where the plate sits along the station's front (m). Ground truth. [B, 1]."""
  return _station(env, command_name).plate_shift[:, None]


def planar_velocity(env: ManagerBasedRlEnv, entity_name: str) -> torch.Tensor:
  """Body-frame (vx, vy, wz). Shape: [B, 3]."""
  data = cast(Entity, env.scene[entity_name]).data
  return torch.cat(
    (data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:]), dim=-1
  )


def velocity_command(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Velocity command after the smoother (vx, vy, wz). Shape: [B, 3]."""
  return cast(SwerveAction, env.action_manager.get_term(action_name)).smoothed


##
# Rewards.
##


def position_tracking(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward the robot's center being where it has to stop."""
  return torch.exp(-((_offset(_station(env, command_name)) / std) ** 2))


def heading_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  within: float | None = None,
) -> torch.Tensor:
  """Reward facing the plate squarely, fading out ``within`` meters from the goal.

  Far away the robot may face any way that gets it there.
  """
  station = _station(env, command_name)
  reward = torch.exp(-((station.errors()[2] / std) ** 2))
  if within is not None:
    reward = reward * torch.exp(-((_offset(station) / within) ** 2))
  return reward


def docked(
  env: ManagerBasedRlEnv, command_name: str, action_name: str, max_speed: float
) -> torch.Tensor:
  """Reward standing at the docking pose within its tolerances.

  ``max_speed`` limits the commanded speed in m/s and rad/s alike.
  """
  command = velocity_command(env, action_name)
  still = command.abs().amax(dim=1) < max_speed
  return (_station(env, command_name).docked() & still).float()


def station_proximity(
  env: ManagerBasedRlEnv, command_name: str, margin: float
) -> torch.Tensor:
  """Penalize the outline being within ``margin`` of the station, in [0, 1]."""
  clearance = _station(env, command_name).clearance()
  return (1.0 - clearance / margin).clamp(0.0, 1.0)


##
# Terminations.
##


def collision(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _station(env, command_name).clearance() <= 0.0


def stayed_docked(
  env: ManagerBasedRlEnv, command_name: str, duration: float
) -> torch.Tensor:
  """The robot has stood at the docking pose for ``duration`` seconds on end."""
  return _station(env, command_name).docked_time >= duration


def strayed(
  env: ManagerBasedRlEnv, command_name: str, max_offset: float, max_heading: float
) -> torch.Tensor:
  """The robot drove away from the station or turned its lidar away from it."""
  station = _station(env, command_name)
  return (_offset(station) > max_offset) | (station.errors()[2].abs() > max_heading)
