"""Observation, reward, termination and curriculum terms for route tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity

from .obstacles import RouteObstacles
from .route_command import RouteCommand
from .swerve_action import SwerveResidualAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _route(env: ManagerBasedRlEnv, command_name: str) -> RouteCommand:
  return cast(RouteCommand, env.command_manager.get_term(command_name))


def _obstacles(env: ManagerBasedRlEnv, command_name: str) -> RouteObstacles:
  return cast(RouteObstacles, env.command_manager.get_term(command_name))


##
# Observations.
##


def obstacle_scan(env: ManagerBasedRlEnv, obstacles_name: str) -> torch.Tensor:
  """Nearest range per sector around the robot. Shape: [B, num_sectors]."""
  return _obstacles(env, obstacles_name).scan()


def route_errors(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Lateral and heading error. Shape: [B, 2]."""
  return torch.stack(_route(env, command_name).errors(), dim=-1)


def route_preview(
  env: ManagerBasedRlEnv, command_name: str, distances: tuple[float, ...]
) -> torch.Tensor:
  """Route points ahead in the robot frame. Shape: [B, 2 * len(distances)]."""
  return _route(env, command_name).preview(distances).flatten(1)


def planar_velocity(env: ManagerBasedRlEnv, entity_name: str) -> torch.Tensor:
  """Body-frame (vx, vy, wz). Shape: [B, 3]."""
  data = cast(Entity, env.scene[entity_name]).data
  return torch.cat(
    (data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:]), dim=-1
  )


def velocity_command(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Previous velocity command, before the safeguard. Shape: [B, 3]."""
  return cast(SwerveResidualAction, env.action_manager.get_term(action_name)).smoothed


##
# Rewards.
##


def track_lateral(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  lateral, _ = _route(env, command_name).errors()
  return torch.exp(-((lateral / std) ** 2))


def track_speed(
  env: ManagerBasedRlEnv, command_name: str, entity_name: str, std: float
) -> torch.Tensor:
  """Reward driving along the route at its target speed."""
  route = _route(env, command_name)
  _, heading = route.errors()
  velocity = planar_velocity(env, entity_name)
  along = torch.cos(heading) * velocity[:, 0] - torch.sin(heading) * velocity[:, 1]
  return torch.exp(-(((along - route.target_speed) / std) ** 2))


def correction_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize deviating from the nominal controller."""
  return torch.sum(env.action_manager.action**2, dim=1)


def heading_correction(env: ManagerBasedRlEnv, obstacles_name: str) -> torch.Tensor:
  """Penalize turning the robot while nothing has to be driven around.

  Which way to face is the nominal controller's decision. Around an obstacle the robot
  may turn, because it can hardly move sideways.
  """
  yaw_rate = env.action_manager.action[:, 2].clamp(-1.0, 1.0)
  blocked = _obstacles(env, obstacles_name).detour_needed()
  return torch.where(blocked, 0.0, yaw_rate**2)


def track_route_unless_blocked(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  lateral_std: float,
  blocked_value: float = 0.5,
) -> torch.Tensor:
  """Reward staying on the route, and tolerate any detour around an obstacle on it.

  Which way the robot faces is up to the nominal controller.
  """
  lateral, _ = _route(env, command_name).errors()
  on_route = torch.exp(-((lateral / lateral_std) ** 2))
  blocked = _obstacles(env, obstacles_name).detour_needed()
  return torch.where(blocked, blocked_value, on_route)


def _safe_speed(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  touching_speed: float,
  speed_per_meter: float,
) -> torch.Tensor:
  """Speed of the nominal controller, reduced close to obstacles and walls.

  Driving faster than the nominal controller is never the safe speed.
  """
  clearance = _obstacles(env, obstacles_name).clearance().clamp(min=0.0)
  limit = touching_speed + speed_per_meter * clearance
  return torch.minimum(_route(env, command_name).target_speed, limit)


def route_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  entity_name: str,
  touching_speed: float,
  speed_per_meter: float,
) -> torch.Tensor:
  """Speed along the route relative to the safe speed, at most 1."""
  _, heading = _route(env, command_name).errors()
  velocity = planar_velocity(env, entity_name)
  along = torch.cos(heading) * velocity[:, 0] - torch.sin(heading) * velocity[:, 1]
  safe = _safe_speed(env, command_name, obstacles_name, touching_speed, speed_per_meter)
  # A nominal controller that turns on the spot asks for no progress.
  return (along / safe.clamp(min=0.05)).clamp(-1.0, 1.0)


def overspeed(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  entity_name: str,
  touching_speed: float,
  speed_per_meter: float,
) -> torch.Tensor:
  """Penalize driving faster than the safe speed."""
  speed = planar_velocity(env, entity_name)[:, :2].norm(dim=-1)
  safe = _safe_speed(env, command_name, obstacles_name, touching_speed, speed_per_meter)
  return (speed - safe - 0.05).clamp(min=0.0)


def blocked_command(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Penalize the part of the command that the collision safeguard takes away.

  It grows with the command, so a blocked robot learns to stop pushing.
  """
  action = cast(SwerveResidualAction, env.action_manager.get_term(action_name))
  return (action.smoothed - action.twist).norm(dim=-1)


def close_pass(
  env: ManagerBasedRlEnv, obstacles_name: str, margin: float
) -> torch.Tensor:
  """Penalize being within ``margin`` of an obstacle or a wall."""
  clearance = _obstacles(env, obstacles_name).clearance()
  return (1.0 - clearance / margin).clamp(0.0, 1.0)


##
# Terminations.
##


def collision(env: ManagerBasedRlEnv, obstacles_name: str) -> torch.Tensor:
  return _obstacles(env, obstacles_name).clearance() <= 0.0


def off_route(
  env: ManagerBasedRlEnv, command_name: str, max_error: float
) -> torch.Tensor:
  lateral, _ = _route(env, command_name).errors()
  return lateral.abs() > max_error


def route_finished(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _route(env, command_name).finished


##
# Curriculum.
##


class CurvatureStage(TypedDict):
  step: int
  max_curvature: float


def route_curvature(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  stages: list[CurvatureStage],
) -> torch.Tensor:
  """Sharpen the curves of new routes as training advances."""
  del env_ids
  cfg = _route(env, command_name).cfg
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      cfg.max_curvature = stage["max_curvature"]
  return torch.tensor(cfg.max_curvature)
