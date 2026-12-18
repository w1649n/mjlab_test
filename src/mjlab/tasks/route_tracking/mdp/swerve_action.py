"""Velocity-correction action for a swerve-drive base."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from .obstacles import RouteObstacles

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def swerve_targets(
  twist: torch.Tensor,
  steer_pos: torch.Tensor,
  wheel_xy: torch.Tensor,
  steer_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Steering angles and rim speeds for a body twist, as on the robot.

  Every wheel either points along its velocity or the opposite way while driving in
  reverse, whichever needs less steering and lies within ``steer_limit``.
  """
  vx = twist[:, 0:1] - twist[:, 2:3] * wheel_xy[:, 1]
  vy = twist[:, 1:2] + twist[:, 2:3] * wheel_xy[:, 0]
  speed = torch.hypot(vx, vy)
  angle = torch.atan2(vy, vx)
  flipped = wrap_to_pi(angle + math.pi)
  cost = wrap_to_pi(angle - steer_pos).abs()
  cost_flipped = wrap_to_pi(flipped - steer_pos).abs()
  inf = torch.full_like(cost, math.inf)
  cost = torch.where(angle.abs() <= steer_limit, cost, inf)
  cost_flipped = torch.where(flipped.abs() <= steer_limit, cost_flipped, inf)
  use_flipped = cost_flipped < cost
  return (
    torch.where(use_flipped, flipped, angle),
    torch.where(use_flipped, -speed, speed),
  )


class SwerveAction(ActionTerm):
  """Drive the wheel modules with a body twist (vx, vy, wz) that a subclass asks for.

  The twist passes the velocity and acceleration limits of the robot's velocity
  smoother and a random transport delay before it reaches the wheel modules.
  """

  cfg: SwerveActionCfg

  def __init__(self, cfg: SwerveActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    wheel_ids, _ = self._entity.find_joints(cfg.wheel_joint_names, preserve_order=True)
    steer_ids, _ = self._entity.find_joints(cfg.steer_joint_names, preserve_order=True)
    self._wheel_ids = torch.tensor(wheel_ids, device=self.device)
    self._steer_ids = torch.tensor(steer_ids, device=self.device)
    self._wheel_xy = torch.tensor(cfg.wheel_positions, device=self.device)
    self._lower = torch.tensor(cfg.min_velocity, device=self.device)
    self._upper = torch.tensor(cfg.max_velocity, device=self.device)
    self._tick = 1.0 / cfg.smoothing_frequency
    self._max_step = torch.tensor(cfg.max_accel, device=self.device) * self._tick
    max_decel = torch.tensor(cfg.max_decel, device=self.device)
    self._max_brake_step = max_decel * self._tick
    self._since_tick = torch.zeros(self.num_envs, device=self.device)
    """Time since the velocity smoother last ran (s)."""

    self._raw = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self.twist = torch.zeros(self.num_envs, 3, device=self.device)
    """Velocity command after limits and safeguard, before the delay."""
    self.smoothed = torch.zeros(self.num_envs, 3, device=self.device)
    """Velocity command after limits, before the safeguard."""
    self.safety_scale = torch.ones(self.num_envs, device=self.device)
    """Factor by which the collision safeguard reduced the last command."""
    self._history = torch.zeros(
      self.num_envs, cfg.max_delay_steps + 1, 3, device=self.device
    )
    self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._env_ids = torch.arange(self.num_envs, device=self.device)
    self._steer_goal = torch.zeros(self.num_envs, 4, device=self.device)
    self._steer_target = torch.zeros(self.num_envs, 4, device=self.device)
    self._wheel_target = torch.zeros(self.num_envs, 4, device=self.device)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def _smooth(self, goal: torch.Tensor) -> None:
    """Move ``smoothed`` and ``twist`` towards ``goal`` within the robot's limits."""
    goal = torch.clamp(goal, self._lower, self._upper)
    # The smoother runs at its own rate, so it steps two or three times between two
    # commands to the wheels. Only its last output reaches them.
    self._since_tick += self._env.step_dt
    ticks = torch.floor(self._since_tick / self._tick + 1.0e-6)
    self._since_tick -= ticks * self._tick
    for tick in range(int(ticks.max())):
      # Like the robot's velocity smoother: slowing down may be harder than speeding
      # up, and it does not know what the safeguard behind it does (open loop).
      last = self.smoothed
      slowing = (goal * last < 0.0) | (goal.abs() < last.abs())
      max_step = torch.where(slowing, self._max_brake_step, self._max_step)
      step = torch.clamp(goal - last, -max_step, max_step)
      self.smoothed += (ticks > tick)[:, None] * step
    self.twist[:] = self.smoothed

  def _command_wheels(self) -> None:
    """Send ``twist`` through the transport delay to the wheel modules."""
    self._history = torch.roll(self._history, 1, dims=1)
    self._history[:, 0] = self.twist
    twist = self._history[self._env_ids, self._delay]

    steer_pos = self._entity.data.joint_pos[:, self._steer_ids]
    angle, speed = swerve_targets(
      twist, steer_pos, self._wheel_xy, self.cfg.steer_limit
    )
    # A stationary robot keeps its wheels where they are.
    moving = (twist.abs() > 1e-3).any(dim=1, keepdim=True)
    self._steer_goal = torch.where(moving, angle, self._steer_goal)
    self._wheel_target = torch.where(
      moving, speed / self.cfg.wheel_radius, torch.zeros_like(speed)
    )

  def apply_actions(self) -> None:
    # The steering drives run position moves at a fixed speed.
    max_step = self.cfg.steer_rate * self._env.physics_dt
    step = torch.clamp(self._steer_goal - self._steer_target, -max_step, max_step)
    self._steer_target += step
    self._entity.set_joint_position_target(self._steer_target, self._steer_ids)
    self._entity.set_joint_velocity_target(step / self._env.physics_dt, self._steer_ids)
    self._entity.set_joint_velocity_target(self._wheel_target, self._wheel_ids)
    # The drives' speed loop has integral action, which cancels joint friction.
    self._entity.set_joint_effort_target(
      self.cfg.wheel_frictionloss * torch.sign(self._wheel_target), self._wheel_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    for buffer in (
      self._raw,
      self.twist,
      self.smoothed,
      self._history,
      self._steer_goal,
      self._steer_target,
      self._wheel_target,
    ):
      buffer[env_ids] = 0.0
    self.safety_scale[env_ids] = 1.0
    self._since_tick[env_ids] = torch.rand_like(self._since_tick[env_ids]) * self._tick
    self._delay[env_ids] = torch.randint_like(
      self._delay[env_ids], 0, self.cfg.max_delay_steps + 1
    )


class SwerveResidualAction(SwerveAction):
  """Add a bounded correction to the nominal twist and drive the wheels with it."""

  cfg: SwerveResidualActionCfg

  def __init__(self, cfg: SwerveResidualActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._scale = torch.tensor(cfg.scale, device=self.device)

  @property
  def action_dim(self) -> int:
    return 3

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    nominal = self._env.command_manager.get_command(self.cfg.command_name)
    assert nominal is not None
    # The deployed node leaves a robot alone that turns on the spot or stands still.
    translating = nominal[:, :2].norm(dim=1, keepdim=True) >= self.cfg.min_nominal_speed
    self._smooth(nominal + translating * actions.clamp(-1.0, 1.0) * self._scale)

    if self.cfg.obstacles_name is not None:
      obstacles = self._env.command_manager.get_term(self.cfg.obstacles_name)
      assert isinstance(obstacles, RouteObstacles)
      horizon = self.cfg.safety_horizon
      time = obstacles.time_to_collision(self.twist, horizon, self.cfg.safety_margin)
      self.safety_scale = time / horizon
      self.twist *= self.safety_scale[:, None]
    self._command_wheels()


@dataclass(kw_only=True)
class SwerveActionCfg(ActionTermCfg):
  wheel_joint_names: tuple[str, ...]
  steer_joint_names: tuple[str, ...]
  wheel_positions: tuple[tuple[float, float], ...]
  wheel_radius: float
  wheel_frictionloss: float
  steer_limit: float
  steer_rate: float
  min_velocity: tuple[float, float, float] = (-0.2, -0.4, -0.6)
  max_velocity: tuple[float, float, float] = (1.1, 0.4, 0.6)
  max_accel: tuple[float, float, float] = (0.6, 0.3, 0.6)
  max_decel: tuple[float, float, float] = (2.0, 2.0, 2.0)
  smoothing_frequency: float = 50.0
  """Rate of the velocity smoother (Hz). The wheels get a command once per step."""
  max_delay_steps: int = 2


@dataclass(kw_only=True)
class SwerveResidualActionCfg(SwerveActionCfg):
  command_name: str
  """Command term that provides the nominal twist (vx, vy, wz)."""
  scale: tuple[float, float, float] = (0.2, 0.2, 0.3)
  """Largest correction of (vx, vy, wz)."""
  min_nominal_speed: float = 0.05
  """Nominal translation speed below which the correction is not applied."""
  obstacles_name: str | None = None
  """Obstacle term for the collision safeguard, or None to drive without it.

  The safeguard slows the command down so that contact stays ``safety_horizon`` seconds
  away, like the "approach" action of the Nav2 collision monitor.
  """
  safety_horizon: float = 1.0
  safety_margin: float = 0.06

  def build(self, env: ManagerBasedRlEnv) -> SwerveResidualAction:
    return SwerveResidualAction(self, env)
