"""Velocity action for a swerve-drive base that may move in any direction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.route_tracking.mdp.swerve_action import SwerveAction, SwerveActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class SwerveVelocityAction(SwerveAction):
  """Body twist (vx, vy, wz), each action in [-1, 1] times its ``scale``.

  The twist then passes the limits of the robot's velocity smoother, so the robot
  reverses no faster than ``min_velocity`` allows.

  An action within ``deadband`` of zero asks for no motion along that axis. A policy
  never puts out exactly zero, and the wheel modules steer for any twist, however
  small: without the deadband they keep swinging around while the robot stands.
  """

  cfg: SwerveVelocityActionCfg

  def __init__(self, cfg: SwerveVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._scale = torch.tensor(cfg.scale, device=self.device)

  @property
  def action_dim(self) -> int:
    return 3

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    action = actions.clamp(-1.0, 1.0)
    action = torch.where(action.abs() < self.cfg.deadband, 0.0, action)
    self._smooth(action * self._scale)
    self._command_wheels()


@dataclass(kw_only=True)
class SwerveVelocityActionCfg(SwerveActionCfg):
  scale: tuple[float, float, float] = (0.2, 0.1, 0.4)
  """Largest (vx, vy, wz) the policy can ask for (m/s, m/s, rad/s)."""
  deadband: float = 0.1
  """Actions smaller than this count as zero."""

  def build(self, env: ManagerBasedRlEnv) -> SwerveVelocityAction:
    return SwerveVelocityAction(self, env)
