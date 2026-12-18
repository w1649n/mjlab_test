"""Velocity action for a swerve-drive base that is driven like a differential one."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.route_tracking.mdp.swerve_action import SwerveAction, SwerveActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class SwerveTwistAction(SwerveAction):
  """Forward speed and yaw rate, as in DRL-robot-navigation.

  The action is (linear, angular), each in [-1, 1]. Linear maps to a forward speed in
  [0, max_velocity[0]] m/s, so the robot never reverses. Angular maps to a yaw rate in
  [-max_velocity[2], max_velocity[2]] rad/s, positive counterclockwise. The lateral
  speed stays zero.
  """

  cfg: SwerveTwistActionCfg

  @property
  def action_dim(self) -> int:
    return 2

  @property
  def normalized_command(self) -> torch.Tensor:
    """Forward speed in [0, 1] and yaw rate in [-1, 1] after the smoother. [B, 2]."""
    return self.smoothed[:, (0, 2)] / self._upper[[0, 2]]

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    action = actions.clamp(-1.0, 1.0)
    goal = torch.zeros_like(self.smoothed)
    goal[:, 0] = (action[:, 0] + 1.0) / 2.0 * self._upper[0]
    goal[:, 2] = action[:, 1] * self._upper[2]
    self._smooth(goal)
    self._command_wheels()


@dataclass(kw_only=True)
class SwerveTwistActionCfg(SwerveActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> SwerveTwistAction:
    return SwerveTwistAction(self, env)
