"""Velocity action for a swerve-drive base that also moves sideways."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.route_tracking.mdp.swerve_action import SwerveAction, SwerveActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class SwervePlanarAction(SwerveAction):
  """Forward speed, lateral speed and yaw rate.

  The action is (forward, lateral, angular), each in [-1, 1]. It maps to the range
  between ``min_velocity`` and ``max_velocity``, with 0 for standing still: positive
  values scale with the upper limit, negative ones with the lower limit. Lateral is
  positive to the left, angular counterclockwise.
  """

  cfg: SwervePlanarActionCfg

  def __init__(self, cfg: SwervePlanarActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.goal = torch.zeros(self.num_envs, 3, device=self.device)
    """Twist the policy asks for, before the velocity smoother (vx, vy, wz)."""

  @property
  def action_dim(self) -> int:
    return 3

  @property
  def normalized_command(self) -> torch.Tensor:
    """The twist after the smoother, as a fraction of its limits. Shape: [B, 3]."""
    return self.smoothed / self._upper

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    action = actions.clamp(-1.0, 1.0)
    goal = torch.where(action > 0.0, action * self._upper, -action * self._lower)
    self.goal[:] = goal
    self._smooth(goal)
    self._command_wheels()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self.goal[slice(None) if env_ids is None else env_ids] = 0.0


@dataclass(kw_only=True)
class SwervePlanarActionCfg(SwerveActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> SwervePlanarAction:
    return SwervePlanarAction(self, env)
