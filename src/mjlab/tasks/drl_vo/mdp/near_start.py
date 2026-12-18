"""Obstacles of which one may stand right next to the robot when an episode starts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.route_tracking.mdp.obstacles import RouteObstacles, RouteObstaclesCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class NearStartObstacles(RouteObstacles):
  """Start some episodes nearer to an obstacle than the robot should ever get.

  A policy that keeps its distance hardly ever meets this state, so it would never
  learn to make room again. The obstacle stands ahead of the robot or beside it, a
  few centimeters from its outline wherever the start pose has put it, and leaves
  after a while, so that it cannot block a narrow corridor for good.
  """

  cfg: NearStartObstaclesCfg

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    chosen = torch.rand(len(env_ids), device=self.device) < cfg.near_start_prob
    env_ids = env_ids[chosen]
    if len(env_ids) == 0:
      return

    def uniform(low: float, high: float) -> torch.Tensor:
      return torch.empty(len(env_ids), device=self.device).uniform_(low, high)

    # Anywhere but behind the robot, which cannot back into something unseen.
    bearing = uniform(-cfg.near_start_arc, cfg.near_start_arc)
    direction = torch.stack((torch.cos(bearing), torch.sin(bearing)), dim=-1)
    distance = self.radius[env_ids, 0] + uniform(*cfg.near_start_gap)
    # Move out along the bearing until the outline is as far away as wanted.
    center = torch.zeros_like(direction)
    for _ in range(12):
      shortfall = distance - self._outline_distance(center)
      center = center + direction * shortfall[:, None]

    # From the joint positions: at a reset, the kinematics have not been run yet.
    data = self.robot.data
    pose = data.data.qpos[env_ids[:, None], data.indexing.free_joint_q_adr]
    position, (w, x, y, z) = pose[:, :2], pose[:, 3:7].unbind(dim=-1)
    heading = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = torch.cos(heading), torch.sin(heading)
    self.center[env_ids, 0] = position + torch.stack(
      (c * center[:, 0] - s * center[:, 1], s * center[:, 0] + c * center[:, 1]),
      dim=-1,
    )
    self.route_index[env_ids, 0] = 0
    self.sudden[env_ids, 0] = False
    self.active[env_ids, 0] = True
    self._pending[env_ids, 0] = False
    self._time_left[env_ids, 0] = uniform(*cfg.near_start_time)


@dataclass(kw_only=True)
class NearStartObstaclesCfg(RouteObstaclesCfg):
  near_start_prob: float = 0.0
  """Fraction of episodes that start with an obstacle right next to the robot."""
  near_start_gap: tuple[float, float] = (0.03, 0.1)
  """Gap between that obstacle and the robot's outline (m)."""
  near_start_arc: float = math.radians(135.0)
  """The obstacle stands within this angle of straight ahead (rad)."""
  near_start_time: tuple[float, float] = (5.0, 15.0)
  """Time after which that obstacle leaves (s)."""

  def build(self, env: ManagerBasedRlEnv) -> NearStartObstacles:
    return NearStartObstacles(self, env)
