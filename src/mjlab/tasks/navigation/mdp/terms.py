"""Observation, reward and termination terms for goal navigation.

The Markov decision process follows DRL-robot-navigation (Cimurs et al., "Goal-Driven
Autonomous Exploration Through Deep Reinforcement Learning", RA-L 2022).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from .goal_command import GoalCommand
from .twist_action import SwerveTwistAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _goal(env: ManagerBasedRlEnv, command_name: str) -> GoalCommand:
  return cast(GoalCommand, env.command_manager.get_term(command_name))


def _twist(env: ManagerBasedRlEnv, action_name: str) -> SwerveTwistAction:
  return cast(SwerveTwistAction, env.action_manager.get_term(action_name))


##
# Observations.
##


def lidar_scan(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Nearest range per sector (m), from right to left. Shape: [B, num_sectors]."""
  return _goal(env, command_name).scan()


def goal_polar(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Distance (m) and bearing (rad, left positive) of the goal. Shape: [B, 2]."""
  return _goal(env, command_name).command


def velocity_command(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Forward speed in [0, 1] and yaw rate in [-1, 1] the robot was last told to drive.

  Shape: [B, 2].
  """
  return _twist(env, action_name).normalized_command


##
# Rewards.
##


def forward_speed(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Commanded forward speed as a fraction of the maximum, in [0, 1]."""
  return _twist(env, action_name).normalized_command[:, 0]


def turning(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Commanded yaw rate as a fraction of the maximum, in [0, 1]."""
  return _twist(env, action_name).normalized_command[:, 1].abs()


def goal_progress(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Speed at which the robot approaches the goal (m/s), negative if it moves away.

  Not part of DRL-robot-navigation, whose only reward for the goal is arriving.
  """
  goal = _goal(env, command_name)
  return (goal.previous_distance - goal.goal_polar()[0]) / env.step_dt


def obstacle_proximity(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  """How far the nearest lidar range (m) is below ``threshold``, in [0, 1]."""
  nearest = _goal(env, command_name).scan().amin(dim=1)
  return (1.0 - nearest / threshold).clamp(min=0.0)


##
# Terminations. They also serve as rewards.
##


def goal_reached(
  env: ManagerBasedRlEnv, command_name: str, distance: float
) -> torch.Tensor:
  return _goal(env, command_name).goal_polar()[0] < distance


def collision(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _goal(env, command_name).clearance() <= 0.0


##
# Curriculum.
##


class goal_distance:
  """Move new goals further away once the robot reaches most of the current ones.

  Random driving hardly ever arrives at a goal several meters away, and then nothing
  tells the policy that arriving is worth anything.
  """

  def __init__(self, cfg: object, env: ManagerBasedRlEnv):
    del cfg, env
    self._episodes = 0
    self._arrivals = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    termination_name: str,
    initial_distance: float,
    increment: float,
    success_rate: float,
    num_episodes: int,
  ) -> torch.Tensor:
    goal = _goal(env, command_name)
    if env.common_step_counter == 0:
      goal.max_goal_distance = initial_distance
    else:
      # The flags of the episodes that are about to be reset are still set.
      arrived = env.termination_manager.get_term(termination_name)[env_ids]
      self._episodes += len(env_ids)
      self._arrivals += int(arrived.sum())
    if self._episodes >= num_episodes:
      if self._arrivals >= success_rate * self._episodes:
        final = goal.cfg.goal_distance_range[1]
        goal.max_goal_distance = min(goal.max_goal_distance + increment, final)
      self._episodes = self._arrivals = 0
    return torch.tensor(goal.max_goal_distance)
