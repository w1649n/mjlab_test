"""Termination terms for the backflip task.

All three are hardware guards. Their thresholds tighten with the safety
curriculum, which the backflip command term owns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.backflip.mdp.rewards import _flip

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def joint_velocity_violation(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """A joint exceeded the allowed fraction of its motor's no-load speed."""
  return _flip(env, command_name).velocity_violation


def joint_position_violation(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """A joint went past its hard range by more than the allowed margin."""
  return _flip(env, command_name).position_violation


def unsafe_body_contact(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """A body other than a foot was hit hard (enforced at full curriculum)."""
  return _flip(env, command_name).contact_terminated
