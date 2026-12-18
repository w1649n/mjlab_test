from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def flipped_over(
  env: ManagerBasedRlEnv,
  max_gravity_z: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the belly faces up.

  ``bad_orientation`` cannot be used: the goal pose is 90 degrees from upright.
  Body-frame gravity z is -1 upright, 0 in the vertical stand and +1 upside down.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b[:, 2] > max_gravity_z
