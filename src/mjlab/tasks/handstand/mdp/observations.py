from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def site_height(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  reference_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
  """Height of the selected sites. Shape [B, S].

  World height, or with ``reference_cfg`` the height above the mean of those
  sites (for example the support feet), which stays meaningful on terrain.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  if reference_cfg is not None:
    ref = asset.data.site_pos_w[:, reference_cfg.site_ids, 2].mean(dim=-1)
    height = height - ref.unsqueeze(-1)
  return height
