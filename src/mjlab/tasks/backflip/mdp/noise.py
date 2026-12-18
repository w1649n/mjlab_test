"""Sensor noise for the backflip task."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from typing_extensions import override

from mjlab.utils.noise import NoiseModel, NoiseModelCfg


class EpisodeBiasNoise(NoiseModel):
  """Per-step noise plus a bias that is drawn once per episode.

  Each component of the observation has its own bias range, because one term
  carries the whole sensor packet (gyro, gravity, joint positions and velocities).
  """

  def __init__(self, noise_model_cfg: EpisodeBiasNoiseCfg, num_envs: int, device: str):
    super().__init__(noise_model_cfg, num_envs, device)
    self._bias_min = torch.tensor(noise_model_cfg.bias_min, device=device)
    self._bias_max = torch.tensor(noise_model_cfg.bias_max, device=device)
    if self._bias_min.shape != self._bias_max.shape:
      raise ValueError("bias_min and bias_max must have the same length.")
    self._bias = torch.zeros(num_envs, self._bias_min.numel(), device=device)

  @override
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    indices = slice(None) if env_ids is None else env_ids
    sample = torch.rand_like(self._bias[indices])
    self._bias[indices] = self._bias_min + sample * (self._bias_max - self._bias_min)

  @override
  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    return super().__call__(data) + self._bias


@dataclass(kw_only=True)
class EpisodeBiasNoiseCfg(NoiseModelCfg, class_type=EpisodeBiasNoise):
  """Configuration for :class:`EpisodeBiasNoise`."""

  bias_min: tuple[float, ...]
  bias_max: tuple[float, ...]
