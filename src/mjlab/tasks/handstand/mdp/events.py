from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import apply_body_impulse, resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_some_in_stand_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  fraction: float,
  target_gravity: tuple[float, float, float],
  root_height: float,
  joint_pos: dict[str, float],
  joint_pos_noise: float = 0.0,
  xy_range: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Start ``fraction`` of the reset envs already in the stand pose.

  Run after the regular base and joint resets, which it overrides for the chosen
  envs: they get a random heading and an xy offset within ``+-xy_range``, are
  pitched 90 degrees into the pose of ``target_gravity`` (nose up for
  ``(-1, 0, 0)``) with the root ``root_height`` above the env origin, and get the
  joint positions in ``joint_pos`` (regex -> rad, unmatched joints keep their
  defaults) plus uniform noise, at rest.

  Starting there lets the policy feel the stand rewards long before it could find
  the stand-up motion on its own.
  """
  env_ids = resolve_env_ids(env, env_ids)
  pick = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
  if len(pick) == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]

  # Sample afresh: the root pose the earlier resets wrote reaches xpos/xquat only
  # at the next forward pass.
  n = len(pick)
  yaw = (torch.rand(n, device=env.device) * 2 - 1) * math.pi
  pitch = math.copysign(math.pi / 2, target_gravity[0])
  cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
  cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
  # q = q_yaw * q_pitch, (w, x, y, z).
  quat = torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1)
  pos = env.scene.env_origins[pick].clone()
  pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * xy_range
  pos[:, 2] += root_height
  pose = torch.cat([pos, quat], dim=-1)
  asset.write_root_link_pose_to_sim(pose, env_ids=pick)
  asset.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=env.device), env_ids=pick
  )

  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  qpos = default_joint_pos[pick].clone()
  ids, _, values = resolve_matching_names_values(joint_pos, asset.joint_names)
  qpos[:, ids] = torch.tensor(values, device=env.device, dtype=qpos.dtype)
  qpos += (torch.rand_like(qpos) * 2 - 1) * joint_pos_noise
  soft_limits = asset.data.soft_joint_pos_limits
  assert soft_limits is not None
  qpos = qpos.clamp(soft_limits[pick, :, 0], soft_limits[pick, :, 1])
  asset.write_joint_state_to_sim(qpos, torch.zeros_like(qpos), env_ids=pick)


class tracked_body_impulse(apply_body_impulse):
  """``apply_body_impulse`` that records when each env was last pushed.

  ``last_push_step[env]`` holds ``env.common_step_counter`` at the start of the
  env's latest impulse (a large negative number before any), so curricula can
  tell falls caused by a push from other failures.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.last_push_step = torch.full(
      (env.num_envs,), -(10**9), dtype=torch.long, device=env.device
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    duration_s: tuple[float, float],
    cooldown_s: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    body_point_offset: tuple[float, float, float] | None = None,
  ) -> None:
    was_active = self._active.clone()
    super().__call__(
      env,
      env_ids,
      force_range,
      torque_range,
      duration_s,
      cooldown_s,
      asset_cfg,
      body_point_offset,
    )
    if max(abs(force_range[0]), abs(force_range[1])) > 0.0:
      # Zero-force "pushes" (push curriculum level 0) do not count.
      started = self._active & ~was_active
      self.last_push_step[started] = env.common_step_counter
