"""Reward terms for the two-leg stand task.

The terms follow the handstand rewards of Legged_gym_handstand-for-DeepRobotics-
JueYing-Lite3, rewritten for mjlab sensors and with the signs made explicit:

* ``gravity_alignment``: the reference adds ``0.8 * ||g - [1, 0, 0]||^2``, the
  distance from the *opposite* of the intended pose. With ``|g| = 1`` that equals
  ``3.2 * (1 + g . g_target) / 2`` for ``g_target = [-1, 0, 0]``, which is what this
  term computes.
* ``lifted_feet_height_exp``: Gaussian kernel on the lowest lifted foot's height,
  voided
  when a thigh or shank touches the ground (the reference's "knee safety" gate).
* ``lifted_feet_airborne`` and ``lifted_feet_early_landing``: the reference's
  ``handstand_feet_on_air`` and ``handstand_feet_air_time``.
* ``track_*_facing``: velocity tracking in a gravity-aligned frame. The reference
  tracks body-frame xy velocity, whose x axis points up once the torso is vertical.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _any_contact(sensor: ContactSensor) -> torch.Tensor:
  """[B] bool: any primary of the sensor is in contact."""
  found = sensor.data.found
  assert found is not None
  return torch.any(found > 0, dim=-1)


def stand_gate(
  env: ManagerBasedRlEnv,
  target_gravity: tuple[float, float, float],
  min_alignment: float = 0.8,
  full_alignment: float = 0.95,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """[B] in [0, 1]: rises from 0 to 1 as ``g . g_target`` goes from
  ``min_alignment`` to ``full_alignment``, i.e. as the torso nears the goal pose."""
  asset: Entity = env.scene[asset_cfg.name]
  target = torch.tensor(target_gravity, device=env.device, dtype=torch.float)
  cos = torch.sum(asset.data.projected_gravity_b * target, dim=-1)
  return torch.clamp((cos - min_alignment) / (full_alignment - min_alignment), 0, 1)


def feet_height_above_support(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  support_cfg: SceneEntityCfg | None,
  support_foot_height: float,
) -> torch.Tensor:
  """[B, F] height of the ``asset_cfg`` sites, measured from the ground under the
  support feet.

  With ``support_cfg`` (the support feet's sites) the height is taken relative to
  their mean height plus ``support_foot_height`` (their resting height on flat
  ground, the foot radius), so it holds on slopes and stairs. Without it, world
  height, which is right only on flat ground at z = 0.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  if support_cfg is not None:
    support = asset.data.site_pos_w[:, support_cfg.site_ids, 2].mean(dim=-1)
    height = height - support.unsqueeze(-1) + support_foot_height
  return height


def gravity_alignment(
  env: ManagerBasedRlEnv,
  target_gravity: tuple[float, float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Linear alignment of body-frame gravity with ``target_gravity``, in [0, 1].

  ``target_gravity`` is the unit gravity direction in the body frame for the goal
  pose: ``(-1, 0, 0)`` for nose up (standing on the hind legs), ``(1, 0, 0)`` for
  nose down (standing on the front legs).
  """
  asset: Entity = env.scene[asset_cfg.name]
  target = torch.tensor(target_gravity, device=env.device, dtype=torch.float)
  cos = torch.sum(asset.data.projected_gravity_b * target, dim=-1)
  return 0.5 * (1.0 + cos)


def lifted_feet_height_exp(
  env: ManagerBasedRlEnv,
  target_height: float,
  std: float,
  leg_sensor_name: str | None = None,
  support_cfg: SceneEntityCfg | None = None,
  support_foot_height: float = 0.022,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Gaussian kernel of the lowest lifted foot's height around ``target_height``.

  ``asset_cfg.site_names`` selects the feet to lift. Scoring the lowest foot (not
  the mean) keeps a tripod, one foot up and one down, from earning half the
  reward. When ``leg_sensor_name`` is given, the reward is zero while any thigh or
  shank touches the ground, so that kneeling cannot pay. Heights follow
  ``feet_height_above_support``.
  """
  height = (
    feet_height_above_support(env, asset_cfg, support_cfg, support_foot_height)
    .min(dim=-1)
    .values
  )
  reward = torch.exp(-torch.square(height - target_height) / std**2)
  if leg_sensor_name is not None:
    leg_sensor: ContactSensor = env.scene[leg_sensor_name]
    reward = reward * (~_any_contact(leg_sensor)).float()
  return reward


def lifted_feet_airborne(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  leg_sensor_name: str | None = None,
) -> torch.Tensor:
  """1 when no lifted foot (and no thigh or shank) touches the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  airborne = ~_any_contact(sensor)
  if leg_sensor_name is not None:
    leg_sensor: ContactSensor = env.scene[leg_sensor_name]
    airborne = airborne & ~_any_contact(leg_sensor)
  return airborne.float()


def lifted_feet_clear(
  env: ManagerBasedRlEnv,
  min_height: float,
  support_cfg: SceneEntityCfg | None = None,
  support_foot_height: float = 0.022,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1 when every lifted foot is higher than ``min_height`` (the reference's lift
  bonus, which starts paying 2.5 cm above the ground). Heights follow
  ``feet_height_above_support``."""
  height = feet_height_above_support(env, asset_cfg, support_cfg, support_foot_height)
  return torch.all(height > min_height, dim=-1).float()


def lifted_feet_early_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float,
) -> torch.Tensor:
  """Penalty for each lifted foot that lands before ``threshold`` seconds aloft.

  Returns ``sum(min(air_time - threshold, 0))`` over the feet landing this step,
  a non-positive value: use a positive weight. The reference also pays feet that
  land after more than ``threshold`` seconds; that is left out here so that the
  term never rewards putting a lifted foot down.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  last_air_time = sensor.data.last_air_time
  assert last_air_time is not None
  first_contact = sensor.compute_first_contact(env.step_dt)
  shortfall = torch.clamp(last_air_time - threshold, max=0.0)
  return torch.sum(shortfall * first_contact.float(), dim=-1)


def base_ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared base angular velocity about the body x and y axes."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=-1)


def facing_yaw(
  env: ManagerBasedRlEnv,
  target_gravity: tuple[float, float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw of the direction the robot faces, defined in every pose of the stand-up.

  Pitching nose up turns the body x axis vertical and the body -z axis forward
  (nose down: +z forward). Their sum ``x + g_target_x * z`` stays horizontal-
  forward from the four-leg stance to the vertical pose, unlike either axis alone.
  """
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.root_link_quat_w
  num_envs = quat.shape[0]
  axis_x = torch.zeros(num_envs, 3, device=env.device)
  axis_x[:, 0] = 1.0
  axis_z = torch.zeros(num_envs, 3, device=env.device)
  axis_z[:, 2] = 1.0
  facing = quat_apply(quat, axis_x) + target_gravity[0] * quat_apply(quat, axis_z)
  return torch.atan2(facing[:, 1], facing[:, 0])


def track_lin_vel_facing(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  target_gravity: tuple[float, float, float],
  gated: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track the commanded planar velocity in the robot's facing frame.

  With ``gated`` the reward only pays in the stand pose (see ``stand_gate``):
  a zero command must not pay for standing still on four legs.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  yaw = facing_yaw(env, target_gravity, asset_cfg)
  cos, sin = torch.cos(yaw), torch.sin(yaw)
  vel_w = asset.data.root_link_lin_vel_w
  vel_x = cos * vel_w[:, 0] + sin * vel_w[:, 1]
  vel_y = -sin * vel_w[:, 0] + cos * vel_w[:, 1]
  error = torch.square(command[:, 0] - vel_x) + torch.square(command[:, 1] - vel_y)
  reward = torch.exp(-error / std**2)
  if gated:
    reward = reward * stand_gate(env, target_gravity, asset_cfg=asset_cfg)
  return reward


def track_ang_vel_world_z(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  target_gravity: tuple[float, float, float] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track the commanded yaw rate about the world z axis.

  With ``target_gravity`` the reward only pays in that stand pose.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  reward = torch.exp(-error / std**2)
  if target_gravity is not None:
    reward = reward * stand_gate(env, target_gravity, asset_cfg=asset_cfg)
  return reward


class actuator_force_rate_l2:
  """Squared change of the actuator forces between policy steps.

  The reference's ``torque_smoothness``. The first step after a reset is free.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset: Entity = env.scene[asset_cfg.name]
    self._last_force = torch.zeros_like(asset.data.actuator_force)
    self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    force = asset.data.actuator_force
    rate = torch.sum(torch.square(force - self._last_force), dim=-1)
    rate = rate * self._valid.float()
    self._last_force[:] = force
    self._valid[:] = True
    return rate

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._valid[env_ids] = False


def lifted_leg_joint_vel_l2(
  env: ManagerBasedRlEnv,
  target_gravity: tuple[float, float, float],
  min_alignment: float = 0.8,
  full_alignment: float = 0.95,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared joint velocity of the lifted legs, once the torso is up.

  ``asset_cfg.joint_names`` selects the lifted legs' joints. The cost fades in as
  ``g . g_target`` rises from ``min_alignment`` to ``full_alignment``, so that
  swinging the legs while standing up is free and holding them still in the stand
  pays. Small balancing motions cost little: the kernel is quadratic.
  """
  asset: Entity = env.scene[asset_cfg.name]
  gate = stand_gate(env, target_gravity, min_alignment, full_alignment, asset_cfg)
  vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return gate * torch.sum(torch.square(vel), dim=-1)


class lifted_leg_tuck_l2:
  """Squared distance of the lifted legs from a folded tuck pose, while balanced.

  The lifted legs should rest folded against the body, as when lying down, and
  reach out only to catch the balance. The cost applies in the stand pose (see
  ``stand_gate``) and fades with the torso's angular speed:
  ``exp(-|w|^2 / balance_std^2)``, so a push or a wobble frees the legs to swing
  and they are pulled back once the torso settles.

  ``tuck_pos`` maps joint-name regexes to the tuck angles; ``asset_cfg`` selects
  the lifted legs' joints, each of which must match one entry.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
      joint_ids = list(range(len(asset.joint_names)))[joint_ids]
    names = [asset.joint_names[i] for i in joint_ids]
    ids, _, values = resolve_matching_names_values(cfg.params["tuck_pos"], names)
    if sorted(ids) != list(range(len(names))):
      missing = [n for i, n in enumerate(names) if i not in ids]
      raise ValueError(f"No tuck angle configured for joints {missing}.")
    target = torch.zeros(len(names), device=env.device)
    target[ids] = torch.tensor(values, dtype=torch.float, device=env.device)
    self._target = target

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    tuck_pos: dict[str, float],
    target_gravity: tuple[float, float, float],
    balance_std: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    del tuck_pos  # Resolved in __init__.
    asset: Entity = env.scene[asset_cfg.name]
    error = asset.data.joint_pos[:, asset_cfg.joint_ids] - self._target
    cost = torch.sum(torch.square(error), dim=-1)
    ang_speed_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
    calm = torch.exp(-ang_speed_sq / balance_std**2)
    return cost * calm * stand_gate(env, target_gravity, asset_cfg=asset_cfg)
