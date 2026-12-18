"""Observation terms for the backflip task."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.actuator import IdealPdActuator
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.backflip.mdp.actions import BackflipJointPositionAction
  from mjlab.tasks.backflip.mdp.commands import BackflipCommand

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def onboard_sensors(
  env: ManagerBasedRlEnv,
  ang_vel_scale: float = 0.25,
  joint_vel_scale: float = 0.05,
  biased: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Everything the robot measures: gyro, gravity direction, joint encoders.

  One term, so that a single delay applies to the whole sensor packet. With
  ``biased`` the joint positions include the encoder calibration error.
  """
  asset: Entity = env.scene[asset_cfg.name]
  data = asset.data
  joint_pos = data.joint_pos_biased if biased else data.joint_pos
  return torch.cat(
    (
      data.root_link_ang_vel_b * ang_vel_scale,
      data.projected_gravity_b,
      joint_pos - data.default_joint_pos,
      data.joint_vel * joint_vel_scale,
    ),
    dim=-1,
  )


def prev_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The action before the most recent one."""
  return env.action_manager.prev_action


def base_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return height.unsqueeze(-1)


def base_lin_vel_yaw_frame(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Base linear velocity in the gravity-aligned heading frame.

  The body frame turns upside down during the flip; this one does not.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return _lin_vel_yaw_frame(asset)


def motor_scales(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Randomized torque and no-load speed scale of each motor."""
  command = cast("BackflipCommand", env.command_manager.get_term(command_name))
  return torch.cat((command.motor_torque_scale, command.motor_velocity_scale), dim=-1)


def pd_gain_scales(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Randomized stiffness and damping of each motor, relative to nominal."""
  asset: Entity = env.scene[asset_cfg.name]
  kp, kd = [], []
  for actuator in asset.actuators:
    assert isinstance(actuator, IdealPdActuator)
    assert actuator.stiffness is not None and actuator.damping is not None
    assert actuator.default_stiffness is not None
    assert actuator.default_damping is not None
    kp.append(actuator.stiffness / actuator.default_stiffness)
    kd.append(actuator.damping / actuator.default_damping)
  return torch.cat((*kp, *kd), dim=-1)


def encoder_bias(
  env: ManagerBasedRlEnv,
  scale: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.encoder_bias * scale


def latency(
  env: ManagerBasedRlEnv,
  action_name: str,
  sensor_group: str = "actor",
  sensor_term: str = "sensors",
) -> torch.Tensor:
  """Action and sensor delay of this episode, each scaled to ``[0, 1]``."""
  action = cast("BackflipJointPositionAction", env.action_manager.get_term(action_name))
  action_delay = action.delay_steps.float() / max(1, action.cfg.max_delay_steps)
  # The observation manager owns the sensor delay; it has no public accessor, and
  # does not exist yet while it measures the size of its own terms.
  manager = getattr(env, "observation_manager", None)
  buffers = {} if manager is None else manager._group_obs_term_delay_buffer
  buffer = buffers.get(sensor_group, {}).get(sensor_term)
  if buffer is None:
    sensor_delay = torch.zeros_like(action_delay)
  else:
    sensor_delay = buffer.current_lags.float() / max(1, buffer.max_lag)
  return torch.stack((action_delay, sensor_delay), dim=-1)


def body_mass_scales(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Mass of the selected bodies relative to nominal."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset.indexing.body_ids[asset_cfg.body_ids]
  default = env.sim.get_default_field("body_mass")[body_ids]
  mass = env.sim.model.body_mass[:, body_ids]
  return (mass / default).expand(env.num_envs, -1)


def body_com_offset(
  env: ManagerBasedRlEnv,
  scale: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Shift of the selected bodies' center of mass from nominal."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset.indexing.body_ids[asset_cfg.body_ids]
  default = env.sim.get_default_field("body_ipos")[body_ids]
  offset = (env.sim.model.body_ipos[:, body_ids] - default) * scale
  return offset.expand(env.num_envs, -1, -1).flatten(start_dim=1)


def geom_friction(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Sliding friction of the first selected geom (they share one sample)."""
  asset: Entity = env.scene[asset_cfg.name]
  geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids]
  friction = env.sim.model.geom_friction[:, geom_ids[:1], 0]
  return friction.expand(env.num_envs, -1)


def _lin_vel_yaw_frame(asset: Entity) -> torch.Tensor:
  quat = yaw_quat(asset.data.root_link_quat_w)
  return quat_apply_inverse(quat, asset.data.root_link_lin_vel_w)
