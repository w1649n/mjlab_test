"""Domain randomization events for the backflip task."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.actuator import DcMotorActuator
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.backflip.mdp.commands import BackflipCommand

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def randomize_motor_envelope(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  command_name: str,
  torque_scale_range: tuple[float, float] = (1.0, 1.0),
  velocity_scale_range: tuple[float, float] = (1.0, 1.0),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Scale the torque-speed curve of every DC motor, one sample per joint.

  A flip uses the whole curve, so a real motor that is weaker or slower than the
  nominal one changes the motion. The torque scale applies to the stall and the
  continuous torque, the velocity scale to the no-load speed. The scales are kept
  on the backflip command term for the action term and the critic.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = cast("BackflipCommand", env.command_manager.get_term(command_name))
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  shape = (len(env_ids), asset.num_joints)
  low, high = torque_scale_range
  torque_scale = sample_uniform(low, high, shape, env.device)
  low, high = velocity_scale_range
  velocity_scale = sample_uniform(low, high, shape, env.device)
  command.motor_torque_scale[env_ids] = torque_scale
  command.motor_velocity_scale[env_ids] = velocity_scale

  for actuator in asset.actuators:
    if not isinstance(actuator, DcMotorActuator):
      raise TypeError(
        "randomize_motor_envelope needs DcMotorActuator joints, got "
        f"{type(actuator).__name__}."
      )
    assert actuator.saturation_effort is not None
    assert actuator.velocity_limit_motor is not None
    assert actuator.force_limit is not None
    joint_ids = actuator.target_ids
    # Assign in place: with fused actuators these tensors are views.
    actuator.saturation_effort[env_ids] = (
      actuator.cfg.saturation_effort * torque_scale[:, joint_ids]
    )
    actuator.force_limit[env_ids] = (
      actuator.cfg.effort_limit * torque_scale[:, joint_ids]
    )
    actuator.velocity_limit_motor[env_ids] = (
      actuator.cfg.velocity_limit * velocity_scale[:, joint_ids]
    )
