"""Reward terms for the backflip task.

The terms follow the phases of the flip: stand still, take off, rotate, land,
recover. Safety terms are multiplied by the safety curriculum, so the policy first
discovers the flip and is then pushed toward a motion the hardware can survive.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.backflip.mdp.observations import _lin_vel_yaw_frame
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.backflip.mdp.actions import BackflipJointPositionAction
  from mjlab.tasks.backflip.mdp.commands import BackflipCommand

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _flip(env: ManagerBasedRlEnv, command_name: str) -> BackflipCommand:
  """The backflip command term, with its state advanced to the current step."""
  command = cast("BackflipCommand", env.command_manager.get_term(command_name))
  command.update()
  return command


##
# Takeoff and rotation.
##


def flip_pitch_rate(
  env: ManagerBasedRlEnv, command_name: str, max_pitch_rate: float = 7.2
) -> torch.Tensor:
  """Backward pitch rate between takeoff and the end of the rotation."""
  flip = _flip(env, command_name)
  rate = -flip.robot.data.root_link_ang_vel_b[:, 1]
  value = torch.clamp(rate, -max_pitch_rate, max_pitch_rate)
  active = (flip.time > flip.cfg.takeoff_start) & (flip.time < flip.cfg.rotation_end)
  return value * active


def yaw_rate(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.root_link_ang_vel_b[:, 2])


def takeoff_upward_velocity(
  env: ManagerBasedRlEnv, command_name: str, max_upward_velocity: float = 3.0
) -> torch.Tensor:
  """Upward base velocity during the takeoff window."""
  flip = _flip(env, command_name)
  value = torch.clamp(
    flip.robot.data.root_link_lin_vel_w[:, 2], max=max_upward_velocity
  )
  active = (flip.time > flip.cfg.takeoff_start) & (flip.time < flip.cfg.takeoff_end)
  return value * active


def orientation_schedule_error(
  env: ManagerBasedRlEnv, command_name: str, rotation_time: float = 0.5
) -> torch.Tensor:
  """Squared error between gravity in the body frame and a full-turn schedule.

  The schedule pitches the body backward through one revolution in
  ``rotation_time`` seconds after takeoff, and is upright before and after.
  """
  flip = _flip(env, command_name)
  elapsed = torch.clamp(flip.time - flip.cfg.takeoff_start, 0.0, rotation_time)
  angle = -2.0 * math.pi * elapsed / rotation_time
  # Gravity (0, 0, -1) seen from a body pitched by ``angle`` about its y axis.
  desired = torch.stack(
    (torch.sin(angle), torch.zeros_like(angle), -torch.cos(angle)), dim=-1
  )
  return torch.square(flip.robot.data.projected_gravity_b - desired).sum(dim=1)


def rotation_progress(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Newly gained flip angle in the air, in radians."""
  return _flip(env, command_name).rotation_progress_step


def flip_completion(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """One-off bonus when the flip angle passes the completion angle."""
  return _flip(env, command_name).just_completed.float()


def flip_success(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """One-off bonus for a clean flip followed by a held, recovered stance."""
  return _flip(env, command_name).just_succeeded.float()


##
# Standing before the flip and after landing.
##


class feet_height_before_takeoff:
  """Feet lifted off the ground before the takeoff window opens."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del env
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    if isinstance(asset_cfg.site_ids, slice):
      raise ValueError("feet_height_before_takeoff needs the foot site names.")

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    ground_height: float = 0.02,
  ) -> torch.Tensor:
    flip = _flip(env, command_name)
    foot_z = flip.robot.data.site_pos_w[:, asset_cfg.site_ids, 2]
    foot_z = foot_z - env.scene.env_origins[:, 2:3]
    height = torch.clamp(foot_z - ground_height, min=0.0)
    return height.sum(dim=1) * (flip.time < flip.cfg.takeoff_start)


def standing_height_error(
  env: ManagerBasedRlEnv,
  command_name: str,
  target_height: float,
  landing_height: float | None = None,
  settle_time: float = 0.4,
) -> torch.Tensor:
  """Squared base height error while standing: before the crouch, after landing.

  The robot may land lower than it stood before the flip, at ``landing_height``,
  and then rise back to ``target_height`` as the command term schedules.
  """
  flip = _flip(env, command_name)
  if landing_height is None:
    landing_height = target_height
  rise = (target_height - landing_height) * flip.stand_up_progress
  before = torch.square(target_height - flip.base_height)
  after = torch.square(landing_height + rise - flip.base_height)
  landed = flip.landing_detected
  return torch.where(landed, after, before * (flip.time < settle_time))


def standing_pose_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared distance to the default pose before takeoff, and to the scheduled
  stance after touchdown."""
  flip = _flip(env, command_name)
  data = flip.robot.data
  before = torch.square(data.joint_pos - data.default_joint_pos).sum(dim=1)
  after = torch.square(data.joint_pos - flip.stance_joint_pos).sum(dim=1)
  landed = flip.landing_detected
  return torch.where(landed, after, before * (flip.time < flip.cfg.takeoff_start))


def air_pose(
  env: ManagerBasedRlEnv, command_name: str, std: float = 0.8
) -> torch.Tensor:
  """Legs tucked during the flight, then reaching for the landing pose."""
  flip = _flip(env, command_name)
  error = torch.square(flip.robot.data.joint_pos - flip.air_joint_pos).mean(dim=1)
  return torch.exp(-error / std**2) * flip.air_pose_active


def joint_deviation(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  velocity_weight: float = 0.01,
) -> torch.Tensor:
  """Squared offset from the default position, plus squared speed, of the joints
  that should stay where they are for the whole episode."""
  asset: Entity = env.scene[asset_cfg.name]
  data = asset.data
  ids = asset_cfg.joint_ids
  offset = data.joint_pos[:, ids] - data.default_joint_pos[:, ids]
  speed = data.joint_vel[:, ids]
  return (torch.square(offset) + velocity_weight * torch.square(speed)).sum(dim=1)


def recovery_upright(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  flip = _flip(env, command_name)
  error = torch.square(flip.robot.data.projected_gravity_b[:, :2]).sum(dim=1)
  return torch.exp(-4.0 * error) * flip.recovery_active


def recovery_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  target_height: float,
  landing_height: float | None = None,
  std: float = 0.10,
) -> torch.Tensor:
  """Base height near the scheduled one: ``landing_height`` at touchdown, rising
  to ``target_height``."""
  flip = _flip(env, command_name)
  if landing_height is None:
    landing_height = target_height
  rise = (target_height - landing_height) * flip.stand_up_progress
  error = torch.square((flip.base_height - landing_height - rise) / std)
  return torch.exp(-error) * flip.recovery_active


def recovery_default_pose(
  env: ManagerBasedRlEnv, command_name: str, std: float = 0.30
) -> torch.Tensor:
  flip = _flip(env, command_name)
  data = flip.robot.data
  error = torch.square(data.joint_pos - flip.stance_joint_pos).mean(dim=1)
  return torch.exp(-error / std**2) * flip.recovery_active


def recovery_still(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  flip = _flip(env, command_name)
  ang_vel = flip.robot.data.root_link_ang_vel_b
  lin_vel = _lin_vel_yaw_frame(flip.robot)
  motion = torch.square(ang_vel).sum(dim=1) + 0.25 * torch.square(lin_vel).sum(dim=1)
  return torch.exp(-0.5 * motion) * flip.recovery_active


def landed_base_sway(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared horizontal base speed once the robot is back on its feet.

  ``recovery_still`` saturates near rest: it barely tells a slow rocking of the
  body over its feet from standing still.
  """
  flip = _flip(env, command_name)
  lin_vel = _lin_vel_yaw_frame(flip.robot)
  active = flip.landing_detected & (flip.time >= flip.cfg.stand_up_start)
  return torch.square(lin_vel[:, :2]).sum(dim=1) * active


def landed_action_rate(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared action change once the robot is back on its feet."""
  flip = _flip(env, command_name)
  manager = env.action_manager
  delta = torch.square(manager.action - manager.prev_action).sum(dim=1)
  active = flip.landing_detected & (flip.time >= flip.cfg.stand_up_start)
  return delta * active


def recovery_feet_contact(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Fraction of the feet on the ground during recovery."""
  flip = _flip(env, command_name)
  in_contact = flip.foot_forces > flip.cfg.contact_force_threshold
  return in_contact.float().mean(dim=1) * flip.recovery_active


##
# Symmetry and smoothness.
##


class _LeftRightPairs:
  """Joint index pairs (right, left) with the sign that makes them mirror images."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params.get("asset_name", "robot")]
    pairs: tuple[tuple[str, str, float], ...] = cfg.params["pairs"]
    names = asset.joint_names
    device = env.device
    self.right = torch.tensor([names.index(p[0]) for p in pairs], device=device)
    self.left = torch.tensor([names.index(p[1]) for p in pairs], device=device)
    self.sign = torch.tensor([p[2] for p in pairs], device=device)

  def asymmetry(self, values: torch.Tensor) -> torch.Tensor:
    """Squared mirror error of per-joint values, shape ``(num_envs, num_pairs)``."""
    return torch.square(values[:, self.right] - self.sign * values[:, self.left])


class action_symmetry(_LeftRightPairs):
  """Left and right legs should receive mirrored actions.

  ``pairs`` lists ``(right_joint, left_joint, sign)``; the pair is symmetric when
  ``right == sign * left``.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    action = env.action_manager.get_term(cfg.params["action_name"])
    target_ids = cast("BackflipJointPositionAction", action).target_ids.tolist()
    # Actions are in controlled-joint order; map the joint indices onto it.
    self.right = torch.tensor(
      [target_ids.index(i) for i in self.right.tolist()], device=env.device
    )
    self.left = torch.tensor(
      [target_ids.index(i) for i in self.left.tolist()], device=env.device
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    action_name: str,
    pairs: tuple[tuple[str, str, float], ...],
    asset_name: str = "robot",
  ) -> torch.Tensor:
    del pairs, asset_name
    actions = env.action_manager.get_term(action_name).raw_action
    return self.asymmetry(actions).sum(dim=1)


class rear_leg_symmetry(_LeftRightPairs):
  """Rear legs should stay mirrored once the flip has started."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    pairs: tuple[tuple[str, str, float], ...],
    asset_name: str = "robot",
  ) -> torch.Tensor:
    del pairs, asset_name
    flip = _flip(env, command_name)
    value = self.asymmetry(flip.robot.data.joint_pos).sum(dim=1)
    return flip.safety_scale * value * (flip.time > flip.cfg.takeoff_start)


def lateral_tilt(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared sideways component of gravity in the body frame (roll)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.projected_gravity_b[:, 1])


def feet_lateral_distance(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Squared sideways distance of the feet from the body's sagittal plane."""
  asset: Entity = env.scene[asset_cfg.name]
  data = asset.data
  feet = data.site_pos_w[:, asset_cfg.site_ids]
  relative = feet - data.root_link_pos_w[:, None]
  quat = data.root_link_quat_w[:, None].expand(-1, feet.shape[1], -1)
  feet_b = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3))
  return torch.square(feet_b.reshape(env.num_envs, -1, 3)[:, :, 1]).sum(dim=1)


def action_jerk(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared second difference of the actions."""
  manager = env.action_manager
  jerk = manager.action - 2.0 * manager.prev_action + manager.prev_prev_action
  return _flip(env, command_name).safety_scale * torch.square(jerk).sum(dim=1)


class rear_leg_action_rate:
  """Squared action change of the rear legs once the flip has started."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    action = cast(
      "BackflipJointPositionAction",
      env.action_manager.get_term(cfg.params["action_name"]),
    )
    keys: tuple[str, ...] = cfg.params["rear_joint_keys"]
    ids = [
      i for i, name in enumerate(action.target_names) if any(k in name for k in keys)
    ]
    if not ids:
      raise ValueError(f"No controlled joint contains any of {keys}.")
    self.rear_ids = torch.tensor(ids, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    action_name: str,
    rear_joint_keys: tuple[str, ...],
  ) -> torch.Tensor:
    del action_name, rear_joint_keys
    flip = _flip(env, command_name)
    manager = env.action_manager
    delta = manager.action[:, self.rear_ids] - manager.prev_action[:, self.rear_ids]
    active = flip.time > flip.cfg.takeoff_start
    return flip.safety_scale * torch.square(delta).sum(dim=1) * active


##
# Hardware safety.
##


def joint_vel_limits(
  env: ManagerBasedRlEnv, command_name: str, soft_ratio: float = 0.80
) -> torch.Tensor:
  """Joint speed above ``soft_ratio`` of the motor's no-load speed."""
  flip = _flip(env, command_name)
  limit = flip.joint_velocity_limits * soft_ratio * flip.motor_velocity_scale
  excess = torch.clamp(
    torch.abs(flip.robot.data.joint_vel) / limit - 1.0, min=0.0, max=4.0
  )
  return flip.safety_scale * torch.square(excess).sum(dim=1)


def recovery_joint_vel(
  env: ManagerBasedRlEnv, command_name: str, reference_speed: float = 10.0
) -> torch.Tensor:
  """Joint speed after the rotation, to settle the landing."""
  flip = _flip(env, command_name)
  speed = torch.abs(flip.robot.data.joint_vel) / reference_speed
  value = torch.square(torch.clamp(speed, max=2.0)).sum(dim=1)
  active = flip.time >= flip.cfg.recovery_velocity_start
  return flip.safety_scale * value * active


def joint_pos_soft_limits(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Distance of the joints beyond their soft range."""
  flip = _flip(env, command_name)
  data = flip.robot.data
  limits = data.soft_joint_pos_limits
  below = torch.clamp(limits[..., 0] - data.joint_pos, min=0.0)
  above = torch.clamp(data.joint_pos - limits[..., 1], min=0.0)
  return flip.safety_scale * (below + above).sum(dim=1)


def joint_target_limits(
  env: ManagerBasedRlEnv, command_name: str, action_name: str
) -> torch.Tensor:
  """Squared distance of the requested joint targets beyond the soft range."""
  flip = _flip(env, command_name)
  action = cast("BackflipJointPositionAction", env.action_manager.get_term(action_name))
  limits = flip.robot.data.soft_joint_pos_limits[:, action.target_ids]
  target = action.raw_joint_pos_target
  below = torch.clamp(limits[..., 0] - target, min=0.0)
  above = torch.clamp(target - limits[..., 1], min=0.0)
  return flip.safety_scale * torch.square(below + above).sum(dim=1)


def head_clearance(
  env: ManagerBasedRlEnv, command_name: str, min_height: float = 0.08
) -> torch.Tensor:
  """Head points closer to the ground than ``min_height``."""
  flip = _flip(env, command_name)
  lowest = torch.min(flip.head_point_heights, dim=1).values
  shortfall = torch.clamp(min_height - lowest, min=0.0)
  return flip.safety_scale * torch.square(shortfall / min_height)


def head_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  force_scale: float = 40.0,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  flip = _flip(env, command_name)
  value = torch.clamp(flip.head_force / force_scale, min=0.0, max=max_penalty)
  return flip.safety_scale * value


def undesired_body_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  force_scale: float = 100.0,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Largest contact force on any body other than a foot."""
  flip = _flip(env, command_name)
  force = torch.max(flip.body_forces, dim=1).values
  value = torch.clamp(force / force_scale, min=0.0, max=max_penalty)
  return flip.safety_scale * value


def landing_impact(
  env: ManagerBasedRlEnv,
  command_name: str,
  force_threshold: float = 200.0,
  max_penalty: float = 5.0,
) -> torch.Tensor:
  """Foot force above ``force_threshold`` in the first steps after touchdown."""
  flip = _flip(env, command_name)
  excess = torch.clamp(
    (flip.current_landing_foot_force - force_threshold) / force_threshold,
    min=0.0,
    max=max_penalty,
  )
  active = flip.landing_impact_steps_remaining > 0
  return flip.safety_scale * torch.square(excess) * active
