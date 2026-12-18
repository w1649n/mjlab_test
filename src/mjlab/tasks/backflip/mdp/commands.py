"""Phase signal and flip bookkeeping for the backflip task.

The backflip is a phase-conditioned skill: the policy sees a clock that runs for
``phase_duration`` seconds and has to take off, rotate, land and recover inside
that window. Rewards and terminations need more than the instantaneous state, so
this term also integrates the flip angle and latches the takeoff, landing,
completion and success events of each episode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class BackflipCommandCfg(CommandTermCfg):
  """Configuration of the backflip phase clock and flip state tracker."""

  entity_name: str = "robot"
  # The command never resamples inside an episode; it restarts on reset.
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

  feet_sensor_name: str = "feet_ground_contact"
  """Contact sensor with one primary per foot (net force)."""
  body_sensor_name: str = "body_contact"
  """Contact sensor with one primary per non-foot body (net force)."""
  rear_foot_names: tuple[str, ...] = ()
  """Substrings that identify the rear feet among the foot sensor primaries."""
  head_body_names: tuple[str, ...] = ()
  """Substrings that identify the bodies which must never touch anything. The
  reference robot has a head; a robot without one uses its torso."""
  head_points_b: tuple[tuple[float, float, float], ...] = ()
  """Points in the base frame that should keep clear of the ground."""

  joint_velocity_limits: dict[str, float] = field(default_factory=dict)
  """No-load speed of each joint motor, by joint name pattern."""

  # Phase schedule, in seconds from the start of the episode.
  phase_duration: float = 2.0
  takeoff_start: float = 0.50
  takeoff_end: float = 0.75
  rotation_end: float = 1.00
  landing_start: float = 1.40
  recovery_velocity_start: float = 1.00

  # Takeoff and landing detection.
  contact_force_threshold: float = 5.0
  takeoff_confirm_steps: int = 2
  takeoff_min_height: float = 0.25
  landing_impact_window_steps: int = 6

  # Flip angle bookkeeping.
  flip_angle_rate_clip: float = 20.0
  flip_completion_angle: float = 5.50
  flip_success_angle: float = 5.80
  flip_angle_requires_airborne: bool = True
  """Count rotation only while every foot is off the ground, as the reference
  task does. A robot that pitches far back on its hind legs before it leaves the
  ground cannot reach the completion angle that way; with False, rotation counts
  from ``takeoff_start`` on, whether or not the feet still touch."""

  # Leg poses, by joint name pattern. Joints that match nothing keep their default
  # position, so empty dicts give the default pose.
  tuck_joint_pos: dict[str, float] = field(default_factory=dict)
  """Pose to hold in the air until the flip angle reaches ``tuck_end_angle``."""
  landing_joint_pos: dict[str, float] = field(default_factory=dict)
  """Pose to reach out to for touchdown, and to hold after landing."""
  tuck_end_angle: float = 4.5
  # After landing, the stance goes from the landing pose back to the default pose
  # between these two times. The policy can follow it on its phase clock.
  stand_up_start: float = 1.3
  stand_up_end: float = 2.0

  flip_angle_until_rear_landing: bool = False
  """Keep counting rotation after the first foot touches down, until a rear foot
  does. A robot that lands on its front feet and rolls onto the rear ones
  finishes the turn on the ground."""

  # Success requires holding a recovered stance for this long.
  success_hold_time_s: float = 0.20
  success_max_joint_speed: float = 2.0
  recovery_upright_cos: float = 0.90
  recovery_min_height: float = 0.24
  recovery_max_pitch_rate: float = 2.0
  recovery_pose_error: float = 0.30
  success_min_feet_in_contact: int = 3

  # Contact safety.
  head_contact_success_force: float = 1.0
  unsafe_body_contact_force: float = 100.0
  unsafe_body_contact_start_force: float = 100.0
  """Termination force when the contact termination switches on. It tightens
  linearly to ``unsafe_body_contact_force`` at the end of the curriculum."""
  unsafe_contact_termination_curriculum: float = 1.00
  """Safety curriculum progress from which hard body contacts terminate."""

  # Joint safety. Thresholds tighten from the start value to the final value as
  # the safety curriculum goes from 0 to 1.
  velocity_termination_start_ratio: float = 1.50
  velocity_termination_ratio: float = 1.00
  position_termination_start_margin: float = 0.30
  position_termination_margin: float = 0.0

  # Safety curriculum, in environment steps (24 steps per PPO iteration).
  safety_curriculum_start: float = 0.0
  safety_curriculum_warmup_steps: int = 24_000
  safety_curriculum_ramp_steps: int = 72_000

  def build(self, env: ManagerBasedRlEnv) -> BackflipCommand:
    return BackflipCommand(self, env)


class BackflipCommand(CommandTerm):
  """Phase clock plus per-episode flip state.

  ``update()`` advances the state once per environment step. Terminations run
  first in the step, so they call it; the rewards read the same state. The action
  term calls ``record_substep()`` before every physics step so that joint speed and
  joint range violations between two policy steps are not missed.
  """

  cfg: BackflipCommandCfg

  def __init__(self, cfg: BackflipCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    num_envs, device = self.num_envs, self.device
    num_joints = self.robot.num_joints

    self._feet_sensor: ContactSensor = env.scene[cfg.feet_sensor_name]
    self._body_sensor: ContactSensor = env.scene[cfg.body_sensor_name]
    foot_names = self._feet_sensor.primary_names
    body_names = self._body_sensor.primary_names
    self._rear_foot_ids = _ids_containing(foot_names, cfg.rear_foot_names, device)
    self._head_ids = _ids_containing(body_names, cfg.head_body_names, device)
    self.num_feet = len(foot_names)

    limits = torch.full((num_joints,), float("inf"), device=device)
    if cfg.joint_velocity_limits:
      ids, _, values = resolve_matching_names_values(
        cfg.joint_velocity_limits, self.robot.joint_names
      )
      limits[ids] = torch.tensor(values, device=device)
    if not torch.isfinite(limits).all():
      raise ValueError("joint_velocity_limits must cover every joint of the robot.")
    self.joint_velocity_limits = limits.unsqueeze(0)

    self._head_points_b = torch.tensor(
      cfg.head_points_b, dtype=torch.float, device=device
    ).reshape(-1, 3)

    self.tuck_joint_pos = self._pose(cfg.tuck_joint_pos)
    self.landing_joint_pos = self._pose(cfg.landing_joint_pos)

    # Per-environment motor scales, written by the domain randomization event and
    # read by the action term and the critic. Entity joint order.
    self.motor_torque_scale = torch.ones(num_envs, num_joints, device=device)
    self.motor_velocity_scale = torch.ones(num_envs, num_joints, device=device)

    def zeros(dtype: torch.dtype = torch.float) -> torch.Tensor:
      return torch.zeros(num_envs, dtype=dtype, device=device)

    self.flip_angle = zeros()
    self.max_flip_angle = zeros()
    self.rotation_progress_step = zeros()
    self.flip_completed = zeros(torch.bool)
    self.flip_success = zeros(torch.bool)
    self.just_completed = zeros(torch.bool)
    self.just_succeeded = zeros(torch.bool)
    self.was_airborne = zeros(torch.bool)
    self.airborne_now = zeros(torch.bool)
    self.airborne_counter = zeros(torch.long)
    self.head_contact_episode = zeros(torch.bool)
    self.landing_detected = zeros(torch.bool)
    self.rear_landed = zeros(torch.bool)
    self.just_landed = zeros(torch.bool)
    self.landing_impact_steps_remaining = zeros(torch.long)
    self.success_hold_counter = zeros(torch.long)
    self.unsafe_episode = zeros(torch.bool)
    self.unsafe_contact = zeros(torch.bool)
    self.velocity_violation = zeros(torch.bool)
    self.position_violation = zeros(torch.bool)
    self.contact_terminated = zeros(torch.bool)

    self.foot_forces = torch.zeros(num_envs, self.num_feet, device=device)
    self.body_forces = torch.zeros(num_envs, len(body_names), device=device)
    self.head_force = zeros()
    self.current_landing_foot_force = zeros()

    # Episode diagnostics.
    self.max_joint_speed_ratio = zeros()
    self.max_joint_pos_excess = zeros()
    self.max_joint_target_excess = zeros()
    self.max_landing_foot_force = zeros()
    self.max_rear_landing_foot_force = zeros()

    self._last_update_step = -1

  # Properties.

  @property
  def command(self) -> torch.Tensor:
    """Phase features, shape ``(num_envs, 6)``."""
    time = torch.clamp(self.time, max=self.cfg.phase_duration)
    phase = math.pi * time / self.cfg.phase_duration
    return torch.stack(
      (
        torch.sin(phase),
        torch.cos(phase),
        torch.sin(phase / 2.0),
        torch.cos(phase / 2.0),
        torch.sin(phase / 4.0),
        torch.cos(phase / 4.0),
      ),
      dim=-1,
    )

  @property
  def time(self) -> torch.Tensor:
    """Time since the start of the episode, in seconds."""
    return self._env.episode_length_buf.float() * self._env.step_dt

  @property
  def safety_scale(self) -> float:
    """Safety curriculum progress in ``[safety_curriculum_start, 1]``."""
    cfg = self.cfg
    ramp = max(1, cfg.safety_curriculum_ramp_steps)
    elapsed = self._env.common_step_counter - cfg.safety_curriculum_warmup_steps
    progress = min(max(elapsed / ramp, 0.0), 1.0)
    return cfg.safety_curriculum_start + (1.0 - cfg.safety_curriculum_start) * progress

  @property
  def velocity_termination_ratio(self) -> float:
    cfg = self.cfg
    start, end = cfg.velocity_termination_start_ratio, cfg.velocity_termination_ratio
    return start + (end - start) * self.safety_scale

  @property
  def position_termination_margin(self) -> float:
    cfg = self.cfg
    start = cfg.position_termination_start_margin
    return start + (cfg.position_termination_margin - start) * self.safety_scale

  @property
  def enforce_body_contact(self) -> bool:
    return self.safety_scale >= self.cfg.unsafe_contact_termination_curriculum

  @property
  def unsafe_body_contact_force(self) -> float:
    """Body contact force that terminates the episode, once enforced."""
    cfg = self.cfg
    start = cfg.unsafe_contact_termination_curriculum
    progress = (self.safety_scale - start) / max(1.0 - start, 1.0e-6)
    progress = min(max(progress, 0.0), 1.0)
    force = cfg.unsafe_body_contact_start_force
    return force + (cfg.unsafe_body_contact_force - force) * progress

  @property
  def air_joint_pos(self) -> torch.Tensor:
    """Pose for the flight: tucked, then reaching out for the landing."""
    tucked = self.max_flip_angle < self.cfg.tuck_end_angle
    return torch.where(tucked[:, None], self.tuck_joint_pos, self.landing_joint_pos)

  @property
  def stand_up_progress(self) -> torch.Tensor:
    """0 in the landing pose, 1 back in the default pose; shape ``(num_envs,)``."""
    cfg = self.cfg
    span = max(cfg.stand_up_end - cfg.stand_up_start, 1.0e-6)
    return torch.clamp((self.time - cfg.stand_up_start) / span, 0.0, 1.0)

  @property
  def stance_joint_pos(self) -> torch.Tensor:
    """Pose to hold after landing: the landing pose, rising to the default one."""
    default = self.robot.data.default_joint_pos
    return torch.lerp(self.landing_joint_pos, default, self.stand_up_progress[:, None])

  @property
  def air_pose_active(self) -> torch.Tensor:
    """In the air between takeoff and the first touchdown.

    Nothing may touch the ground: a robot lying on its back with its feet up is
    not flying, and it has not landed either.
    """
    touching = self.body_forces.amax(dim=1) > self.cfg.contact_force_threshold
    fell = touching | self.head_contact_episode
    return self.airborne_now & ~self.landing_detected & ~fell

  @property
  def recovery_active(self) -> torch.Tensor:
    return self.flip_completed & self.landing_detected

  @property
  def base_height(self) -> torch.Tensor:
    origin_z = self._env.scene.env_origins[:, 2]
    return self.robot.data.root_link_pos_w[:, 2] - origin_z

  @property
  def head_point_heights(self) -> torch.Tensor:
    """Heights of the head points above the ground, shape ``(num_envs, P)``."""
    # Third row of the base rotation matrix maps base-frame offsets to world z.
    w, x, y, z = self.robot.data.root_link_quat_w.unbind(dim=-1)
    row = torch.stack(
      (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
      dim=-1,
    )
    return self.base_height[:, None] + row @ self._head_points_b.T

  # Methods.

  def _pose(self, joint_pos: dict[str, float]) -> torch.Tensor:
    """The default joint positions with ``joint_pos`` written over them."""
    pose = self.robot.data.default_joint_pos.clone()
    if joint_pos:
      ids, _, values = resolve_matching_names_values(joint_pos, self.robot.joint_names)
      pose[:, ids] = torch.tensor(values, device=self.device)
    return pose

  def joint_speed_ratio(self) -> torch.Tensor:
    """Largest joint speed relative to its motor's no-load speed."""
    limit = torch.clamp(self.joint_velocity_limits * self.motor_velocity_scale, min=1.0)
    return torch.max(torch.abs(self.robot.data.joint_vel) / limit, dim=1).values

  def joint_pos_excess(self) -> torch.Tensor:
    """Largest distance of any joint beyond its hard range, in radians."""
    joint_pos = self.robot.data.joint_pos
    limits = self.robot.data.joint_pos_limits
    below = torch.clamp(limits[..., 0] - joint_pos, min=0.0)
    above = torch.clamp(joint_pos - limits[..., 1], min=0.0)
    return torch.max(below + above, dim=1).values

  def record_substep(self) -> None:
    """Latch joint speed and joint range peaks at the physics rate."""
    speed_ratio = self.joint_speed_ratio()
    self.max_joint_speed_ratio = torch.maximum(self.max_joint_speed_ratio, speed_ratio)
    self.velocity_violation |= speed_ratio > self.velocity_termination_ratio

    excess = self.joint_pos_excess()
    self.max_joint_pos_excess = torch.maximum(self.max_joint_pos_excess, excess)
    self.position_violation |= excess > self.position_termination_margin

  def update(self) -> None:
    """Advance the flip state by one environment step (idempotent per step)."""
    step = self._env.common_step_counter
    if step == self._last_update_step:
      return
    self._last_update_step = step
    cfg = self.cfg
    data = self.robot.data
    time = self.time

    # Include the state after the last physics substep.
    self.record_substep()

    feet = self._feet_sensor.data.force
    bodies = self._body_sensor.data.force
    assert feet is not None and bodies is not None
    self.foot_forces = torch.linalg.vector_norm(feet, dim=-1)
    self.body_forces = torch.linalg.vector_norm(bodies, dim=-1)
    self.current_landing_foot_force = torch.max(self.foot_forces, dim=1).values
    rear_force = torch.max(self.foot_forces[:, self._rear_foot_ids], dim=1).values

    feet_contact_count = (self.foot_forces > cfg.contact_force_threshold).sum(dim=1)
    any_foot_contact = feet_contact_count > 0
    airborne_now = (time >= cfg.takeoff_start) & ~any_foot_contact
    self.airborne_now = airborne_now
    self.airborne_counter = torch.where(
      airborne_now, self.airborne_counter + 1, torch.zeros_like(self.airborne_counter)
    )
    confirmed_takeoff = (self.airborne_counter >= cfg.takeoff_confirm_steps) & (
      self.base_height >= cfg.takeoff_min_height
    )
    self.was_airborne |= confirmed_takeoff
    self.just_landed = self.was_airborne & ~self.landing_detected & any_foot_contact
    self.landing_detected |= self.just_landed
    rear_contact = rear_force > cfg.contact_force_threshold
    self.rear_landed |= self.landing_detected & rear_contact

    self.head_force = torch.max(self.body_forces[:, self._head_ids], dim=1).values
    self.head_contact_episode |= self.head_force > cfg.head_contact_success_force

    # A backflip pitches the nose up, which is a negative rate about the body y
    # axis. Rotation counts until the first landing or head contact.
    previous_max = self.max_flip_angle.clone()
    pitch_rate = torch.clamp(
      -data.root_link_ang_vel_b[:, 1],
      min=-cfg.flip_angle_rate_clip,
      max=cfg.flip_angle_rate_clip,
    )
    if cfg.flip_angle_requires_airborne:
      not_yet_airborne = ~self.was_airborne & ~airborne_now
      self.flip_angle[not_yet_airborne] = 0.0
      self.max_flip_angle[not_yet_airborne] = 0.0
      rotating = airborne_now
    else:
      rotating = time >= cfg.takeoff_start
    if cfg.flip_angle_until_rear_landing:
      landed = self.rear_landed
    else:
      landed = self.landing_detected
    rotation_active = rotating & ~landed & ~self.head_contact_episode
    self.flip_angle += pitch_rate * self._env.step_dt * rotation_active.float()
    self.max_flip_angle = torch.maximum(self.max_flip_angle, self.flip_angle)
    self.rotation_progress_step = torch.clamp(
      self.max_flip_angle - previous_max, min=0.0
    )
    self.just_completed = (
      ~self.flip_completed
      & self.was_airborne
      & (self.max_flip_angle >= cfg.flip_completion_angle)
    )
    self.flip_completed |= self.just_completed

    self.landing_impact_steps_remaining = torch.where(
      self.just_landed,
      torch.full_like(
        self.landing_impact_steps_remaining, cfg.landing_impact_window_steps
      ),
      torch.clamp(self.landing_impact_steps_remaining - 1, min=0),
    )
    landing_active = self.landing_impact_steps_remaining > 0
    self.max_landing_foot_force = torch.maximum(
      self.max_landing_foot_force, self.current_landing_foot_force * landing_active
    )
    self.max_rear_landing_foot_force = torch.maximum(
      self.max_rear_landing_foot_force, rear_force * landing_active
    )

    self.unsafe_contact = (
      torch.max(self.body_forces, dim=1).values > self.unsafe_body_contact_force
    )
    self.contact_terminated = self.unsafe_contact & self.enforce_body_contact
    unsafe_now = (
      self.contact_terminated
      | self.position_violation
      | self.velocity_violation
      | self.head_contact_episode
    )
    self.unsafe_episode |= unsafe_now
    self.flip_success &= ~unsafe_now

    pose_error = torch.max(
      torch.abs(data.joint_pos - self.stance_joint_pos), dim=1
    ).values
    max_joint_speed = torch.max(torch.abs(data.joint_vel), dim=1).values
    success_candidate = (
      self.flip_completed
      & (self.max_flip_angle >= cfg.flip_success_angle)
      & self.landing_detected
      & (time >= cfg.landing_start)
      & (-data.projected_gravity_b[:, 2] >= cfg.recovery_upright_cos)
      & (self.base_height >= cfg.recovery_min_height)
      & (torch.abs(data.root_link_ang_vel_b[:, 1]) <= cfg.recovery_max_pitch_rate)
      & (max_joint_speed <= cfg.success_max_joint_speed)
      & (pose_error <= cfg.recovery_pose_error)
      & (feet_contact_count >= cfg.success_min_feet_in_contact)
      & ~self.unsafe_episode
    )
    self.success_hold_counter = torch.where(
      success_candidate,
      self.success_hold_counter + 1,
      torch.zeros_like(self.success_hold_counter),
    )
    hold_steps = max(1, round(cfg.success_hold_time_s / self._env.step_dt))
    self.just_succeeded = ~self.flip_success & (self.success_hold_counter >= hold_steps)
    self.flip_success |= self.just_succeeded

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    # Report the finished episodes before their state is cleared.
    self.metrics = {
      "flip_angle_rad": self.max_flip_angle.clone(),
      "flip_success": self.flip_success.float(),
      "unsafe_episode": self.unsafe_episode.float(),
      "airborne_episode": self.was_airborne.float(),
      "head_contact_episode": self.head_contact_episode.float(),
      "max_joint_speed_ratio": self.max_joint_speed_ratio.clone(),
      "max_joint_pos_excess_rad": self.max_joint_pos_excess.clone(),
      "max_joint_target_excess_rad": self.max_joint_target_excess.clone(),
      "max_landing_foot_force_n": self.max_landing_foot_force.clone(),
      "max_rear_landing_foot_force_n": self.max_rear_landing_foot_force.clone(),
      "recovery_hold_time_s": self.success_hold_counter.float() * self._env.step_dt,
    }
    extras = super().reset(env_ids)
    extras["safety_scale"] = self.safety_scale
    extras["velocity_termination_ratio"] = self.velocity_termination_ratio
    extras["position_termination_margin_rad"] = self.position_termination_margin
    extras["body_contact_termination_force_n"] = self.unsafe_body_contact_force

    for state in (
      self.flip_angle,
      self.max_flip_angle,
      self.rotation_progress_step,
      self.airborne_counter,
      self.landing_impact_steps_remaining,
      self.success_hold_counter,
      self.head_force,
      self.current_landing_foot_force,
      self.max_joint_speed_ratio,
      self.max_joint_pos_excess,
      self.max_joint_target_excess,
      self.max_landing_foot_force,
      self.max_rear_landing_foot_force,
      self.foot_forces,
      self.body_forces,
    ):
      state[env_ids] = 0
    for flag in (
      self.flip_completed,
      self.flip_success,
      self.just_completed,
      self.just_succeeded,
      self.was_airborne,
      self.airborne_now,
      self.head_contact_episode,
      self.landing_detected,
      self.rear_landed,
      self.just_landed,
      self.unsafe_episode,
      self.unsafe_contact,
      self.velocity_violation,
      self.position_violation,
      self.contact_terminated,
    ):
      flag[env_ids] = False
    return extras

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    del env_ids  # The phase is a function of the episode time.

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids  # State advances in update(), ahead of terminations and rewards.


def _ids_containing(
  names: list[str], keys: tuple[str, ...], device: str
) -> torch.Tensor:
  ids = [i for i, name in enumerate(names) if any(key in name for key in keys)]
  if not ids:
    raise ValueError(f"None of {names} contains any of {keys}.")
  return torch.tensor(ids, dtype=torch.long, device=device)
