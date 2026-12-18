"""Joint position action with the latency and target limits of the real robot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.backflip.mdp.commands import BackflipCommand


@dataclass(kw_only=True)
class BackflipJointPositionActionCfg(JointPositionActionCfg):
  """Joint position targets that are delayed, slew limited and range limited.

  ``target = clip(slew(delayed_action) * scale + default - encoder_bias, soft range)``
  """

  command_name: str = "backflip"
  """Backflip command term; it owns the motor scales and the safety latches."""

  max_delay_steps: int = 2
  """An action is applied 0 to this many policy steps late; the delay is drawn
  once per episode."""
  fixed_delay_steps: int | None = None
  """Use this delay in every episode instead of drawing one."""

  target_velocity_limit: float | dict[str, float] = 13.5
  """Largest speed of the joint position target, in rad/s."""

  def build(self, env: ManagerBasedRlEnv) -> BackflipJointPositionAction:
    return BackflipJointPositionAction(self, env)


class BackflipJointPositionAction(JointPositionAction):
  """Joint position control as the deployed controller applies it.

  The policy runs at 50 Hz, but its targets reach the motors late and cannot jump:
  the target moves toward the commanded value at a bounded speed, and never leaves
  the soft joint range. Explosive motions exploit exactly these details, so they
  are part of the training environment.
  """

  cfg: BackflipJointPositionActionCfg

  def __init__(self, cfg: BackflipJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._command = cast(
      "BackflipCommand", env.command_manager.get_term(cfg.command_name)
    )
    shape = (self.num_envs, self.action_dim)

    self._action_history = torch.zeros(
      cfg.max_delay_steps + 1, *shape, device=self.device
    )
    self._delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._env_ids = torch.arange(self.num_envs, device=self.device)
    self._slew_limited_actions = torch.zeros(shape, device=self.device)
    self._raw_joint_pos_target = self._entity.data.default_joint_pos[
      :, self._target_ids
    ].clone()

    if isinstance(cfg.target_velocity_limit, dict):
      limit = torch.zeros(shape, device=self.device)
      ids, _, values = resolve_matching_names_values(
        cfg.target_velocity_limit, self._target_names
      )
      limit[:, ids] = torch.tensor(values, device=self.device)
      if (limit <= 0.0).any():
        raise ValueError("target_velocity_limit must cover every controlled joint.")
    else:
      limit = torch.full(shape, float(cfg.target_velocity_limit), device=self.device)
    self._target_velocity_limit = limit

  # Properties.

  @property
  def delay_steps(self) -> torch.Tensor:
    """Action delay of each environment, in policy steps."""
    return self._delay_steps

  @property
  def raw_joint_pos_target(self) -> torch.Tensor:
    """Target the delayed action asks for, before the slew and range limits."""
    return self._raw_joint_pos_target

  # Methods.

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._action_history = torch.roll(self._action_history, shifts=1, dims=0)
    self._action_history[0] = self._raw_actions

  def apply_actions(self) -> None:
    # Runs before every physics step, so this also catches peaks that are gone
    # again by the next policy step.
    self._command.record_substep()

    data = self._entity.data
    delayed = self._action_history[self._delay_steps, self._env_ids]
    velocity_scale = self._command.motor_velocity_scale[:, self._target_ids]
    max_delta = (
      self._target_velocity_limit * velocity_scale * self._env.physics_dt / self._scale
    )
    delta = torch.clamp(
      delayed - self._slew_limited_actions, min=-max_delta, max=max_delta
    )
    self._slew_limited_actions += delta

    encoder_bias = data.encoder_bias[:, self._target_ids]
    limits = data.soft_joint_pos_limits[:, self._target_ids]
    self._raw_joint_pos_target = delayed * self._scale + self._offset - encoder_bias
    excess = torch.maximum(
      limits[..., 0] - self._raw_joint_pos_target,
      self._raw_joint_pos_target - limits[..., 1],
    ).clamp(min=0.0)
    self._command.max_joint_target_excess = torch.maximum(
      self._command.max_joint_target_excess, torch.max(excess, dim=1).values
    )

    target = self._slew_limited_actions * self._scale + self._offset - encoder_bias
    self._processed_actions = torch.clamp(
      target, min=limits[..., 0], max=limits[..., 1]
    )
    self._entity.set_joint_position_target(
      self._processed_actions, joint_ids=self._target_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    super().reset(env_ids)
    self._action_history[:, env_ids] = 0.0
    self._slew_limited_actions[env_ids] = 0.0
    self._raw_joint_pos_target[env_ids] = self._entity.data.default_joint_pos[env_ids][
      :, self._target_ids
    ]

    count = self._delay_steps[env_ids].numel()
    if self.cfg.fixed_delay_steps is not None:
      self._delay_steps[env_ids] = min(
        self.cfg.fixed_delay_steps, self.cfg.max_delay_steps
      )
    else:
      self._delay_steps[env_ids] = torch.randint(
        0, self.cfg.max_delay_steps + 1, (count,), device=self.device
      )
