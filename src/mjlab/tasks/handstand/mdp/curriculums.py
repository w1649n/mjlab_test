from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def in_stand_pose(
  env: ManagerBasedRlEnv,
  target_gravity: tuple[float, float, float],
  lifted_sensor_name: str,
  min_alignment: float,
) -> torch.Tensor:
  """[B] bool: torso near the goal pose and no lifted foot on the ground."""
  asset: Entity = env.scene["robot"]
  target = torch.tensor(target_gravity, device=env.device, dtype=torch.float)
  cos = torch.sum(asset.data.projected_gravity_b * target, dim=-1)
  sensor: ContactSensor = env.scene[lifted_sensor_name]
  found = sensor.data.found
  assert found is not None
  return (cos > min_alignment) & ~torch.any(found > 0, dim=-1)


class stand_difficulty:
  """Raise the push force and widen the velocity commands as the stand improves.

  An episode succeeds when it runs to its time limit and ends in the stand pose.
  Every ``update_interval_steps`` the success rate of the episodes that ended in
  the window moves the difficulty level up one step (rate >= ``promote_rate``) or
  down one step (rate < ``demote_rate``). The level sets the push event's force
  range to ``+-level * force_step`` (capped at ``max_force``) and the command
  ranges to ``min(level * command_step, 1)`` times ``max_command``. Each entry of
  ``reward_weight_ramp`` (reward name -> weight at level 0 and at ``max_level``)
  moves that reward's weight linearly with the level.

  The level is saved in checkpoints, so a resumed run keeps its difficulty.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    self._push_cfg = env.event_manager.get_term_cfg(params["push_event_name"])
    command_cfg = env.command_manager.get_term_cfg(params["command_name"])
    assert isinstance(command_cfg, UniformVelocityCommandCfg)
    self._command_cfg = command_cfg
    self._env = env
    self._level = int(params.get("initial_level", 0))
    self._max_level = int(params["max_level"])
    self._episodes = 0
    self._successes = 0
    self._last_rate = 0.0
    # Set at the first call: a resumed run restores env.common_step_counter.
    self._last_update_step: int | None = None
    self._params = params
    self._apply(params)

  def _apply(self, params: dict[str, Any]) -> None:
    force = min(self._level * params["force_step"], params["max_force"])
    self._push_cfg.params["force_range"] = (-force, force)
    scale = min(self._level * params["command_step"], 1.0)
    vx, vy, wz = params["max_command"]
    self._command_cfg.ranges.lin_vel_x = (-scale * vx, scale * vx)
    self._command_cfg.ranges.lin_vel_y = (-scale * vy, scale * vy)
    self._command_cfg.ranges.ang_vel_z = (-scale * wz, scale * wz)
    frac = self._level / self._max_level
    for name, (start, end) in params.get("reward_weight_ramp", {}).items():
      term_cfg = self._env.reward_manager.get_term_cfg(name)
      term_cfg.weight = start + (end - start) * frac

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    push_event_name: str,
    command_name: str,
    target_gravity: tuple[float, float, float],
    lifted_sensor_name: str,
    max_level: int,
    force_step: float,
    max_force: float,
    command_step: float,
    max_command: tuple[float, float, float],
    min_alignment: float = 0.9,
    promote_rate: float = 0.8,
    demote_rate: float = 0.5,
    update_interval_steps: int = 1200,
    min_episodes: int = 256,
    initial_level: int = 0,
    reward_weight_ramp: dict[str, tuple[float, float]] | None = None,
  ) -> dict[str, torch.Tensor]:
    del push_event_name, command_name, initial_level
    step = env.common_step_counter
    if self._last_update_step is None:
      self._last_update_step = step
    if step > 0:
      timed_out = env.termination_manager.time_outs[env_ids]
      standing = in_stand_pose(env, target_gravity, lifted_sensor_name, min_alignment)
      success = timed_out & standing[env_ids]
      self._episodes += int(timed_out.numel())
      self._successes += int(success.sum().item())

    if (
      step - self._last_update_step >= update_interval_steps
      and self._episodes >= min_episodes
    ):
      rate = self._successes / self._episodes
      self._last_rate = rate
      if rate >= promote_rate:
        self._level = min(self._level + 1, max_level)
      elif rate < demote_rate:
        self._level = max(self._level - 1, 0)
      self._episodes = 0
      self._successes = 0
      self._last_update_step = step
      self._apply(
        {
          "force_step": force_step,
          "max_force": max_force,
          "command_step": command_step,
          "max_command": max_command,
          "reward_weight_ramp": reward_weight_ramp or {},
        }
      )

    force = self._push_cfg.params["force_range"][1]
    return {
      "level": torch.tensor(float(self._level)),
      "push_force_max": torch.tensor(float(force)),
      "command_lin_vel_x_max": torch.tensor(self._command_cfg.ranges.lin_vel_x[1]),
      "stand_success_rate": torch.tensor(self._last_rate),
    }

  def state_dict(self) -> dict[str, Any]:
    return {"level": self._level, "last_rate": self._last_rate}

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    self._level = int(state_dict["level"])
    self._last_rate = float(state_dict.get("last_rate", 0.0))
    self._episodes = 0
    self._successes = 0
    self._last_update_step = None
    self._apply(self._params)


class terrain_success_levels:
  """Unlock harder terrain rows once the hardest unlocked row is mastered.

  The terrain generator's rows are difficulty levels. Rows ``0..unlocked`` are
  open. An episode succeeds when it runs to its time limit and ends in the stand
  pose; every ``update_interval_steps``, if the episodes that ended on the row
  ``unlocked`` succeeded at a rate of at least ``promote_rate`` (and there were at
  least ``min_episodes`` of them), the next row opens. Each reset env is sent to
  the newest row with probability ``frontier_prob``, else to a uniformly drawn
  open row, so the easier rows are not forgotten.

  With ``push_event_name`` (a ``tracked_body_impulse`` event), failed episodes
  that ended within ``push_failure_window_s`` of a push are left out of the rate:
  the push curriculum judges those, the terrain one judges the terrain.

  Must run before the base reset event (curricula run first at reset), which
  places the robot at the new env origin. The unlocked row is saved in
  checkpoints.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    terrain = env.scene.terrain
    assert terrain is not None and terrain.terrain_origins is not None, (
      "terrain_success_levels needs a curriculum terrain generator."
    )
    self._terrain = terrain
    self._num_rows = int(terrain.terrain_origins.shape[0])
    self._unlocked = int(cfg.params.get("initial_level", 0))
    self._episodes = 0
    self._successes = 0
    self._last_rate = 0.0
    # Set at the first call: a resumed run restores env.common_step_counter.
    self._last_update_step: int | None = None
    self._excluded = 0
    self._last_excluded = 0
    self._push_term = None
    push_event_name = cfg.params.get("push_event_name")
    if push_event_name is not None:
      self._push_term = env.event_manager.get_term_cfg(push_event_name).func
      assert hasattr(self._push_term, "last_push_step"), (
        f"Event '{push_event_name}' must be a tracked_body_impulse."
      )
    # Start every env on an open row.
    self._assign(torch.arange(env.num_envs, device=env.device), 0.0)

  def _assign(self, env_ids: torch.Tensor, frontier_prob: float) -> None:
    n = len(env_ids)
    device = env_ids.device
    levels = torch.randint(0, self._unlocked + 1, (n,), device=device)
    frontier = torch.rand(n, device=device) < frontier_prob
    levels[frontier] = self._unlocked
    terrain = self._terrain
    assert terrain.terrain_origins is not None and terrain.env_origins is not None
    terrain.terrain_levels[env_ids] = levels
    terrain.env_origins[env_ids] = terrain.terrain_origins[
      levels, terrain.terrain_types[env_ids]
    ]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    target_gravity: tuple[float, float, float],
    lifted_sensor_name: str,
    min_alignment: float = 0.9,
    promote_rate: float = 0.95,
    update_interval_steps: int = 1200,
    min_episodes: int = 128,
    frontier_prob: float = 0.5,
    initial_level: int = 0,
    push_event_name: str | None = None,
    push_failure_window_s: float = 2.0,
  ) -> dict[str, torch.Tensor]:
    del initial_level, push_event_name
    if isinstance(env_ids, slice):
      env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    step = env.common_step_counter
    if self._last_update_step is None:
      self._last_update_step = step
    if step > 0 and len(env_ids) > 0:
      on_frontier = self._terrain.terrain_levels[env_ids] == self._unlocked
      timed_out = env.termination_manager.time_outs[env_ids]
      standing = in_stand_pose(env, target_gravity, lifted_sensor_name, min_alignment)
      success = timed_out & standing[env_ids]
      counted = on_frontier
      if self._push_term is not None:
        last_push = self._push_term.last_push_step[env_ids]
        since_push_s = (step - last_push).float() * env.step_dt
        push_failure = ~success & (since_push_s < push_failure_window_s)
        self._excluded += int((push_failure & on_frontier).sum().item())
        counted = on_frontier & ~push_failure
      self._episodes += int(counted.sum().item())
      self._successes += int((success & counted).sum().item())

    if (
      step - self._last_update_step >= update_interval_steps
      and self._episodes >= min_episodes
    ):
      self._last_rate = self._successes / self._episodes
      if self._last_rate >= promote_rate:
        self._unlocked = min(self._unlocked + 1, self._num_rows - 1)
      self._last_excluded = self._excluded
      self._episodes = 0
      self._successes = 0
      self._excluded = 0
      self._last_update_step = step

    if step > 0 and len(env_ids) > 0:
      self._assign(env_ids, frontier_prob)

    return {
      "unlocked_level": torch.tensor(float(self._unlocked)),
      "frontier_success_rate": torch.tensor(self._last_rate),
      "excluded_push_failures": torch.tensor(float(self._last_excluded)),
      "mean_level": self._terrain.terrain_levels.float().mean(),
    }

  def state_dict(self) -> dict[str, Any]:
    return {"unlocked": self._unlocked, "last_rate": self._last_rate}

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    self._unlocked = int(state_dict["unlocked"])
    self._last_rate = float(state_dict.get("last_rate", 0.0))
    self._episodes = 0
    self._successes = 0
    self._excluded = 0
    self._last_update_step = None
