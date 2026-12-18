"""Reference route and the nominal controller that follows it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class RouteCommand(CommandTerm):
  """Random smooth route plus a nominal velocity command along it.

  The route starts at the environment origin and heads along +x, so the robot must be
  reset near that pose. ``command`` is the nominal body twist (vx, vy, wz). It stands in
  for the deployed Nav2 controller (rotation shim and TEB), which cannot run inside the
  simulation, and imitates what that controller was seen to do on the robot:

  * It drives towards a point ahead on the route with vx and vy, so the direction of
    travel follows the route even while the robot does not face along it.
  * The heading it steers for is off the route direction for a while, now and then.
  * It slows down for no visible reason, creeps while it is far off its heading, and
    turns on the spot when it is further off still.
  * The speed it asks for rises and falls at a limited rate.
  * Its output jitters from step to step.
  """

  cfg: RouteCommandCfg

  def __init__(self, cfg: RouteCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    shape = (self.num_envs, cfg.num_points)
    self.points = torch.zeros(*shape, 2, device=self.device)
    self.yaw = torch.zeros(shape, device=self.device)
    self.speed = torch.zeros(shape, device=self.device)
    self.index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._nominal = torch.zeros(self.num_envs, 3, device=self.device)
    self._target_speed = torch.zeros(self.num_envs, device=self.device)
    self._heading_offset = torch.zeros(self.num_envs, device=self.device)
    self._speed_factor = torch.ones(self.num_envs, device=self.device)
    self._mood_time_left = torch.zeros(self.num_envs, device=self.device)
    self._jitter_scale = torch.zeros(self.num_envs, device=self.device)
    self._jitter_std = torch.tensor(cfg.jitter_std, device=self.device)
    self._window = torch.arange(-3, 13, device=self.device)
    self._env_ids = torch.arange(self.num_envs, device=self.device)
    self.metrics["lateral_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._nominal

  @property
  def finished(self) -> torch.Tensor:
    """Whether the robot is about to run out of route."""
    return self.index >= self.cfg.num_points - 1 - self._steps(self.cfg.end_margin)

  @property
  def cruise_speed(self) -> torch.Tensor:
    """Speed the route allows where the robot is."""
    return self.speed[self._env_ids, self.index]

  @property
  def target_speed(self) -> torch.Tensor:
    """Speed the nominal controller currently asks for, without its jitter."""
    return self._target_speed

  def errors(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed lateral error (left positive) and heading error of the robot."""
    index = self._nearest()
    pos = self.robot.data.root_link_pos_w[:, :2]
    delta = pos - self.points[self._env_ids, index]
    yaw = self.yaw[self._env_ids, index]
    lateral = -torch.sin(yaw) * delta[:, 0] + torch.cos(yaw) * delta[:, 1]
    return lateral, wrap_to_pi(self.robot.data.heading_w - yaw)

  def preview(self, distances: tuple[float, ...]) -> torch.Tensor:
    """Route points ahead of the robot in its own frame. Shape: [B, K, 2]."""
    offsets = torch.tensor([self._steps(d) for d in distances], device=self.device)
    index = (self.index[:, None] + offsets).clamp(max=self.cfg.num_points - 1)
    points = self.points[self._env_ids[:, None], index]
    delta = points - self.robot.data.root_link_pos_w[:, None, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)
    return torch.stack(
      (c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]),
      dim=-1,
    )

  def _steps(self, distance: float) -> int:
    return round(distance / self.cfg.spacing)

  def _nearest(self) -> torch.Tensor:
    # A local window keeps progress monotonic where the route crosses itself.
    index = (self.index[:, None] + self._window).clamp(0, self.cfg.num_points - 1)
    points = self.points[self._env_ids[:, None], index]
    pos = self.robot.data.root_link_pos_w[:, None, :2]
    best = torch.sum((points - pos) ** 2, dim=-1).argmin(dim=1)
    return index[self._env_ids, best]

  def _update_metrics(self) -> None:
    # Running mean over the episode.
    count = self._env.episode_length_buf.clamp(min=1)
    error = self.errors()[0].abs()
    mean = self.metrics["lateral_error"]
    mean += (error - mean) / count

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg, n = self.cfg, len(env_ids)
    ds = cfg.spacing
    seg = self._steps(cfg.segment_length)
    num_seg = -(-cfg.num_points // seg)
    curvature = torch.empty(n, num_seg, device=self.device).uniform_(-1.0, 1.0)
    curvature *= cfg.max_curvature
    straight = torch.rand(n, num_seg, device=self.device) < cfg.straight_prob
    curvature[straight] = 0.0
    curvature[:, 0] = 0.0  # Start on a straight.
    curvature = curvature.repeat_interleave(seg, dim=1)[:, : cfg.num_points]

    yaw = torch.cumsum(curvature * ds, dim=1) - curvature[:, :1] * ds
    step = ds * torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    points = torch.cumsum(step, dim=1) - step[:, :1]
    self.points[env_ids] = points + self._env.scene.env_origins[env_ids, None, :2]
    self.yaw[env_ids] = wrap_to_pi(yaw)

    # Slow down for curves, and early enough to respect the deceleration limit.
    cruise = torch.empty(n, 1, device=self.device).uniform_(*cfg.speed_range)
    limit = cfg.max_curve_yaw_rate / curvature.abs().clamp(min=1e-3)
    speed = torch.minimum(cruise.expand_as(limit), limit)
    braking = speed.clone()
    for k in range(1, self._steps(cfg.speed_range[1] ** 2 / (2 * cfg.decel)) + 1):
      reachable = torch.sqrt(speed[:, k:] ** 2 + 2 * cfg.decel * k * ds)
      braking[:, :-k] = torch.minimum(braking[:, :-k], reachable)
    self.speed[env_ids] = braking
    self.index[env_ids] = 0
    self._target_speed[env_ids] = 0.0  # The robot starts at rest.
    self._heading_offset[env_ids] = 0.0
    self._speed_factor[env_ids] = 1.0
    self._mood_time_left[env_ids] = 0.0
    self._jitter_scale[env_ids] = torch.empty(n, device=self.device).uniform_(
      *cfg.jitter_scale_range
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    cfg = self.cfg
    if env_ids is None:  # Time advances on the per-step path only.
      self._mood_time_left -= self._env.step_dt
      self._resample_mood((self._mood_time_left <= 0.0).nonzero().flatten())
    self.index = self._nearest()

    # Translate towards a point ahead, whichever way the robot faces.
    target = self.preview((cfg.lookahead,))[:, 0]
    bearing = torch.atan2(target[:, 1], target[:, 0])
    speed = self.cruise_speed * self._speed_factor
    lateral_limit = cfg.max_lateral_speed / torch.sin(bearing).abs().clamp(min=1e-3)
    speed = torch.minimum(speed, lateral_limit)
    span = cfg.rotate_angle - cfg.creep_angle
    speed = speed * ((cfg.rotate_angle - bearing.abs()) / span).clamp(0.0, 1.0)
    # It plans within its own acceleration limits, so its speed never jumps.
    dt = self._env.step_dt if env_ids is None else 0.0
    change = speed - self._target_speed
    self._target_speed += change.clamp(-cfg.nominal_decel * dt, cfg.nominal_accel * dt)
    speed = self._target_speed

    # Turn towards the heading it currently prefers.
    ahead = (self.index + self._steps(cfg.lookahead / 2)).clamp(max=cfg.num_points - 1)
    heading = wrap_to_pi(self.robot.data.heading_w - self.yaw[self._env_ids, ahead])
    yaw_rate = cfg.heading_gain * wrap_to_pi(self._heading_offset - heading)

    self._nominal[:, 0] = speed * torch.cos(bearing)
    self._nominal[:, 1] = speed * torch.sin(bearing)
    self._nominal[:, 2] = yaw_rate.clamp(-cfg.max_yaw_rate, cfg.max_yaw_rate)
    jitter = torch.randn_like(self._nominal) * self._jitter_std
    self._nominal += jitter * self._jitter_scale[:, None]

  def _resample_mood(self, env_ids: torch.Tensor) -> None:
    """Pick the heading offset and slowdown the controller keeps for a while."""
    if len(env_ids) == 0:
      return
    cfg, n = self.cfg, len(env_ids)

    def uniform(low: float, high: float) -> torch.Tensor:
      return torch.empty(n, device=self.device).uniform_(low, high)

    offset = uniform(-cfg.max_heading_offset, cfg.max_heading_offset)
    offset[torch.rand(n, device=self.device) >= cfg.heading_offset_prob] = 0.0
    factor = uniform(cfg.min_speed_factor, 1.0)
    factor[torch.rand(n, device=self.device) >= cfg.slowdown_prob] = 1.0
    self._heading_offset[env_ids] = offset
    self._speed_factor[env_ids] = factor
    self._mood_time_left[env_ids] = uniform(*cfg.mood_time_range)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for i in visualizer.get_env_indices(self.num_envs):
      points = torch.nn.functional.pad(self.points[i, ::3], (0, 1), value=0.02)
      for point in points.cpu().numpy():
        visualizer.add_sphere(point, 0.02, (0.1, 0.7, 0.2, 0.8))


@dataclass(kw_only=True)
class RouteCommandCfg(CommandTermCfg):
  entity_name: str
  resampling_time_range: tuple[float, float] = field(default=(1.0e9, 1.0e9))
  """Routes only change on reset, because they start at the environment origin."""
  num_points: int = 300
  spacing: float = 0.1
  segment_length: float = 1.0
  """Length of a stretch of constant curvature (m)."""
  max_curvature: float = 1.5
  """Sharpest curve (1/m). Raised by the curriculum during training."""
  straight_prob: float = 0.5
  speed_range: tuple[float, float] = (0.4, 1.0)
  max_curve_yaw_rate: float = 0.45
  decel: float = 0.4
  lookahead: float = 0.8
  end_margin: float = 2.0

  # Nominal controller. The defaults give a smooth one that faces along the route.
  max_lateral_speed: float = 0.4
  max_yaw_rate: float = 0.6
  nominal_accel: float = 0.6
  nominal_decel: float = 2.0
  """Rates at which the speed it asks for rises and falls (m/s^2)."""
  heading_gain: float = 1.5
  creep_angle: float = 0.6
  """Bearing of the point ahead (rad) from which the controller slows down."""
  rotate_angle: float = 0.9
  """Bearing of the point ahead (rad) beyond which it turns on the spot."""
  mood_time_range: tuple[float, float] = (1.0, 6.0)
  """How long a heading offset and a slowdown last (s)."""
  heading_offset_prob: float = 0.0
  max_heading_offset: float = 0.7
  """Must stay below ``rotate_angle``, or the robot never leaves the spot."""
  slowdown_prob: float = 0.0
  min_speed_factor: float = 0.15
  jitter_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """Step-to-step noise of (vx, vy, wz), before the per-episode scale."""
  jitter_scale_range: tuple[float, float] = (0.0, 1.5)

  def __post_init__(self) -> None:
    assert self.max_heading_offset < self.rotate_angle
    assert self.creep_angle < self.rotate_angle <= math.pi / 2

  def build(self, env: ManagerBasedRlEnv) -> RouteCommand:
    return RouteCommand(self, env)
