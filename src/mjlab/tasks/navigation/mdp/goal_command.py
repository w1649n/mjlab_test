"""A goal point among round obstacles in a walled arena, and what a lidar sees."""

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

_FAR = 1.0e3


class GoalCommand(CommandTerm):
  """Random goal, round obstacles and a square arena around each robot.

  The robot must be reset near its environment origin: obstacles keep clear of that
  spot and of the goal. The arena is shifted at random, so the walls are not always
  equally far away. Everything changes on reset only.

  The geometry is analytic: nothing is added to the physics model. Touching an obstacle
  or a wall has to end the episode.

  Frames: positions are stored in the world frame (m). The lidars sit where
  ``lidar_mounts`` puts them in the robot's base frame (x forward, y left). Their
  echoes are merged in the base frame, as the robot's scan merger does, so ranges and
  bearings count from the base frame's origin.
  """

  cfg: GoalCommandCfg

  def __init__(self, cfg: GoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    n, k = self.num_envs, cfg.num_obstacles
    self.goal = torch.zeros(n, 2, device=self.device)
    self.center = torch.zeros(n, k, 2, device=self.device)
    self.radius = torch.zeros(n, k, device=self.device)
    self.active = torch.zeros(n, k, dtype=torch.bool, device=self.device)
    self.arena_min = torch.zeros(n, 2, device=self.device)
    self.arena_max = torch.zeros(n, 2, device=self.device)
    self.max_goal_distance = cfg.goal_distance_range[1]
    """Largest distance of a new goal from the start (m). Set by the curriculum."""
    self.previous_distance = torch.zeros(n, device=self.device)
    """Distance to the goal at the end of the previous step (m)."""

    half = torch.tensor(cfg.footprint, device=self.device) / 2.0
    self._half = half
    signs = torch.tensor(
      [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]], device=self.device
    )
    self._corners = signs * half
    # Every ray of every lidar: where it starts and which way it points (base frame).
    beams = round(2.0 * cfg.lidar_half_fov / cfg.lidar_ray_spacing) + 1
    spread = torch.linspace(-cfg.lidar_half_fov, cfg.lidar_half_fov, beams)
    mounts = torch.tensor(cfg.lidar_mounts)
    self._ray_origin = mounts[:, None, :2].expand(-1, beams, -1).flatten(0, 1)
    self._ray_origin = self._ray_origin.to(self.device)
    self._ray_angle = (mounts[:, 2:3] + spread).flatten().to(self.device)
    self.metrics["goal_distance"] = torch.zeros(n, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """Distance (m) and bearing (rad, left positive) of the goal. Shape: [B, 2]."""
    return torch.stack(self.goal_polar(), dim=-1)

  def goal_polar(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance to the goal and its bearing in the robot's base frame."""
    delta = self.goal - self.robot.data.root_link_pos_w[:, :2]
    bearing = torch.atan2(delta[:, 1], delta[:, 0]) - self.robot.data.heading_w
    return delta.norm(dim=-1), wrap_to_pi(bearing)

  def echoes(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the rays of all lidars end, in the base frame, and which have an echo.

    Shapes: [B, R, 2] and [B, R]. A ray has no echo if it hits nothing within the
    lidar's range, or if it ends inside the robot's outline (the robot's stack drops
    such points as its own parts).
    """
    cfg = self.cfg
    pos = self.robot.data.root_link_pos_w[:, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)
    ox, oy = self._ray_origin[:, 0], self._ray_origin[:, 1]
    origin = pos[:, None] + torch.stack((c * ox - s * oy, s * ox + c * oy), dim=-1)
    angle = heading + self._ray_angle
    direction = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)  # [B, R, 2]

    # Obstacles: nearest intersection of each ray with each circle.
    to_center = self.center[:, None] - origin[:, :, None]  # [B, R, K, 2]
    along = (to_center * direction[:, :, None]).sum(dim=-1)
    offset_sq = to_center.square().sum(dim=-1) - along.square()
    half_chord_sq = self.radius.square()[:, None] - offset_sq
    half_chord = half_chord_sq.clamp(min=0.0).sqrt()
    hit = (half_chord_sq >= 0.0) & (along + half_chord > 0.0) & self.active[:, None]
    obstacles = torch.where(hit, (along - half_chord).clamp(min=0.0), _FAR)

    # Walls: the ray leaves the arena through the nearer of the two walls it faces.
    wall = torch.where(
      direction > 0.0, self.arena_max[:, None], self.arena_min[:, None]
    )
    safe = torch.where(direction.abs() > 1.0e-6, direction, 1.0)
    walls = torch.where(direction.abs() > 1.0e-6, (wall - origin) / safe, _FAR).clamp(
      min=0.0
    )

    distance = torch.minimum(obstacles.amin(dim=2), walls.amin(dim=2))
    ray = torch.stack((torch.cos(self._ray_angle), torch.sin(self._ray_angle)), dim=-1)
    points = self._ray_origin + distance[..., None] * ray
    echo = (distance >= cfg.lidar_range[0]) & (distance <= cfg.lidar_range[1])
    echo &= ~(points.abs() < self._half).all(dim=-1)
    return points, echo

  def scan(self) -> torch.Tensor:
    """Nearest range per sector (m), from right to left. Shape: [B, num_sectors].

    Sectors divide ``field_of_view`` about straight ahead, seen from the base frame's
    origin. A sector without an echo reports ``scan_range``.
    """
    cfg = self.cfg
    points, echo = self.echoes()
    bearing = torch.atan2(points[..., 1], points[..., 0])
    sector = torch.floor(
      (bearing + cfg.field_of_view / 2.0) / cfg.field_of_view * cfg.num_sectors
    ).long()
    echo &= (sector >= 0) & (sector < cfg.num_sectors)
    distance = torch.where(echo, points.norm(dim=-1), cfg.scan_range)
    ranges = torch.full(
      (self.num_envs, cfg.num_sectors), cfg.scan_range, device=self.device
    )
    ranges = ranges.scatter_reduce(
      1, sector.clamp(0, cfg.num_sectors - 1), distance, reduce="amin"
    )
    return ranges.clamp(max=cfg.scan_range)

  def clearance(self) -> torch.Tensor:
    """Distance from the robot's outline to the nearest obstacle or wall (m)."""
    pos = self.robot.data.root_link_pos_w[:, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)

    delta = self.center - pos[:, None]
    center_b = torch.stack(
      (c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]),
      dim=-1,
    )
    q = center_b.abs() - self._half
    outline = q.clamp(min=0.0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0.0)
    obstacles = torch.where(self.active, outline - self.radius, _FAR).amin(dim=1)

    corner_x, corner_y = self._corners[:, 0], self._corners[:, 1]
    corners = pos[:, None] + torch.stack(
      (c * corner_x - s * corner_y, s * corner_x + c * corner_y), dim=-1
    )
    inside = torch.minimum(
      corners - self.arena_min[:, None], self.arena_max[:, None] - corners
    )
    return torch.minimum(obstacles, inside.flatten(1).amin(dim=1))

  def _update_metrics(self) -> None:
    self.metrics["goal_distance"] = self.goal_polar()[0]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg, n = self.cfg, len(env_ids)
    origin = self._env.scene.env_origins[env_ids, :2]

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
      return torch.empty(*shape, device=self.device).uniform_(low, high)

    half = cfg.arena_size / 2.0
    shift = half - cfg.start_wall_margin
    arena_center = origin + uniform(-shift, shift, n, 2)
    arena_min, arena_max = arena_center - half, arena_center + half
    self.arena_min[env_ids], self.arena_max[env_ids] = arena_min, arena_max

    # The first candidate inside the arena becomes the goal.
    distance = uniform(cfg.goal_distance_range[0], self.max_goal_distance, n, 16)
    angle = uniform(-math.pi, math.pi, n, 16)
    offset = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
    candidates = origin[:, None] + distance[..., None] * offset
    low = arena_min[:, None] + cfg.goal_wall_margin
    high = arena_max[:, None] - cfg.goal_wall_margin
    valid = ((candidates >= low) & (candidates <= high)).all(dim=-1)
    goal = candidates[torch.arange(n, device=self.device), valid.long().argmax(dim=1)]
    # Should none be inside, the goal moves to the nearest allowed spot.
    goal = torch.clamp(goal, low[:, 0], high[:, 0])
    self.goal[env_ids] = goal

    # Obstacles that would cover the start or the goal are left out.
    shape = (n, cfg.num_obstacles)
    radius = uniform(*cfg.radius_range, *shape)
    fraction = uniform(0.0, 1.0, *shape, 2)
    low = (arena_min[:, None] + radius[..., None]).expand_as(fraction)
    high = (arena_max[:, None] - radius[..., None]).expand_as(fraction)
    center = torch.lerp(low, high, fraction)
    from_start = (center - origin[:, None]).norm(dim=-1) - radius
    from_goal = (center - goal[:, None]).norm(dim=-1) - radius
    self.center[env_ids] = center
    self.radius[env_ids] = radius
    self.active[env_ids] = (from_start > cfg.start_clearance) & (
      from_goal > cfg.goal_clearance
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # Runs after the rewards of a step, and after a reset has placed the robot.
    distance = self.goal_polar()[0]
    if env_ids is None:
      self.previous_distance = distance
    else:
      self.previous_distance[env_ids] = distance[env_ids]

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for i in visualizer.get_env_indices(self.num_envs):
      x, y = self.goal[i].tolist()
      start, end = torch.tensor([[x, y, 0.0], [x, y, 0.02]]).numpy()
      visualizer.add_cylinder(
        start, end, self.cfg.goal_radius_vis, (0.1, 0.8, 0.2, 0.6)
      )
      for k in self.active[i].nonzero().flatten().tolist():
        x, y = self.center[i, k].tolist()
        start, end = torch.tensor([[x, y, 0.0], [x, y, 1.0]]).numpy()
        visualizer.add_cylinder(
          start, end, float(self.radius[i, k]), (1.0, 0.55, 0.1, 1.0)
        )
      # Walls.
      (x0, y0), (x1, y1) = self.arena_min[i].tolist(), self.arena_max[i].tolist()
      size, height, thick = self.cfg.arena_size, 0.3, 0.02
      mat = torch.eye(3).numpy()
      for cx, cy, sx, sy in (
        ((x0 + x1) / 2, y0, size / 2, thick),
        ((x0 + x1) / 2, y1, size / 2, thick),
        (x0, (y0 + y1) / 2, thick, size / 2),
        (x1, (y0 + y1) / 2, thick, size / 2),
      ):
        visualizer.add_box(
          torch.tensor([cx, cy, height / 2]).numpy(),
          torch.tensor([sx, sy, height / 2]).numpy(),
          mat,
          (0.3, 0.4, 0.6, 0.6),
        )
      # Echoes of the lidars within the range the policy is shown.
      points, echo = self.echoes()
      near = echo[i] & (points[i].norm(dim=-1) < self.cfg.scan_range)
      px, py = points[i, near, 0], points[i, near, 1]
      heading = self.robot.data.heading_w[i]
      c, s = torch.cos(heading), torch.sin(heading)
      hits = self.robot.data.root_link_pos_w[i, :2] + torch.stack(
        (c * px - s * py, s * px + c * py), dim=-1
      )
      height = self.cfg.lidar_height
      for point in torch.nn.functional.pad(hits, (0, 1), value=height).cpu().numpy():
        visualizer.add_sphere(point, 0.02, (0.9, 0.1, 0.1, 1.0))


@dataclass(kw_only=True)
class GoalCommandCfg(CommandTermCfg):
  entity_name: str
  footprint: tuple[float, float]
  """Length and width of the robot (m)."""
  resampling_time_range: tuple[float, float] = field(default=(1.0e9, 1.0e9))

  # Arena and goal.
  arena_size: float = 10.0
  """Side of the square arena (m)."""
  start_wall_margin: float = 1.5
  """Smallest distance from the environment origin to a wall (m)."""
  goal_wall_margin: float = 0.9
  goal_distance_range: tuple[float, float] = (1.0, 8.0)
  """Distance from the environment origin to the goal (m). A curriculum may start
  with a smaller upper end."""

  # Obstacles.
  num_obstacles: int = 8
  radius_range: tuple[float, float] = (0.15, 0.5)
  start_clearance: float = 1.2
  """Free distance around the environment origin (m). The robot's start pose is random
  and its corners are 0.55 m from its center."""
  goal_clearance: float = 0.9
  """Free distance around the goal (m), enough to arrive facing any way."""

  # Lidars.
  lidar_mounts: tuple[tuple[float, float, float], ...]
  """x, y (m) and yaw (rad) of every lidar in the base frame."""
  lidar_half_fov: float = math.radians(130.0)
  """A lidar sees this far to either side of the way it faces (rad)."""
  lidar_ray_spacing: float = math.radians(1.0)
  """Angle between two simulated rays (rad). The real lidars measure every 0.2
  degrees; that many rays would only cost memory."""
  lidar_range: tuple[float, float] = (0.05, 40.0)
  """Nearest and farthest echo a lidar reports (m)."""
  lidar_height: float = 0.232
  """Height the echoes are drawn at (m). The geometry is flat."""

  # What the policy is shown of the merged scan.
  num_sectors: int = 20
  field_of_view: float = math.pi
  """Angle covered by the sectors, centered on straight ahead (rad)."""
  scan_range: float = 5.0
  """Largest range a sector reports (m)."""

  goal_radius_vis: float = 0.3

  def build(self, env: ManagerBasedRlEnv) -> GoalCommand:
    return GoalCommand(self, env)
