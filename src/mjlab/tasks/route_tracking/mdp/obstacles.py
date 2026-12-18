"""Corridor walls and obstacles along the route, and what a lidar sees of them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .route_command import RouteCommand, RouteCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

_FAR = 1.0e3


class RouteObstacles(CommandTerm):
  """Round obstacles that stand on or beside the route, inside a corridor.

  Static obstacles are there from the start. Sudden ones appear in front of the robot,
  just far enough away that it can still stop. Those that leave no gap wide enough for
  the robot disappear after a while, so that waiting pays off.

  People walk in straight lines that meet the route about when the robot gets there.
  They never walk into the robot or into the distance it needs to stop. If it stays in
  their way, they turn around after a while.

  The geometry is analytic: nothing is added to the physics model. Touching an obstacle
  or a wall has to end the episode.

  The scan comes from rays of the robot's lidars, cast from where they are mounted and
  merged in the base frame (x forward, y left), as the robot's scan merger does.
  """

  cfg: RouteObstaclesCfg

  def __init__(self, cfg: RouteObstaclesCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self._route_cfg = cast(RouteCommandCfg, env.cfg.commands[cfg.route_command_name])
    n, k = self.num_envs, cfg.num_obstacles + cfg.num_people
    self.center = torch.zeros(n, k, 2, device=self.device)
    self.radius = torch.zeros(n, k, device=self.device)
    self.route_index = torch.zeros(n, k, dtype=torch.long, device=self.device)
    self.sudden = torch.zeros(n, k, dtype=torch.bool, device=self.device)
    self.active = torch.zeros_like(self.sudden)
    self.blocks_route = torch.zeros_like(self.sudden)
    """Whether the robot would touch the obstacle if it stayed on the route."""
    self._pending = torch.zeros_like(self.sudden)
    self._extra_gap = torch.zeros(n, k, device=self.device)
    self._time_left = torch.zeros(n, k, device=self.device)
    # People occupy the last slots.
    self.person = torch.arange(k, device=self.device) >= cfg.num_obstacles
    p = cfg.num_people
    self.person_velocity = torch.zeros(n, p, 2, device=self.device)
    self._person_pending = torch.zeros(n, p, dtype=torch.bool, device=self.device)
    self.person_waiting = torch.zeros_like(self._person_pending)
    """Whether a person stands still to let the robot pass."""
    self._person_trigger = torch.zeros(n, p, dtype=torch.long, device=self.device)
    self._person_angle = torch.zeros(n, p, device=self.device)
    self._person_speed = torch.zeros(n, p, device=self.device)
    self._person_lead = torch.zeros(n, p, device=self.device)
    self._person_waited = torch.zeros(n, p, device=self.device)
    self._person_patience = torch.zeros(n, p, device=self.device)
    self.walls = torch.full(
      (n, 2, self._route_cfg.num_points, 2), _FAR, device=self.device
    )

    self._env_ids = torch.arange(n, device=self.device)
    self._half = torch.tensor(cfg.footprint, device=self.device) / 2.0
    window = round(cfg.scan_range / self._route_cfg.spacing)
    self._wall_window = torch.arange(-window, window + 1, device=self.device)
    # Every ray of every lidar: where it starts and which way it points (base frame).
    beams = round(2.0 * cfg.lidar_half_fov / cfg.lidar_ray_spacing) + 1
    spread = torch.linspace(-cfg.lidar_half_fov, cfg.lidar_half_fov, beams)
    mounts = torch.tensor(cfg.lidar_mounts)
    angle = (mounts[:, 2:3] + spread).flatten()
    self._ray_origin = (
      mounts[:, None, :2].expand(-1, beams, -1).flatten(0, 1).to(self.device)
    )
    self._ray_dir = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1).to(
      self.device
    )
    self._scan: torch.Tensor | None = None

  @property
  def route(self) -> RouteCommand:
    return cast(
      RouteCommand, self._env.command_manager.get_term(self.cfg.route_command_name)
    )

  @property
  def command(self) -> torch.Tensor:
    return self.active.float()

  def clearance(self) -> torch.Tensor:
    """Distance from the robot's outline to the nearest obstacle or wall."""
    obstacles = self._outline_distance(self._to_body(self.center)) - self.radius
    obstacles = torch.where(self.active, obstacles, _FAR)
    walls = self._outline_distance(self._to_body(self._nearby_walls()))
    return torch.minimum(obstacles.amin(dim=1), walls.amin(dim=1))

  def scan(self) -> torch.Tensor:
    """Nearest range per sector, counterclockwise from straight behind the robot.

    Sectors and ranges count from the base frame's origin. A sector without an echo
    reports ``scan_range``.
    """
    if self._scan is None:
      cfg = self.cfg
      points, echo = self.echoes()
      angle = torch.atan2(points[..., 1], points[..., 0])
      sectors = cfg.num_sectors
      sector = ((angle + math.pi) / (2.0 * math.pi) * sectors).long() % sectors
      distance = torch.where(echo, points.norm(dim=-1), cfg.scan_range)
      ranges = torch.full((self.num_envs, sectors), cfg.scan_range, device=self.device)
      ranges = ranges.scatter_reduce(1, sector, distance, reduce="amin")
      self._scan = ranges.clamp(max=cfg.scan_range)
    return self._scan.clone()

  def echoes(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the rays of all lidars end, in the base frame, and which have an echo.

    Shapes: [B, R, 2] and [B, R]. A ray has no echo if it hits nothing within the
    lidar's range, or if it ends inside the robot's outline (the robot's stack drops
    such points as its own parts).
    """
    cfg = self.cfg
    origin, direction = self._ray_origin, self._ray_dir
    ox, oy = origin[:, 0, None], origin[:, 1, None]  # [R, 1]
    dx, dy = direction[:, 0, None], direction[:, 1, None]

    # Obstacles and people: nearest intersection of each ray with each circle.
    center = self._to_body(self.center)  # [B, K, 2]
    cx, cy = center[:, None, :, 0] - ox, center[:, None, :, 1] - oy  # [B, R, K]
    along = cx * dx + cy * dy
    half_chord_sq = self.radius.square()[:, None] - (cx * cx + cy * cy - along * along)
    half_chord = half_chord_sq.clamp(min=0.0).sqrt()
    hit = (half_chord_sq >= 0.0) & (along + half_chord > 0.0) & self.active[:, None]
    distance = torch.where(hit, (along - half_chord).clamp(min=0.0), _FAR).amin(dim=2)

    # Walls: straight pieces between their points, every ``wall_stride``-th of them.
    index = (self.route.index[:, None] + self._wall_window[:: cfg.wall_stride]).clamp(
      0, self._route_cfg.num_points - 1
    )
    walls = self.walls[self._env_ids[:, None], :, index].transpose(1, 2)  # [B,2,W,2]
    present = (walls[..., 0] < _FAR / 2.0).flatten(1)
    walls = self._to_body(walls.flatten(1, 2)).unflatten(1, (2, -1))
    start, end = walls[:, :, :-1].flatten(1, 2), walls[:, :, 1:].flatten(1, 2)
    present = present.unflatten(1, (2, -1))
    present = (present[:, :, :-1] & present[:, :, 1:]).flatten(1)  # [B, S]
    ex, ey = (end - start).unbind(dim=-1)  # [B, S]
    sx, sy = start.unbind(dim=-1)
    # Solve origin + t * direction = start + u * (end - start).
    denominator = dx * ey[:, None] - dy * ex[:, None]  # [B, R, S]
    safe = torch.where(denominator.abs() > 1.0e-9, denominator, 1.0)
    rx, ry = sx[:, None] - ox, sy[:, None] - oy
    t = (rx * ey[:, None] - ry * ex[:, None]) / safe
    u = (rx * dy - ry * dx) / safe
    hit = (denominator.abs() > 1.0e-9) & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
    hit &= present[:, None]
    distance = torch.minimum(distance, torch.where(hit, t, _FAR).amin(dim=2))

    points = origin + distance[..., None] * direction
    echo = (distance >= cfg.lidar_range[0]) & (distance <= cfg.lidar_range[1])
    echo &= ~(points.abs() < self._half).all(dim=-1)
    return points, echo

  def time_to_collision(
    self, twist: torch.Tensor, horizon: float, margin: float, steps: int = 10
  ) -> torch.Tensor:
    """Time until the outline, grown by ``margin``, hits something at constant twist.

    Returns ``horizon`` if nothing is hit. Motion that does not come closer to a point
    never counts as a collision, so the robot can always back out.
    """
    window = self._wall_window[self._wall_window.abs() <= 25]
    index = self.route.index[:, None] + window
    index = index.clamp(0, self._route_cfg.num_points - 1)
    walls = self.walls[self._env_ids[:, None], :, index].flatten(1, 2)
    center = torch.where(self.active[..., None], self.center, _FAR)
    points = self._to_body(torch.cat((center, walls), dim=1))
    radius = torch.nn.functional.pad(self.radius, (0, walls.shape[1])) + margin

    now = self._outline_distance(points) - radius
    previous = now
    result = torch.full((self.num_envs,), horizon, device=self.device)
    dt = horizon / steps
    for step in range(1, steps + 1):
      t = step * dt
      yaw = (twist[:, 2] * t)[:, None]
      # Chord of the arc driven until t.
      c, s = torch.cos(yaw / 2.0), torch.sin(yaw / 2.0)
      dx = points[..., 0] - (c * twist[:, 0:1] - s * twist[:, 1:2]) * t
      dy = points[..., 1] - (s * twist[:, 0:1] + c * twist[:, 1:2]) * t
      c, s = torch.cos(yaw), torch.sin(yaw)
      moved = torch.stack((c * dx + s * dy, -s * dx + c * dy), dim=-1)
      distance = self._outline_distance(moved) - radius
      hit = (distance < 0.0) & (distance < now - 1.0e-3)
      # Interpolate the moment of contact.
      before = previous.clamp(min=0.0)
      fraction = before / (before - distance).clamp(min=1.0e-6)
      time = torch.where(hit, (step - 1 + fraction) * dt, horizon)
      result = torch.minimum(result, time.amin(dim=1))
      previous = distance
    return result

  def detour_needed(self) -> torch.Tensor:
    """Whether an obstacle next to or shortly ahead of the robot blocks the route."""
    ahead = self._distance_ahead()
    near = (ahead > -self.cfg.detour_behind) & (ahead < self.cfg.detour_ahead)
    return (near & self.active & self.blocks_route).any(dim=1)

  def _distance_ahead(self) -> torch.Tensor:
    return (self.route_index - self.route.index[:, None]) * self._route_cfg.spacing

  def _to_body(self, points: torch.Tensor) -> torch.Tensor:
    delta = points - self.robot.data.root_link_pos_w[:, None, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)
    return torch.stack(
      (c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]),
      dim=-1,
    )

  def _outline_distance(self, points_b: torch.Tensor) -> torch.Tensor:
    """Signed distance from the rectangular footprint."""
    q = points_b.abs() - self._half
    return q.clamp(min=0.0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0.0)

  def _nearby_walls(self) -> torch.Tensor:
    index = (self.route.index[:, None] + self._wall_window).clamp(
      0, self._route_cfg.num_points - 1
    )
    walls = self.walls[self._env_ids[:, None], :, index].transpose(1, 2)
    # Interpolate, so that a wall right beside the robot fills every sector.
    start, end = walls[:, :, :-1], walls[:, :, 1:]
    fractions = (0.0, 0.25, 0.5, 0.75)
    return torch.cat([torch.lerp(start, end, f) for f in fractions], dim=2).flatten(
      1, 2
    )

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg, route, n = self.cfg, self.route, len(env_ids)

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
      return torch.empty(*shape, device=self.device).uniform_(low, high)

    # Each side on its own: the route is rarely in the middle of a corridor.
    half_width = uniform(*cfg.half_width_range, n, 2)
    half_width[torch.rand(n, 2, device=self.device) < cfg.open_side_prob] = 10.0
    self._build_walls(env_ids, half_width)

    shape = (n, cfg.num_obstacles)
    slots = torch.arange(cfg.num_obstacles, device=self.device)
    distance = cfg.first_distance + slots * cfg.distance_between
    distance = distance + uniform(0.0, cfg.distance_jitter, *shape)
    index = (distance / self._route_cfg.spacing).long()
    index = index.clamp(max=self._route_cfg.num_points - 1)
    radius = uniform(*cfg.radius_range, *shape)
    sudden = torch.rand(shape, device=self.device) < cfg.sudden_prob

    # Start some episodes right at an obstacle, to learn how to get away from it.
    close = torch.rand(n, device=self.device) < cfg.close_start_prob
    gap = uniform(*cfg.close_start_gap, n)
    start = cfg.footprint[0] / 2.0 + radius[:, 0] + gap
    start = (start / self._route_cfg.spacing).long()
    index[:, 0] = torch.where(close, start, index[:, 0])
    sudden[:, 0] &= ~close

    # Static obstacles always leave a gap; move them sideways if necessary.
    lateral = uniform(-cfg.max_lateral, cfg.max_lateral, *shape)
    width = cfg.footprint[1] + 2.0 * cfg.passing_margin
    # The gap is between the obstacle and the wall on the other side of the route.
    far_side = (lateral > 0.0).long()
    needed = (width + radius - half_width.gather(1, far_side)).clamp(min=0.0)
    magnitude = torch.where(sudden, lateral.abs(), torch.maximum(lateral.abs(), needed))
    passable = magnitude >= needed

    yaw = route.yaw[env_ids[:, None], index]
    normal = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
    offset = (torch.sign(lateral) * magnitude)[..., None] * normal
    k = cfg.num_obstacles
    self.center[env_ids, :k] = route.points[env_ids[:, None], index] + offset
    self.radius[env_ids, :k] = radius
    self.route_index[env_ids, :k] = index
    self.sudden[env_ids, :k] = sudden
    blocks_route = magnitude - radius < cfg.footprint[1] / 2.0 + 0.1
    self.blocks_route[env_ids, :k] = blocks_route
    self.active[env_ids, :k] = ~sudden
    self._pending[env_ids, :k] = sudden
    self._extra_gap[env_ids, :k] = uniform(*cfg.extra_gap_range, *shape)
    stay = torch.full(shape, math.inf, device=self.device)
    self._time_left[env_ids, :k] = torch.where(
      passable, stay, uniform(*cfg.blocking_time_range, *shape)
    )

    people = (n, cfg.num_people)
    self.radius[env_ids, k:] = uniform(*cfg.person_radius_range, *people)
    self.active[env_ids, k:] = False
    self._time_left[env_ids, k:] = math.inf
    self._person_pending[env_ids] = True
    self.person_waiting[env_ids] = False
    trigger = uniform(0.0, self._route_cfg.num_points - 60.0, *people)
    self._person_trigger[env_ids] = trigger.long()
    self._person_angle[env_ids] = uniform(-math.pi, math.pi, *people)
    self._person_speed[env_ids] = uniform(*cfg.person_speed_range, *people)
    self._person_lead[env_ids] = uniform(*cfg.person_lead_range, *people)
    self._person_waited[env_ids] = 0.0
    self._person_patience[env_ids] = uniform(*cfg.person_patience_range, *people)

  def _build_walls(self, env_ids: torch.Tensor, half_width: torch.Tensor) -> None:
    points, yaw = self.route.points[env_ids], self.route.yaw[env_ids]
    normal = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
    for side, sign in enumerate((1.0, -1.0)):
      distance = half_width[:, side, None]
      wall = points + sign * distance[..., None] * normal
      # Drop wall points that cut into the corridor in curves or at crossings.
      nearest = torch.cdist(wall, points[:, ::2]).amin(dim=2)
      inside = nearest < distance - 0.05
      self.walls[env_ids, side] = torch.where(inside[..., None], _FAR, wall)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    self._scan = None  # The robot, or what is around it, has moved.
    if env_ids is not None:
      return  # Reset path: time has not advanced.
    cfg = self.cfg
    self._time_left -= self.active * self._env.step_dt
    self.active &= self._time_left > 0.0

    speed = self.robot.data.root_link_lin_vel_b[:, :2].norm(dim=-1, keepdim=True)
    stopping = speed * cfg.reaction_time + speed**2 / (2.0 * cfg.braking_decel)
    gap = self._outline_distance(self._to_body(self.center)) - self.radius
    appear = self._pending & (self._distance_ahead() > 0.0)
    appear &= gap <= stopping + cfg.min_gap + self._extra_gap
    appear &= gap >= stopping + cfg.min_gap - 0.1
    self.active |= appear
    self._pending &= ~appear
    if cfg.num_people > 0:
      self._start_people()
      self._move_people(stopping)

  def _start_people(self) -> None:
    cfg, route, k = self.cfg, self.route, self.cfg.num_obstacles
    lead = self._person_lead
    ahead = route.cruise_speed[:, None] * lead / self._route_cfg.spacing
    meet = (route.index[:, None] + ahead.long()).clamp(
      max=self._route_cfg.num_points - 1
    )
    env_ids = self._env_ids[:, None]
    direction = route.yaw[env_ids, meet] + self._person_angle
    velocity = torch.stack((torch.cos(direction), torch.sin(direction)), dim=-1)
    velocity *= self._person_speed[..., None]
    start = route.points[env_ids, meet] - velocity * lead[..., None]
    gap = self._outline_distance(self._to_body(start)) - self.radius[:, k:]
    begin = self._person_pending & (route.index[:, None] >= self._person_trigger)
    begin &= gap > cfg.person_start_gap
    self.center[:, k:] = torch.where(begin[..., None], start, self.center[:, k:])
    self.person_velocity = torch.where(begin[..., None], velocity, self.person_velocity)
    self.active[:, k:] |= begin
    self._person_pending &= ~begin

  def _move_people(self, stopping: torch.Tensor) -> None:
    cfg, route, k = self.cfg, self.route, self.cfg.num_obstacles
    center, radius = self.center[:, k:], self.radius[:, k:]
    target = center + self.person_velocity * self._env.step_dt
    gap = self._outline_distance(self._to_body(center)) - radius
    next_gap = self._outline_distance(self._to_body(target)) - radius
    waits = (next_gap < stopping + cfg.min_gap) & (next_gap < gap)
    self.center[:, k:] = torch.where(waits[..., None], center, target)
    self.person_waiting = waits
    self._person_waited += waits * self._env.step_dt
    turn = self._person_waited > self._person_patience
    self.person_velocity = torch.where(
      turn[..., None], -self.person_velocity, self.person_velocity
    )
    self._person_waited = torch.where(turn, 0.0, self._person_waited)
    self.active[:, k:] &= gap < cfg.person_max_gap

    # People block the route wherever they currently are.
    window = torch.arange(-20, 41, device=self.device)
    index = route.index[:, None] + window
    index = index.clamp(0, self._route_cfg.num_points - 1)
    points = route.points[self._env_ids[:, None], index]
    distance, nearest = torch.cdist(self.center[:, k:], points).min(dim=2)
    self.route_index[:, k:] = index.gather(1, nearest)
    self.blocks_route[:, k:] = distance - radius < cfg.footprint[1] / 2.0 + 0.1

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for i in visualizer.get_env_indices(self.num_envs):
      for k in self.active[i].nonzero().flatten().tolist():
        x, y = self.center[i, k].tolist()
        # Blue: person. Red: appeared suddenly. Orange: was there from the start.
        if self.person[k]:
          color, height = (0.1, 0.3, 1.0, 1.0), 1.7
        elif self.sudden[i, k]:
          color, height = (0.9, 0.1, 0.1, 1.0), 1.0
        else:
          color, height = (1.0, 0.55, 0.1, 1.0), 1.0
        start, end = torch.tensor([[x, y, 0.0], [x, y, height]]).numpy()
        visualizer.add_cylinder(start, end, float(self.radius[i, k]), color)
      walls = self.walls[i, :, ::4].flatten(0, 1)
      walls = walls[walls[:, 0] < _FAR / 2.0]
      for point in torch.nn.functional.pad(walls, (0, 1), value=0.2).cpu().numpy():
        visualizer.add_sphere(point, 0.04, (0.3, 0.4, 0.6, 1.0))


@dataclass(kw_only=True)
class RouteObstaclesCfg(CommandTermCfg):
  entity_name: str
  route_command_name: str
  """Must be listed before this term, because obstacles are placed on its route."""
  footprint: tuple[float, float]
  """Length and width of the robot."""
  resampling_time_range: tuple[float, float] = field(default=(1.0e9, 1.0e9))

  # Placement.
  num_obstacles: int = 4
  first_distance: float = 4.0
  distance_between: float = 5.5
  distance_jitter: float = 1.5
  radius_range: tuple[float, float] = (0.08, 0.3)
  max_lateral: float = 0.7
  half_width_range: tuple[float, float] = (0.9, 3.0)
  """Distance from the route to the wall on either side, drawn per side."""
  open_side_prob: float = 0.4
  """Chance that a side has no wall."""
  passing_margin: float = 0.15

  close_start_prob: float = 0.0
  """Fraction of episodes that start with an obstacle right in front of the robot."""
  close_start_gap: tuple[float, float] = (0.24, 0.6)
  """Gap to that obstacle. Must leave room for the randomized start pose."""

  # Sudden obstacles.
  sudden_prob: float = 0.5
  reaction_time: float = 0.25
  braking_decel: float = 2.0
  min_gap: float = 0.2
  extra_gap_range: tuple[float, float] = (0.1, 1.0)
  blocking_time_range: tuple[float, float] = (3.0, 8.0)

  # People.
  num_people: int = 0
  person_radius_range: tuple[float, float] = (0.15, 0.25)
  person_speed_range: tuple[float, float] = (0.4, 1.3)
  person_lead_range: tuple[float, float] = (2.0, 4.0)
  """Time from a person's appearance until they cross the route."""
  person_start_gap: float = 1.5
  person_max_gap: float = 6.0
  person_patience_range: tuple[float, float] = (2.0, 5.0)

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
  wall_stride: int = 2
  """A wall is cast as straight pieces between every this many of its points."""

  # What the policy is shown of the merged scan, and rewards.
  num_sectors: int = 72
  scan_range: float = 4.0
  detour_ahead: float = 2.0
  detour_behind: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> RouteObstacles:
    return RouteObstacles(self, env)
