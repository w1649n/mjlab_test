"""A feed-in station with a V plate, and what the robot's front lidar sees of it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

_FAR = 1.0e3


@dataclass(kw_only=True)
class StationCfg:
  """Shape of the station: a table on four legs with a V plate on its front.

  The defaults are the feed-in table of the G7P simulator (``g7sim.world``:
  ``STATION_TABLE`` and the ``VPLATE_*`` values), most of which are estimates there.
  Replace them once the real machine is measured.

  Station frame: the origin is on the plane of the plate's wings, in the middle of the
  table's front. x points out of the front, towards the robot. y points to the right of
  somebody who stands in front of the station and looks at it.
  """

  width: float = 0.90
  depth: float = 0.90
  top_height: float = 0.787
  slab: float = 0.04
  leg: float = 0.05
  """Side of the square leg tubes (m)."""
  face_depth: float = 0.10
  """From the plane of the plate's wings back to the front of the table (m)."""
  wall_gap_range: tuple[float, float] = (0.0, 0.3)
  """From the back of the table to the machine or wall behind it (m)."""
  wall_half_width_range: tuple[float, float] = (0.6, 3.0)

  # V plate: a flat wing, a notch whose fold is away from the robot, a flat wing.
  plate_angle: float = math.radians(120.0)
  """Angle between the two sides of the notch (rad)."""
  plate_side: float = 0.15
  """Length of each side of the notch (m)."""
  plate_height: tuple[float, float] = (0.10, 0.27)
  """Bottom and top of the plate (m). The lidar's plane must lie between them."""
  short_wing_range: tuple[float, float] = (0.05, 0.12)
  """Length of the wing at -y (m), drawn per episode."""
  long_wing_range: tuple[float, float] = (0.18, 0.45)
  """Length of the wing at +y (m), drawn per episode."""
  plate_shift_range: tuple[float, float] = (-0.15, 0.15)
  """y of the notch's fold (m), drawn per episode: how far the plate sits to the
  left or right of the middle of the station."""


class StationCommand(CommandTerm):
  """A station in front of the robot whose V plate sits somewhere along its front.

  The robot has to stop ``target_distance`` in front of the plate, facing it squarely,
  ``target_lateral_offset`` beside the middle of the station. The plate moves along
  the station's front but the docking pose does not: the plate shows how far away
  the station is and which way it faces, and the table's legs show where its middle
  is. With ``target_follows_plate`` the docking pose moves with the plate instead.

  The robot must be reset near its environment origin, facing +x: this is where the
  navigation stack hands over. The station is placed relative to that spot, so the
  robot starts with the error that navigation left.

  The geometry is analytic: nothing is added to the physics model. Touching the
  station has to end the episode. The lidar sees the plate, the table's legs and the
  wall behind them as line segments.

  ``command`` is the pose error (see ``errors``). It is ground truth, so it must not be
  shown to a policy that has to run on the robot.
  """

  cfg: StationCommandCfg

  def __init__(self, cfg: StationCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    n, station = self.num_envs, cfg.station
    self.center = torch.zeros(n, 2, device=self.device)
    """Origin of the station frame in the world (m)."""
    self.facing = torch.zeros(n, device=self.device)
    """Direction of the station frame's x axis in the world (rad)."""
    self.plate_shift = torch.zeros(n, device=self.device)
    self.short_wing = torch.zeros(n, device=self.device)
    self.long_wing = torch.zeros(n, device=self.device)
    self.wall_gap = torch.zeros(n, device=self.device)
    self.wall_half_width = torch.zeros(n, device=self.device)
    self.docked_time = torch.zeros(n, device=self.device)
    """How long the robot has been docked without a break (s)."""
    self.segments = torch.zeros(n, _NUM_SEGMENTS, 2, 2, device=self.device)
    """Start and end of everything the lidar sees, in the world. [B, S, 2, 2]."""

    self._notch_half_width = station.plate_side * math.sin(station.plate_angle / 2.0)
    self._notch_depth = station.plate_side * math.cos(station.plate_angle / 2.0)

    mount_x, mount_y, mount_yaw = cfg.lidar_mount
    assert abs(mount_yaw) + cfg.scan_half_fov <= cfg.lidar_half_fov + 1.0e-6, (
      "The scan reaches beyond what the lidar sees."
    )
    rays = round(2.0 * cfg.scan_half_fov / cfg.ray_spacing) + 1
    angle = torch.linspace(-cfg.scan_half_fov, cfg.scan_half_fov, rays)
    self._ray_origin = torch.tensor([mount_x, mount_y], device=self.device)
    self._ray_dir = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1).to(
      self.device
    )

    half = torch.tensor(cfg.footprint, device=self.device) / 2.0
    self._half = half
    # Points along the robot's outline and along the station's front.
    t = torch.linspace(-1.0, 1.0, 9, device=self.device)
    one = torch.ones_like(t)
    outline = torch.cat(
      (
        torch.stack((one, t), dim=-1),
        torch.stack((-one, t), dim=-1),
        torch.stack((t, one), dim=-1),
        torch.stack((t, -one), dim=-1),
      )
    )
    self._outline = outline * half
    self._front = (t + 1.0) / 2.0

    for name in ("distance_error", "lateral_error", "heading_error", "docked"):
      self.metrics[name] = torch.zeros(n, device=self.device)

  @property
  def num_rays(self) -> int:
    return len(self._ray_dir)

  @property
  def command(self) -> torch.Tensor:
    """Distance, lateral and heading error. Shape: [B, 3]."""
    return torch.stack(self.errors(), dim=-1)

  def errors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """How far the robot is from the docking pose.

    Returns the distance still to drive towards the plate (m, negative if too close),
    the offset along the plate (m, positive towards the station frame's +y, which is
    the robot's right while it faces the plate), and the heading error (rad, positive
    counterclockwise).
    """
    cfg = self.cfg
    position = self._to_station(self.robot.data.root_link_pos_w[:, None, :2])[:, 0]
    distance = position[:, 0] - cfg.target_distance
    lateral = position[:, 1] - self.target_lateral()
    heading = wrap_to_pi(self.robot.data.heading_w - self.facing - math.pi)
    return distance, lateral, heading

  def target_lateral(self) -> torch.Tensor:
    """y of the docking line in the station frame (m)."""
    offset = torch.full_like(self.plate_shift, self.cfg.target_lateral_offset)
    return offset + self.plate_shift if self.cfg.target_follows_plate else offset

  def docked(self) -> torch.Tensor:
    """Whether the robot is at the docking pose within the tolerances."""
    cfg = self.cfg
    distance, lateral, heading = self.errors()
    return (
      (distance.abs() < cfg.distance_tolerance)
      & (lateral.abs() < cfg.lateral_tolerance)
      & (heading.abs() < cfg.heading_tolerance)
    )

  def ranges(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Range of every ray from the lidar (m) and which rays have an echo. [B, R].

    The rays fan out counterclockwise, from ``scan_half_fov`` to the right of straight
    ahead to as far to the left. They start at the lidar, not at the base frame's
    origin. A ray has no echo if it hits nothing within the lidar's range.
    """
    cfg = self.cfg
    segments = self._to_base(self.segments.flatten(1, 2)).unflatten(1, (-1, 2))
    start, end = segments[:, None, :, 0], segments[:, None, :, 1]  # [B, 1, S, 2]
    dx, dy = self._ray_dir[:, 0, None], self._ray_dir[:, 1, None]  # [R, 1]
    ex, ey = (end - start).unbind(dim=-1)
    rx, ry = (start - self._ray_origin).unbind(dim=-1)
    # Solve origin + t * direction = start + u * (end - start).
    denominator = dx * ey - dy * ex  # [B, R, S]
    crossing = denominator.abs() > 1.0e-9
    safe = torch.where(crossing, denominator, 1.0)
    t = (rx * ey - ry * ex) / safe
    u = (rx * dy - ry * dx) / safe
    hit = crossing & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
    distance = torch.where(hit, t, _FAR).amin(dim=2)
    echo = (distance >= cfg.lidar_range[0]) & (distance <= cfg.lidar_range[1])
    return distance, echo

  def scan(self) -> torch.Tensor:
    """Range of every ray (m), ``scan_range`` at most and where there is no echo."""
    distance, echo = self.ranges()
    return torch.where(echo, distance, self.cfg.scan_range).clamp(
      max=self.cfg.scan_range
    )

  def clearance(self) -> torch.Tensor:
    """Distance from the robot's outline to the station (m), negative inside it.

    The station counts as one block from the plane of the plate's wings to the back of
    the table, as wide as the table and the plate together.
    """
    station = self.cfg.station
    low_x = -(station.face_depth + station.depth)
    low_y, high_y = self._plate_ends()
    low_y = low_y.clamp(max=-station.width / 2.0)
    high_y = high_y.clamp(min=station.width / 2.0)
    low = torch.stack((torch.full_like(low_y, low_x), low_y), dim=-1)[:, None]
    high = torch.stack((torch.zeros_like(high_y), high_y), dim=-1)[:, None]

    # The robot's outline against the block.
    pos = self.robot.data.root_link_pos_w[:, None, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)
    x, y = self._outline[:, 0], self._outline[:, 1]
    outline = pos + torch.stack((c * x - s * y, s * x + c * y), dim=-1)
    q = torch.maximum(low - self._to_station(outline), self._to_station(outline) - high)
    robot = q.clamp(min=0.0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0.0)

    # The block's front against the robot's outline.
    front_y = torch.lerp(low_y[:, None], high_y[:, None], self._front)
    front = torch.stack((torch.zeros_like(front_y), front_y), dim=-1)
    q = self._to_base(self._to_world(front)).abs() - self._half
    block = q.clamp(min=0.0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0.0)
    return torch.minimum(robot.amin(dim=1), block.amin(dim=1))

  def _plate_ends(self) -> tuple[torch.Tensor, torch.Tensor]:
    """y of the plate's two ends in the station frame."""
    return (
      self.plate_shift - self._notch_half_width - self.short_wing,
      self.plate_shift + self._notch_half_width + self.long_wing,
    )

  def _frame(self) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(self.facing)[:, None], torch.sin(self.facing)[:, None]

  def _to_world(self, points_s: torch.Tensor) -> torch.Tensor:
    """Station frame to world. Shape: [B, N, 2]."""
    c, s = self._frame()
    x, y = points_s[..., 0], points_s[..., 1]
    return self.center[:, None] + torch.stack((c * x - s * y, s * x + c * y), dim=-1)

  def _to_station(self, points_w: torch.Tensor) -> torch.Tensor:
    """World to station frame. Shape: [B, N, 2]."""
    c, s = self._frame()
    delta = points_w - self.center[:, None]
    x, y = delta[..., 0], delta[..., 1]
    return torch.stack((c * x + s * y, -s * x + c * y), dim=-1)

  def _to_base(self, points_w: torch.Tensor) -> torch.Tensor:
    """World to the robot's base frame. Shape: [B, N, 2]."""
    delta = points_w - self.robot.data.root_link_pos_w[:, None, :2]
    heading = self.robot.data.heading_w[:, None]
    c, s = torch.cos(heading), torch.sin(heading)
    x, y = delta[..., 0], delta[..., 1]
    return torch.stack((c * x + s * y, -s * x + c * y), dim=-1)

  def _update_metrics(self) -> None:
    distance, lateral, heading = self.errors()
    self.metrics["distance_error"] = distance.abs()
    self.metrics["lateral_error"] = lateral.abs()
    self.metrics["heading_error"] = heading.abs()
    self.metrics["docked"] = self.docked().float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg, station, n = self.cfg, self.cfg.station, len(env_ids)

    def uniform(low: float, high: float) -> torch.Tensor:
      return torch.empty(n, device=self.device).uniform_(low, high)

    self.plate_shift[env_ids] = uniform(*station.plate_shift_range)
    self.short_wing[env_ids] = uniform(*station.short_wing_range)
    self.long_wing[env_ids] = uniform(*station.long_wing_range)
    self.wall_gap[env_ids] = uniform(*station.wall_gap_range)
    self.wall_half_width[env_ids] = uniform(*station.wall_half_width_range)

    # The docking pose relative to where the robot starts, then the station behind it.
    ahead = uniform(*cfg.start_distance_range)
    aside = uniform(*cfg.start_lateral_range)
    facing = math.pi + uniform(*cfg.start_yaw_range)
    normal = torch.stack((torch.cos(facing), torch.sin(facing)), dim=-1)
    right = torch.stack((-normal[:, 1], normal[:, 0]), dim=-1)
    target = self._env.scene.env_origins[env_ids, :2] + torch.stack(
      (ahead, aside), dim=-1
    )
    lateral = self.target_lateral()[env_ids]
    self.center[env_ids] = (
      target - cfg.target_distance * normal - lateral[:, None] * right
    )
    self.facing[env_ids] = facing
    self.update_segments()

  def update_segments(self) -> None:
    """Work out again what the lidar sees, after the station has been changed."""
    self.segments = self._to_world(self._outlines()).unflatten(1, (-1, 2))

  def _outlines(self) -> torch.Tensor:
    """Ends of all segments in the station frame. Shape: [B, 2 * S, 2]."""
    station = self.cfg.station
    zero = torch.zeros_like(self.plate_shift)

    def points(*xy: tuple[torch.Tensor | float, torch.Tensor | float]) -> torch.Tensor:
      return torch.stack(
        [torch.stack((zero + x, zero + y), dim=-1) for x, y in xy], dim=1
      )

    low_y, high_y = self._plate_ends()
    shift, half = self.plate_shift, self._notch_half_width
    plate = points(
      (0.0, low_y),
      (0.0, shift - half),
      (-self._notch_depth, shift),
      (0.0, shift + half),
      (0.0, high_y),
    )
    pieces = [torch.stack((plate[:, :-1], plate[:, 1:]), dim=2).flatten(1, 2)]

    front, leg, half = -station.face_depth, station.leg, station.width / 2.0
    for x in (front - leg, front - station.depth):
      for y in (-half, half - leg):
        box = points((x, y), (x + leg, y), (x + leg, y + leg), (x, y + leg))
        pieces.append(torch.stack((box, box.roll(-1, dims=1)), dim=2).flatten(1, 2))

    wall_x = front - station.depth - self.wall_gap
    pieces.append(
      points((wall_x, -self.wall_half_width), (wall_x, self.wall_half_width))
    )
    return torch.cat(pieces, dim=1)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      self.docked_time[env_ids] = 0.0  # Reset path: time has not advanced.
      return
    self.docked_time = torch.where(
      self.docked(), self.docked_time + self._env.step_dt, 0.0
    )

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    cfg, station = self.cfg, self.cfg.station
    steel, white = (0.69, 0.71, 0.73, 1.0), (0.95, 0.95, 0.93, 1.0)
    low_z, high_z = station.plate_height
    slab_z = station.top_height - station.slab
    segments = self.segments.cpu().numpy()
    distance, echo = self.ranges()
    hits = self._ray_origin + distance[..., None] * self._ray_dir
    for i in visualizer.get_env_indices(self.num_envs):
      facing = float(self.facing[i])
      c, s = math.cos(facing), math.sin(facing)
      mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
      center = self.center[i].cpu().numpy()

      def box(
        x: float,
        y: float,
        z: float,
        size: tuple,
        color: tuple,
        center: np.ndarray = center,
        mat: np.ndarray = mat,
      ) -> None:
        position = np.append(center + mat[:2, :2] @ np.array([x, y]), z)
        visualizer.add_box(position, np.array(size), mat, color)

      # Plate.
      for start, end in segments[i, :4]:
        along = end - start
        length, yaw = float(np.hypot(*along)), float(np.arctan2(along[1], along[0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        visualizer.add_box(
          np.append((start + end) / 2.0, (low_z + high_z) / 2.0),
          np.array([length / 2.0, 0.003, (high_z - low_z) / 2.0]),
          np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]),
          white,
        )
      # Table.
      front, leg, half = -station.face_depth, station.leg, station.width / 2.0
      for x in (front - leg / 2.0, front - station.depth + leg / 2.0):
        for y in (-half + leg / 2.0, half - leg / 2.0):
          box(x, y, slab_z / 2.0, (leg / 2.0, leg / 2.0, slab_z / 2.0), steel)
      box(
        front - station.depth / 2.0,
        0.0,
        station.top_height - station.slab / 2.0,
        (station.depth / 2.0, half, station.slab / 2.0),
        steel,
      )
      # Wall behind the table.
      box(
        front - station.depth - float(self.wall_gap[i]) - 0.01,
        0.0,
        0.6,
        (0.01, float(self.wall_half_width[i]), 0.6),
        (0.3, 0.4, 0.6, 0.5),
      )
      # Where the robot's center has to stop, and which way it has to face.
      target = np.array([cfg.target_distance, float(self.target_lateral()[i])])
      start = np.append(center + mat[:2, :2] @ target, 0.02)
      end = start - 0.3 * mat[:, 0]
      color = (0.1, 0.8, 0.2, 1.0) if bool(self.docked()[i]) else (1.0, 0.6, 0.1, 1.0)
      visualizer.add_sphere(start, 0.03, color)
      visualizer.add_arrow(start, end, color)

      # Echoes of the lidar.
      near = echo[i] & (distance[i] < cfg.scan_range)
      heading = self.robot.data.heading_w[i]
      c, s = torch.cos(heading), torch.sin(heading)
      px, py = hits[i, near, 0], hits[i, near, 1]
      points = self.robot.data.root_link_pos_w[i, :2] + torch.stack(
        (c * px - s * py, s * px + c * py), dim=-1
      )
      points = torch.nn.functional.pad(points, (0, 1), value=cfg.lidar_height)
      for point in points.cpu().numpy():
        visualizer.add_sphere(point, 0.01, (0.9, 0.1, 0.1, 1.0))


# Four pieces of plate, four legs of four sides each, one wall.
_NUM_SEGMENTS = 4 + 4 * 4 + 1


@dataclass(kw_only=True)
class StationCommandCfg(CommandTermCfg):
  entity_name: str
  footprint: tuple[float, float]
  """Length and width of the robot (m)."""
  resampling_time_range: tuple[float, float] = field(default=(1.0e9, 1.0e9))
  station: StationCfg = field(default_factory=StationCfg)

  # Docking pose.
  target_distance: float = 0.56
  """From the robot's center to the plane of the plate's wings when docked (m)."""
  target_lateral_offset: float = 0.0
  """From the middle of the station to the line the robot docks on, along the
  station frame's y (m)."""
  target_follows_plate: bool = False
  """Count ``target_lateral_offset`` from the fold of the plate's notch instead."""
  distance_tolerance: float = 0.02
  lateral_tolerance: float = 0.02
  heading_tolerance: float = math.radians(2.0)

  # Where the docking pose is at the start, seen from the environment origin with x
  # ahead and y to the left: the error that navigation leaves.
  start_distance_range: tuple[float, float] = (0.1, 2.0)
  start_lateral_range: tuple[float, float] = (-0.5, 0.5)
  start_yaw_range: tuple[float, float] = (-0.3, 0.3)
  """How far the station is turned away from facing the environment origin's -x."""

  # Lidar.
  lidar_mount: tuple[float, float, float]
  """x, y (m) and yaw (rad) of the lidar in the base frame."""
  lidar_half_fov: float = math.radians(130.0)
  """The lidar sees this far to either side of the way it faces (rad)."""
  lidar_range: tuple[float, float] = (0.05, 40.0)
  lidar_height: float = 0.232
  """Height the echoes are drawn at (m). The geometry is flat."""
  scan_half_fov: float = math.radians(75.0)
  """The policy is shown the rays this far to either side of straight ahead (rad)."""
  ray_spacing: float = math.radians(0.5)
  """Angle between two rays (rad). The real lidar measures every 0.2 degrees."""
  scan_range: float = 3.0
  """Largest range the policy is shown (m)."""

  def build(self, env: ManagerBasedRlEnv) -> StationCommand:
    return StationCommand(self, env)
