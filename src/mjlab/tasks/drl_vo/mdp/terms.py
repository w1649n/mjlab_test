"""Observation and reward terms after DRL-VO (Xie and Dames, T-RO 2023)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.tasks.route_tracking.mdp.obstacles import RouteObstacles
from mjlab.tasks.route_tracking.mdp.route_command import RouteCommand
from mjlab.utils.lab_api.math import wrap_to_pi

from .actions import SwervePlanarAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _route(env: ManagerBasedRlEnv, command_name: str) -> RouteCommand:
  return cast(RouteCommand, env.command_manager.get_term(command_name))


def _obstacles(env: ManagerBasedRlEnv, command_name: str) -> RouteObstacles:
  return cast(RouteObstacles, env.command_manager.get_term(command_name))


def _people(
  obstacles: RouteObstacles,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Position and velocity in the robot frame, radius, and who is there.

  Shapes: [B, P, 2], [B, P, 2], [B, P] and [B, P]. As in DRL-VO, the velocity is the
  person's own, turned into the robot frame, not the one relative to the robot.
  """
  person = obstacles.person
  position = obstacles._to_body(obstacles.center[:, person])
  velocity = obstacles.person_velocity
  velocity = torch.where(obstacles.person_waiting[..., None], 0.0, velocity)
  heading = obstacles.robot.data.heading_w[:, None]
  c, s = torch.cos(heading), torch.sin(heading)
  velocity = torch.stack(
    (
      c * velocity[..., 0] + s * velocity[..., 1],
      -s * velocity[..., 0] + c * velocity[..., 1],
    ),
    dim=-1,
  )
  return position, velocity, obstacles.radius[:, person], obstacles.active[:, person]


##
# Observations.
##


def binned_scan(
  obstacles: RouteObstacles, num_bins: int, max_range: float
) -> torch.Tensor:
  """Nearest and mean range per sector of the merged scan. Shape: [B, 2, num_bins].

  Sectors count counterclockwise from straight behind the robot, ranges from the base
  frame's origin. DRL-VO pools the beams of its lidar in the same two ways. A ray
  without an echo counts as ``max_range``, and so does a sector without rays.
  """
  points, echo = obstacles.echoes()
  # Rays that end on the robot itself say nothing about their sector.
  own = (points.abs() < obstacles._half).all(dim=-1)
  distance = torch.where(echo, points.norm(dim=-1), max_range).clamp(max=max_range)
  angle = torch.atan2(points[..., 1], points[..., 0])
  sector = ((angle + math.pi) / (2.0 * math.pi) * num_bins).long() % num_bins
  shape = (points.shape[0], num_bins)
  nearest = torch.full(shape, max_range, device=points.device)
  nearest = nearest.scatter_reduce(
    1, sector, torch.where(own, max_range, distance), reduce="amin"
  )
  counted = (~own).float()
  total = torch.zeros(shape, device=points.device).scatter_add(
    1, sector, distance * counted
  )
  count = torch.zeros(shape, device=points.device).scatter_add(1, sector, counted)
  mean = torch.where(count > 0.0, total / count.clamp(min=1.0), max_range)
  return torch.stack((nearest, mean), dim=1)


class scan_history:
  """The last scans as an image for a CNN. Shape: [B, 2, num_frames, num_bins].

  Channels are the nearest and the mean range per sector, rows are control steps with
  the newest last, columns are sectors. DRL-VO feeds its network ten scans in this
  form, and tiles them to 80 x 80, which is left out here.

  The term keeps its own history, because the observation manager's history would put
  the frames in the channel dimension.
  """

  def __init__(self, cfg: object, env: ManagerBasedRlEnv):
    del cfg, env
    self._history: torch.Tensor | None = None
    self._step = -1

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    obstacles_name: str,
    num_bins: int,
    num_frames: int,
    max_range: float,
  ) -> torch.Tensor:
    frame = binned_scan(_obstacles(env, obstacles_name), num_bins, max_range)
    if self._history is None:
      self._history = frame[:, :, None].repeat(1, 1, num_frames, 1)
    elif env.common_step_counter != self._step:
      # A new control step, not a second look at the same one after a reset.
      self._history = torch.roll(self._history, -1, dims=2)
      self._history[:, :, -1] = frame
    self._step = env.common_step_counter
    # An episode starts with a history of its first scan.
    fresh = env.episode_length_buf == 0
    self._history[fresh] = frame[fresh, :, None]
    return self._history

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    del env_ids  # The next call sees which episodes are new.


def subgoal(
  env: ManagerBasedRlEnv, command_name: str, lookahead: float
) -> torch.Tensor:
  """Route point ``lookahead`` meters ahead, in the robot frame. Shape: [B, 2].

  DRL-VO takes this point from a pure-pursuit lookahead on the global plan.
  """
  return _route(env, command_name).preview((lookahead,))[:, 0]


def people(
  env: ManagerBasedRlEnv, obstacles_name: str, max_distance: float
) -> torch.Tensor:
  """People within ``max_distance``, nearest first. Shape: [B, 5 * num_people].

  Per person: whether the slot is taken, position (as a fraction of ``max_distance``)
  and velocity (m/s) in the robot frame. Empty slots are zero. DRL-VO draws the same
  velocities into an 80 x 80 grid around the robot, which is almost entirely empty.
  """
  position, velocity, _, active = _people(_obstacles(env, obstacles_name))
  distance = position.norm(dim=-1)
  seen = active & (distance <= max_distance)
  slots = torch.cat(
    (seen[..., None].float(), position / max_distance, velocity), dim=-1
  )
  slots = slots * seen[..., None]
  order = torch.where(seen, distance, math.inf).argsort(dim=1)
  slots = slots.gather(1, order[..., None].expand_as(slots))
  return slots.flatten(1)


def twist_command(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Smoothed twist as a fraction of the velocity limits. Shape: [B, 3].

  Not part of DRL-VO's observation. The G7P's velocity smoother is slow, so the
  policy has to know what it currently lets through.
  """
  action = cast(SwervePlanarAction, env.action_manager.get_term(action_name))
  return action.normalized_command


##
# Rewards.
##


class route_progress:
  """Distance gained along the route over the last ``window`` steps (m).

  DRL-VO rewards the distance to the goal lost over its last ten steps. Along a
  winding route the straight-line distance to its end does not tell progress.
  """

  def __init__(self, cfg: object, env: ManagerBasedRlEnv):
    del cfg
    self._index: torch.Tensor | None = None
    self._device = env.device

  def __call__(
    self, env: ManagerBasedRlEnv, command_name: str, window: int
  ) -> torch.Tensor:
    route = _route(env, command_name)
    if self._index is None:
      # Every route starts at index 0.
      self._index = torch.zeros(
        env.num_envs, window, dtype=torch.long, device=self._device
      )
    slot = (env.episode_length_buf % window)[:, None]
    past = self._index.gather(1, slot)[:, 0]
    self._index.scatter_(1, slot, route.index[:, None])
    return (route.index - past) * route.cfg.spacing

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if self._index is not None:
      self._index[slice(None) if env_ids is None else env_ids] = 0


def ended_by(env: ManagerBasedRlEnv, term_names: tuple[str, ...]) -> torch.Tensor:
  """1 in the step in which one of these termination terms ends the episode."""
  flags = [env.termination_manager.get_term(name) for name in term_names]
  return torch.stack(flags).any(dim=0).float()


def stopping_clearance(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  decel: tuple[float, float],
  delay: float,
  samples: int = 6,
) -> torch.Tensor:
  """Least clearance on the way to a standstill, if the robot braked now (m). [B].

  The robot's outline is swept along the way it still covers: ``delay`` seconds at
  its current forward and lateral velocity, then braking with ``decel`` (m/s^2) per
  axis. What it gets nearest to on that way, at ``samples`` places along it, sets
  the clearance. Obstacles, people and walls stay where they are and the robot does
  not turn. Moving away from something does not lower the clearance to it, so this
  never speaks against backing off.
  """
  obstacles = _obstacles(env, obstacles_name)
  velocity = cast(Entity, env.scene[entity_name]).data.root_link_lin_vel_b[:, :2]
  brake = torch.tensor(decel, device=env.device)
  way = velocity * delay + velocity * velocity.abs() / (2.0 * brake)  # [B, 2]
  fractions = torch.linspace(0.0, 1.0, samples, device=env.device)
  shift = fractions[:, None] * way[:, None]  # [B, S, 2]

  def swept(points: torch.Tensor) -> torch.Tensor:
    """Distance of points [B, N, 2] from the outline at every place. [B, S, N]."""
    return obstacles._outline_distance(points[:, None] - shift[:, :, None])

  things = swept(obstacles._to_body(obstacles.center)) - obstacles.radius[:, None]
  things = torch.where(obstacles.active[:, None], things, math.inf)
  walls = swept(obstacles._to_body(obstacles._nearby_walls()))
  return torch.minimum(things.flatten(1).amin(dim=1), walls.flatten(1).amin(dim=1))


def unsafe_speed(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  min_gap: float,
  decel: tuple[float, float],
  delay: float,
  limit: float,
) -> torch.Tensor:
  """By how much braking now would end closer than ``min_gap`` to something (m).

  Capped at ``limit``. DRL-VO penalizes being near something, whatever the robot
  does there. The G7P needs 0.6 m to stop from full speed, so here the distance that
  counts is the one that is left once it stands.
  """
  clearance = stopping_clearance(env, obstacles_name, entity_name, decel, delay)
  return (min_gap - clearance).clamp(0.0, limit)


def squeezing_speed(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  full_speed_gap: float,
  max_speed: float,
) -> torch.Tensor:
  """Speed above what the clearance allows, as a fraction of ``max_speed``. [B].

  The allowed speed grows in proportion to the clearance, up to ``max_speed`` at
  ``full_speed_gap``. ``unsafe_speed`` only looks along the way the robot moves.
  This is for what it passes: most collisions were with things beside a robot
  that sped up again before it was past them.
  """
  clearance = _obstacles(env, obstacles_name).clearance().clamp(min=0.0)
  velocity = cast(Entity, env.scene[entity_name]).data.root_link_lin_vel_b[:, :2]
  allowed = max_speed * (clearance / full_speed_gap).clamp(max=1.0)
  return (velocity.norm(dim=-1) - allowed).clamp(min=0.0) / max_speed


def outline_closing_speed(
  point: torch.Tensor,
  half: torch.Tensor,
  velocity: torch.Tensor,
  yaw_rate: torch.Tensor,
) -> torch.Tensor:
  """Speed at which a rectangle's outline moves towards a point (m/s). Shape: [B].

  ``point`` [B, 2] and ``velocity`` [B, 2] are in the frame of the rectangle with
  half extents ``half``, which also turns at ``yaw_rate`` [B]. What counts is the
  place on the outline that is nearest to the point: a turning robot swings its
  corners sideways even while its center stands. Negative when it moves away.
  """
  nearest = torch.maximum(torch.minimum(point, half), -half)
  direction = point - nearest
  direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
  swing = torch.stack((-yaw_rate * nearest[:, 1], yaw_rate * nearest[:, 0]), dim=-1)
  return ((velocity + swing) * direction).sum(dim=-1)


def _nearest_thing(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  action_name: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Clearance to the nearest thing and the outline's speed towards it. [B] each.

  With ``action_name``, the speed is the one the policy asks for with that action,
  not the one the robot has.
  """
  obstacles = _obstacles(env, obstacles_name)
  things = obstacles._to_body(obstacles.center)
  gap = obstacles._outline_distance(things) - obstacles.radius
  gap, thing = torch.where(obstacles.active, gap, math.inf).min(dim=1)
  walls = obstacles._to_body(obstacles._nearby_walls())
  wall_gap, wall = obstacles._outline_distance(walls).min(dim=1)
  env_ids = torch.arange(env.num_envs, device=env.device)
  point = torch.where(
    (wall_gap < gap)[:, None], walls[env_ids, wall], things[env_ids, thing]
  )
  if action_name is None:
    data = cast(Entity, env.scene[entity_name]).data
    velocity, yaw_rate = data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2]
  else:
    action = cast(SwervePlanarAction, env.action_manager.get_term(action_name))
    velocity, yaw_rate = action.goal[:, :2], action.goal[:, 2]
  speed = outline_closing_speed(point, obstacles._half, velocity, yaw_rate)
  return torch.minimum(gap, wall_gap), speed


def closing_in(
  env: ManagerBasedRlEnv, obstacles_name: str, entity_name: str, within: float
) -> torch.Tensor:
  """Speed of the outline towards the nearest thing ``within`` reach (m/s).

  Most collisions were with something beside the robot that it drifted into while
  it passed. Its lateral speed takes over a second to shed, so drifting towards
  what is this near has to cost at once. Moving away costs nothing.
  """
  gap, speed = _nearest_thing(env, obstacles_name, entity_name)
  return speed.clamp(min=0.0) * (gap < within)


def making_room(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  min_gap: float,
  max_speed: float,
) -> torch.Tensor:
  """Speed of the outline away from a thing nearer than ``min_gap`` (m/s).

  Capped at ``max_speed``, so that backing off slowly pays as much as it can.
  """
  gap, speed = _nearest_thing(env, obstacles_name, entity_name)
  return (-speed).clamp(0.0, max_speed) * (gap < min_gap)


def asking_to_close_in(
  env: ManagerBasedRlEnv,
  obstacles_name: str,
  entity_name: str,
  action_name: str,
  within: float,
) -> torch.Tensor:
  """Speed towards the nearest thing ``within`` reach that the policy asks for.

  ``closing_in`` is about the speed the robot has, which takes two seconds to turn
  around sideways. This is about what the policy does about it: nearer than it
  should be, it must not ask for more of the same. The speed is that of the place
  on the outline nearest to the thing, for the twist asked for (m/s).
  """
  gap, speed = _nearest_thing(env, obstacles_name, entity_name, action_name)
  return speed.clamp(min=0.0) * (gap < within)


def clear_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  entity_name: str,
  min_gap: float,
  max_speed: float,
) -> torch.Tensor:
  """Speed along the route as a fraction of ``max_speed``, while nothing is near.

  It is zero while the outline is within ``min_gap`` of something, and for a robot
  that stands or drives back along the route, so that keeping the distance only
  pays for a robot that gets on.
  """
  route = _route(env, command_name)
  yaw = route.yaw.gather(1, route.index[:, None])[:, 0]
  velocity = cast(Entity, env.scene[entity_name]).data.root_link_lin_vel_w
  along = velocity[:, 0] * torch.cos(yaw) + velocity[:, 1] * torch.sin(yaw)
  clear = _obstacles(env, obstacles_name).clearance() >= min_gap
  return (along / max_speed).clamp(0.0, 1.0) * clear


def too_close(
  env: ManagerBasedRlEnv, obstacles_name: str, min_gap: float
) -> torch.Tensor:
  """How far the outline is inside ``min_gap`` of something, from 0 to 1."""
  clearance = _obstacles(env, obstacles_name).clearance()
  return ((min_gap - clearance) / min_gap).clamp(0.0, 1.0)


def action_excess(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """How far the raw action lies outside [-1, 1], summed over its dimensions.

  The action term clips there, so without this term exploration noise beyond the
  limits costs nothing and an entropy bonus widens it without end.
  """
  raw = env.action_manager.get_term(action_name).raw_action
  return (raw.abs() - 1.0).clamp(min=0.0).sum(dim=-1)


def fast_turning(
  env: ManagerBasedRlEnv, entity_name: str, threshold: float, max_yaw_rate: float
) -> torch.Tensor:
  """Yaw rate as a fraction of ``max_yaw_rate``, where it exceeds ``threshold``."""
  yaw_rate = cast(Entity, env.scene[entity_name]).data.root_link_ang_vel_b[:, 2].abs()
  return torch.where(yaw_rate > threshold, yaw_rate / max_yaw_rate, 0.0)


def vo_free_heading(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  entity_name: str,
  lookahead: float,
  num_headings: int,
  max_distance: float,
  robot_radius: float,
  margin: float,
) -> torch.Tensor:
  """Direction to drive in, relative to the robot's heading (rad). Shape: [B].

  It is the direction nearest to that of the sub-goal which, at the robot's current
  speed, lies in no person's velocity obstacle: the relative velocity must
  not point into the cone that the person, grown by the robot's radius and
  ``margin``, covers as seen from the robot. Only people within ``max_distance``
  count. If every direction is taken, it is pi / 2, as in DRL-VO.

  Unlike DRL-VO, which draws ``num_headings`` directions at random in every step,
  the candidates are evenly spaced, plus the direction of the sub-goal itself. Then
  the reward does not jitter and an unobstructed sub-goal is met exactly. Angles are
  wrapped when they are compared, and a pair at rest relative to each other does
  not collide.
  """
  goal = subgoal(env, command_name, lookahead)
  goal_heading = torch.atan2(goal[:, 1], goal[:, 0])
  position, velocity, radius, active = _people(_obstacles(env, obstacles_name))
  distance = position.norm(dim=-1)
  near = active & (distance <= max_distance)
  bearing = torch.atan2(position[..., 1], position[..., 0])
  reach = robot_radius + radius + margin
  # Half the cone. It covers every direction towards a person who is that close.
  half_angle = torch.asin((reach / distance.clamp(min=1.0e-6)).clamp(max=1.0))

  spread = torch.linspace(-math.pi, math.pi, num_headings + 1, device=env.device)[:-1]
  headings = torch.cat(
    (goal_heading[:, None], spread.expand(env.num_envs, -1)), dim=1
  )  # [B, H]
  velocity_b = cast(Entity, env.scene[entity_name]).data.root_link_lin_vel_b
  speed = velocity_b[:, :2].norm(dim=-1)
  direction = torch.stack((torch.cos(headings), torch.sin(headings)), dim=-1)
  relative = speed[:, None, None, None] * direction[:, :, None] - velocity[:, None]
  relative_heading = torch.atan2(relative[..., 1], relative[..., 0])  # [B, H, P]
  inside = wrap_to_pi(relative_heading - bearing[:, None]).abs() <= half_angle[:, None]
  inside &= relative.norm(dim=-1) > 1.0e-3
  free = ~(inside & near[:, None]).any(dim=-1)  # [B, H]

  detour = wrap_to_pi(headings - goal_heading[:, None]).abs()
  best = torch.where(free, detour, math.inf).argmin(dim=1, keepdim=True)
  heading = headings.gather(1, best)[:, 0]
  return torch.where(free.any(dim=1), heading, math.pi / 2.0)


def vo_heading(
  env: ManagerBasedRlEnv,
  command_name: str,
  obstacles_name: str,
  entity_name: str,
  lookahead: float,
  num_headings: int,
  max_distance: float,
  robot_radius: float,
  margin: float,
  angle_threshold: float,
  max_speed: float,
) -> torch.Tensor:
  """Reward driving in the free direction: positive within ``angle_threshold``.

  DRL-VO compares the free direction with the robot's heading. This robot also moves
  sideways, so its course counts instead. The reward scales with the forward speed
  as a fraction of ``max_speed``: a robot that stands or reverses gets nothing, or
  it would be paid for waiting in front of an obstacle until the episode is over.
  """
  heading = vo_free_heading(
    env,
    command_name,
    obstacles_name,
    entity_name,
    lookahead,
    num_headings,
    max_distance,
    robot_radius,
    margin,
  )
  velocity = cast(Entity, env.scene[entity_name]).data.root_link_lin_vel_b[:, :2]
  course = torch.atan2(velocity[:, 1], velocity[:, 0])
  forward = (velocity[:, 0] / max_speed).clamp(0.0, 1.0)
  return forward * (angle_threshold - wrap_to_pi(heading - course).abs())
