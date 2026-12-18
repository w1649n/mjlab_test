"""G7P navigation among people, set up like DRL-VO."""

from __future__ import annotations

import math
from dataclasses import fields

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.drl_vo import mdp
from mjlab.tasks.route_tracking.route_tracking_env_cfg import (
  g7p_route_obstacles_ppo_runner_cfg,
  g7p_route_people_env_cfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

SUBGOAL_LOOKAHEAD = 2.0
"""Distance along the route of the point the policy steers for (m), as in DRL-VO."""
SCAN_BINS = 80
SCAN_FRAMES = 10
SCAN_RANGE = 8.0
"""Farthest range the policy is shown (m)."""
PEOPLE_RANGE = 7.0
"""People further away are neither shown nor avoided (m), as in DRL-VO."""
ROBOT_RADIUS = math.hypot(*g7p.FOOTPRINT) / 2.0
"""Circle around the rectangular outline, for the velocity obstacles (m)."""
MIN_GAP = 0.1
"""The robot's outline has to stay this far from everything (m)."""
STOPPING_MARGIN = 0.03
"""Added to ``MIN_GAP`` where the robot plans to stop, for what it cannot measure."""
NEAR_START_PROB = 0.2
"""Fraction of training episodes that start within ``MIN_GAP`` of an obstacle."""
COMMAND_DELAY = 0.15
"""Time a command takes to act (s): two control steps of transport and half a step."""

# DRL-VO drives a Turtlebot at up to 0.5 m/s and 2 rad/s.
_DRL_VO_MAX_SPEED = 0.5
_DRL_VO_MAX_YAW_RATE = 2.0


def g7p_drl_vo_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Drive along a route among people with a planar velocity command.

  Robot, physics, control rate (20 Hz, as in DRL-VO), route, walls, obstacles, people
  and domain randomization are those of ``Mjlab-RouteTracking-People-G7P``. The
  route stands in for the global plan. Compared with DRL-VO:

  * State: the last ten scans, the people's velocities and a sub-goal 2 m ahead on
    the plan, as there, but compact. The scans are an image of 2 x 10 x 80 (nearest
    and mean range of 80 sectors all around the robot) instead of the front 180
    degrees tiled to 80 x 80. The people are a list, nearest first, instead of an
    80 x 80 grid. As in the published code, they come from the simulator, not from a
    detector and tracker.
  * Added to the state: the smoothed velocity command.
  * Action: (forward, lateral, angular) in [-1, 1]. DRL-VO has forward speed and
    yaw rate only, but the G7P turns five times slower than the Turtlebot. It gets
    out of the way sideways instead, and backs off slowly from what it stopped in
    front of. The command passes the robot's velocity smoother. There is no
    collision safeguard.
  * Reward, per step: +20 for arriving, -20 for running out of time and for straying
    from the route, -200 for a collision, the progress over the last ten steps, a
    penalty for a speed from which the robot could not stop 0.1 m short of
    everything, one for being nearer than that, one for passing things faster than
    the room beside them allows, one for moving or swinging its outline towards
    what is within 0.15 m, a reward for moving away from what is within 0.1 m, a
    penalty for turning fast, and the
    velocity-obstacle term for driving in a direction that leads into nobody's way.
    Progress, turning and the velocity-obstacle term have the weights of DRL-VO,
    scaled to the G7P's lower speed limits. Progress counts along the route, not in
    a straight line to its end.
  * Changed from DRL-VO because the policy drove into what it could have waited
    for: a collision costs ten times as much, since the progress window pays about
    23 per meter. DRL-VO penalizes being within 0.6 m of something, which is as far
    as the G7P needs to stop from full speed. Here the distance that is left once
    the robot stands counts instead, so backing off is never penalized.
  * The velocity-obstacle term scales with the forward speed. In DRL-VO it also
    pays a robot that stands, which here waited in front of obstacles for good.
  * Added: a penalty for actions beyond the limits, which bounds the action noise.
  * Added: a reward for getting on along the route while everything is at least
    0.1 m away.
  * As in the task this one builds on, some episodes start right at an obstacle.
    In training, some more start nearer than 0.1 m to one, ahead or beside, so
    that the policy gets to practice making room.
  * The narrowest passage leaves 0.2 m on either side of the robot, not 0.15 m, so
    that it can pass with 0.1 m to spare.
  * A collision is the robot's rectangular outline touching something, and ends the
    episode at once. DRL-VO ends it after the third lidar range below 0.3 m.
  * The velocity obstacles use the circle around the G7P's outline, each person's
    radius and DRL-VO's margin of 0.3 m.
  """
  cfg = g7p_route_people_env_cfg(play=play)
  route = {"command_name": "route"}
  obstacles = {"obstacles_name": "obstacles"}
  twist = {"action_name": "twist"}

  inherited = cfg.commands["obstacles"]
  assert isinstance(inherited, mdp.RouteObstaclesCfg)
  obstacles_cfg = mdp.NearStartObstaclesCfg(
    **{field.name: getattr(inherited, field.name) for field in fields(inherited)}
  )
  cfg.commands["obstacles"] = obstacles_cfg
  # Room for the robot to keep ``MIN_GAP`` on both sides of the narrowest passage.
  obstacles_cfg.passing_margin = 0.2
  if not play:
    # Practice at making room: the policy hardly ever gets this near on its own.
    obstacles_cfg.near_start_prob = NEAR_START_PROB

  cfg.actions = {
    "twist": mdp.SwervePlanarActionCfg(
      entity_name="robot",
      wheel_joint_names=g7p.WHEEL_JOINT_NAMES,
      steer_joint_names=g7p.STEER_JOINT_NAMES,
      wheel_positions=g7p.WHEEL_POSITIONS,
      wheel_radius=g7p.WHEEL_RADIUS,
      wheel_frictionloss=g7p.WHEEL_FRICTIONLOSS,
      steer_limit=g7p.STEER_LIMIT,
      steer_rate=g7p.STEER_RATE,
      min_velocity=g7p.MIN_VELOCITY,
      max_velocity=g7p.MAX_VELOCITY,
      max_accel=g7p.MAX_ACCEL,
      max_decel=g7p.MAX_DECEL,
      smoothing_frequency=g7p.SMOOTHER_RATE,
    )
  }

  def state_terms() -> dict[str, ObservationTermCfg]:
    return {
      "subgoal": ObservationTermCfg(
        func=mdp.subgoal,
        params={**route, "lookahead": SUBGOAL_LOOKAHEAD},
        noise=Unoise(-0.02, 0.02),
        scale=1.0 / SUBGOAL_LOOKAHEAD,
      ),
      "people": ObservationTermCfg(
        func=mdp.people,
        params={**obstacles, "max_distance": PEOPLE_RANGE},
        noise=Unoise(-0.02, 0.02),
      ),
      "velocity_command": ObservationTermCfg(
        func=mdp.twist_command, params=dict(twist)
      ),
    }

  cfg.observations = {
    "actor": ObservationGroupCfg(state_terms(), enable_corruption=not play),
    "critic": ObservationGroupCfg(state_terms()),
    # An image, which the actor and the critic each encode with a CNN of their own.
    "scan": ObservationGroupCfg(
      {
        "scan": ObservationTermCfg(
          func=mdp.scan_history,
          params={
            **obstacles,
            "num_bins": SCAN_BINS,
            "num_frames": SCAN_FRAMES,
            "max_range": SCAN_RANGE,
          },
          noise=Unoise(-0.03, 0.03),
          scale=1.0 / SCAN_RANGE,
        )
      },
      enable_corruption=not play,
    ),
  }

  # Rewards are per step, as in DRL-VO, not per second.
  cfg.scale_rewards_by_dt = False
  vo = {
    **route,
    **obstacles,
    "entity_name": "robot",
    "lookahead": SUBGOAL_LOOKAHEAD,
    "num_headings": 60,
    "max_distance": PEOPLE_RANGE,
    "robot_radius": ROBOT_RADIUS,
    "margin": 0.3,
    "angle_threshold": math.pi / 6.0,
    "max_speed": g7p.MAX_VELOCITY[0],
  }
  cfg.rewards = {
    "arrival": RewardTermCfg(
      func=mdp.ended_by, weight=20.0, params={"term_names": ("goal_reached",)}
    ),
    "failure": RewardTermCfg(
      func=mdp.ended_by,
      weight=-20.0,
      params={"term_names": ("time_out", "off_route")},
    ),
    # There: -20, which the progress window pays for less than a meter here.
    "collision": RewardTermCfg(
      func=mdp.ended_by, weight=-200.0, params={"term_names": ("collision",)}
    ),
    # 3.2 per meter there. Full speed is worth as much per step here as it is there.
    "progress": RewardTermCfg(
      func=mdp.route_progress,
      weight=3.2 * _DRL_VO_MAX_SPEED / g7p.MAX_VELOCITY[0],
      params={**route, "window": 10},
    ),
    # There: -0.2 per meter within 0.9 m of the lidar, moving or not. Half a meter
    # short of a safe stop costs here about four times what full speed earns.
    "unsafe_speed": RewardTermCfg(
      func=mdp.unsafe_speed,
      weight=-10.0,
      params={
        **obstacles,
        "entity_name": "robot",
        "min_gap": MIN_GAP + STOPPING_MARGIN,
        "decel": g7p.MAX_DECEL[:2],
        "delay": COMMAND_DELAY,
        "limit": 0.5,
      },
    ),
    # Full speed needs 0.3 m of room on every side, half of it half as much.
    "squeezing_speed": RewardTermCfg(
      func=mdp.squeezing_speed,
      weight=-3.0,
      params={
        **obstacles,
        "entity_name": "robot",
        "full_speed_gap": 0.3,
        "max_speed": g7p.MAX_VELOCITY[0],
      },
    ),
    # Getting on along the route with at least ``MIN_GAP`` to everything.
    "clear_progress": RewardTermCfg(
      func=mdp.clear_progress,
      weight=0.3,
      params={
        **route,
        **obstacles,
        "entity_name": "robot",
        "min_gap": MIN_GAP,
        "max_speed": g7p.MAX_VELOCITY[0],
      },
    ),
    # Drifting at 0.1 m/s towards what is beside the robot costs four times what
    # full speed earns. The reach leaves the middle of the narrowest passage free.
    "closing_in": RewardTermCfg(
      func=mdp.closing_in,
      weight=-20.0,
      params={**obstacles, "entity_name": "robot", "within": 0.15},
    ),
    # Nearer than ``MIN_GAP``, asking for a twist that leads nearer still costs as
    # much as moving that way: the first shows at once, the second only later.
    "asking_to_close_in": RewardTermCfg(
      func=mdp.asking_to_close_in,
      weight=-20.0,
      params={**obstacles, "entity_name": "robot", **twist, "within": MIN_GAP},
    ),
    # Less than being too close costs, so that going in and out again never pays.
    "making_room": RewardTermCfg(
      func=mdp.making_room,
      weight=5.0,
      params={
        **obstacles,
        "entity_name": "robot",
        "min_gap": MIN_GAP,
        "max_speed": 0.1,
      },
    ),
    # Standing too close costs as well, so that the robot makes room first.
    "too_close": RewardTermCfg(
      func=mdp.too_close, weight=-2.0, params={**obstacles, "min_gap": MIN_GAP}
    ),
    # There: -0.1 per rad/s above half the highest yaw rate.
    "turning": RewardTermCfg(
      func=mdp.fast_turning,
      weight=-0.1 * _DRL_VO_MAX_YAW_RATE,
      params={
        "entity_name": "robot",
        "threshold": g7p.MAX_VELOCITY[2] / 2.0,
        "max_yaw_rate": g7p.MAX_VELOCITY[2],
      },
    ),
    "vo_heading": RewardTermCfg(func=mdp.vo_heading, weight=0.6, params=vo),
    "action_excess": RewardTermCfg(
      func=mdp.action_excess, weight=-0.2, params=dict(twist)
    ),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "goal_reached": TerminationTermCfg(func=mdp.route_finished, params=dict(route)),
    "collision": TerminationTermCfg(func=mdp.collision, params=dict(obstacles)),
    # DRL-VO has no such limit. Here nothing else stops a robot that drives off
    # through an open side of the corridor.
    "off_route": TerminationTermCfg(
      func=mdp.off_route, params={**route, "max_error": 3.0}
    ),
    "tipped": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": 0.35}
    ),
  }
  if not play:
    # The route is 28 m long: time for about half the top speed on average.
    cfg.episode_length_s = 75.0
  return cfg


def g7p_drl_vo_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO with a CNN over the scans, after DRL-VO's early-fusion network.

  The network is far smaller than DRL-VO's ResNet, because the image is 2 x 10 x 80
  instead of 3 x 80 x 80. Its feature map is flattened, not averaged, so that the
  direction of what the scans show is kept.
  """
  cfg = g7p_route_obstacles_ppo_runner_cfg()
  for model in (cfg.actor, cfg.critic):
    model.class_name = "CNNModel"
    model.cnn_cfg = {
      "output_channels": (32, 64, 32),
      "kernel_size": 3,
      "stride": 2,
      "padding": "zeros",
      "activation": "elu",
    }
  # DRL-VO's 0.0 ends exploration by 600 iterations, before the policy has learned
  # to brake. The inherited 0.005 is made for tasks that penalize the action itself.
  cfg.algorithm.entropy_coef = 0.001
  cfg.obs_groups = {"actor": ("actor", "scan"), "critic": ("critic", "scan")}
  cfg.experiment_name = "g7p_drl_vo"
  return cfg
