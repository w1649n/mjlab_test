"""G7P docking: line the robot up with the V plate of a feed-in station."""

from __future__ import annotations

import math

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.docking import mdp
from mjlab.tasks.route_tracking.route_tracking_env_cfg import (
  g7p_route_obstacles_ppo_runner_cfg,
  g7p_route_tracking_env_cfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

DOCKING_MAX_VELOCITY = (0.2, 0.1, 0.4)
"""Largest (vx, vy, wz) while docking. vx and wz are ``closing_max_vel_x`` and
``closing_max_ang_z`` of the robot's Conveyor task; vy is an ESTIMATE."""


def g7p_docking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Drive from where navigation stops to the docking pose in front of a V plate.

  Robot, physics, control rate (20 Hz) and domain randomization are those of the
  route-tracking task. This task takes over where navigation hands the robot off, up
  to 2 m in front of the station, up to 0.5 m beside its docking line and up to
  about 35 degrees off its heading.

  * Station: the feed-in table of the G7P simulator, see ``mdp.StationCfg``. The V
    plate sits at another place along the station's front in every episode, and its
    wings have another length. The docking pose stays in front of the middle of
    the station, which the lidar can tell from the table's legs.
  * State: the ranges of the front lidar's rays within 75 degrees of straight ahead,
    one per degree, the measured velocity, the last velocity command and the last
    action. The policy is not told where the plate is; the critic is.
  * Action: (vx, vy, wz) in [-1, 1], times ``DOCKING_MAX_VELOCITY``. It passes the
    robot's velocity smoother.
  * Reward: being at the docking pose and facing the plate squarely, each on a coarse
    and a fine scale, plus a bonus for standing still within the tolerances.
  * An episode ends when the robot's outline touches the station, or when the robot
    drives or turns away from it. Docking does not end it: the policy has to learn
    to stay. With ``play``, the next episode starts once the robot has stayed docked
    for 2 s, and after 40 s if it has not.
  """
  cfg = g7p_route_tracking_env_cfg(play=play)
  station = {"command_name": "station"}
  twist = {"action_name": "twist"}
  mount_x, mount_y, mount_z, mount_yaw = g7p.LIDAR_MOUNTS["front"]
  station_cfg = mdp.StationCommandCfg(
    entity_name="robot",
    footprint=g7p.FOOTPRINT,
    lidar_mount=(mount_x, mount_y, mount_yaw),
    lidar_half_fov=g7p.LIDAR_HALF_FOV,
    lidar_range=g7p.LIDAR_RANGE,
    lidar_height=mount_z,
    debug_vis=True,
  )

  cfg.commands = {"station": station_cfg}
  cfg.actions = {
    "twist": mdp.SwerveVelocityActionCfg(
      entity_name="robot",
      wheel_joint_names=g7p.WHEEL_JOINT_NAMES,
      steer_joint_names=g7p.STEER_JOINT_NAMES,
      wheel_positions=g7p.WHEEL_POSITIONS,
      wheel_radius=g7p.WHEEL_RADIUS,
      wheel_frictionloss=g7p.WHEEL_FRICTIONLOSS,
      steer_limit=g7p.STEER_LIMIT,
      steer_rate=g7p.STEER_RATE,
      scale=DOCKING_MAX_VELOCITY,
      min_velocity=g7p.MIN_VELOCITY,
      max_velocity=g7p.MAX_VELOCITY,
      max_accel=g7p.MAX_ACCEL,
      max_decel=g7p.MAX_DECEL,
      smoothing_frequency=g7p.SMOOTHER_RATE,
    )
  }

  def observation_terms() -> dict[str, ObservationTermCfg]:
    return {
      "scan": ObservationTermCfg(
        func=mdp.plate_scan,
        params=dict(station),
        # The G7P simulator assumes 2 to 7 mm (1 sigma) of range noise.
        noise=Unoise(-0.01, 0.01),
        scale=1.0 / station_cfg.scan_range,
      ),
      "velocity": ObservationTermCfg(
        func=mdp.planar_velocity,
        params={"entity_name": "robot"},
        noise=Unoise(-0.03, 0.03),
      ),
      "velocity_command": ObservationTermCfg(
        func=mdp.velocity_command, params=dict(twist)
      ),
      "last_action": ObservationTermCfg(func=mdp.last_action),
    }

  critic_terms = observation_terms()
  critic_terms["errors"] = ObservationTermCfg(
    func=mdp.docking_errors, params=dict(station)
  )
  critic_terms["plate_shift"] = ObservationTermCfg(
    func=mdp.plate_shift, params=dict(station)
  )
  cfg.observations = {
    "actor": ObservationGroupCfg(observation_terms(), enable_corruption=not play),
    "critic": ObservationGroupCfg(critic_terms),
  }

  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "yaw": (-0.3, 0.3),
  }

  cfg.rewards = {
    "position": RewardTermCfg(
      func=mdp.position_tracking, weight=1.0, params={**station, "std": 0.5}
    ),
    "position_fine": RewardTermCfg(
      func=mdp.position_tracking, weight=2.0, params={**station, "std": 0.05}
    ),
    "heading": RewardTermCfg(
      func=mdp.heading_tracking, weight=0.5, params={**station, "std": 0.3}
    ),
    "heading_fine": RewardTermCfg(
      func=mdp.heading_tracking,
      weight=1.0,
      params={**station, "std": 0.05, "within": 0.3},
    ),
    "docked": RewardTermCfg(
      func=mdp.docked, weight=3.0, params={**station, **twist, "max_speed": 0.02}
    ),
    "proximity": RewardTermCfg(
      func=mdp.station_proximity, weight=-2.0, params={**station, "margin": 0.08}
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "collision": TerminationTermCfg(func=mdp.collision, params=dict(station)),
    "strayed": TerminationTermCfg(
      func=mdp.strayed,
      params={**station, "max_offset": 3.5, "max_heading": math.radians(80.0)},
    ),
    "tipped": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": 0.35}
    ),
  }
  if play:
    cfg.terminations["docked"] = TerminationTermCfg(
      func=mdp.stayed_docked, params={**station, "duration": 2.0}, time_out=True
    )
  cfg.curriculum = {}
  cfg.scene.env_spacing = 6.0
  cfg.viewer.distance = 5.0
  cfg.viewer.elevation = -50.0
  cfg.episode_length_s = 40.0 if play else 25.0
  return cfg


def g7p_docking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the PPO configuration for G7P docking."""
  cfg = g7p_route_obstacles_ppo_runner_cfg()
  cfg.experiment_name = "g7p_docking"
  return cfg
