"""G7P goal navigation, set up like DRL-robot-navigation."""

from __future__ import annotations

import math

from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.navigation import mdp
from mjlab.tasks.route_tracking.route_tracking_env_cfg import (
  g7p_route_obstacles_ppo_runner_cfg,
  g7p_route_tracking_env_cfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

GOAL_REACHED_DISTANCE = 0.3
"""Distance of the robot's center to the goal that counts as arriving (m)."""


def g7p_navigation_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Drive to a goal point among obstacles with forward speed and yaw rate.

  Robot, physics, control rate (20 Hz) and domain randomization are those of the
  route-tracking task. Compared with DRL-robot-navigation:

  * State: 20 lidar sectors over the front 180 degrees, distance and bearing of the
    goal, and the last velocity command, as there. Each is scaled to about [0, 1].
    The sectors are taken from the merged scan of the robot's two lidars, which sit
    on two opposite corners and each see 260 degrees.
  * Action: (linear, angular) in [-1, 1], as there. Here they pass the robot's
    velocity smoother, so the state holds the smoothed command, not the raw action.
  * Reward: +100 at the goal, -100 for a collision, otherwise
    (v - |w| - closeness) / 2 per 0.1 s with v and w as fractions of their maximum.
    The step is 0.05 s here, so the per-step terms are halved.
  * Added: a reward for approaching the goal, as large as the one for driving at
    full speed. With the arrival reward alone, TD3 learned to avoid obstacles here
    but not to go to the goal. Set the weight of ``goal_progress`` to 0 to drop it.
  * Added: goals start within 2.5 m and move away as the robot reaches them. Random
    driving arrives at too few distant goals to learn from.
  * A collision is the robot's rectangular outline touching something, not a lidar
    range below a threshold.
  """
  cfg = g7p_route_tracking_env_cfg(play=play)
  goal = {"command_name": "goal"}
  twist = {"action_name": "twist"}
  goal_cfg = mdp.GoalCommandCfg(
    entity_name="robot",
    footprint=g7p.FOOTPRINT,
    lidar_mounts=tuple((x, y, yaw) for x, y, _, yaw in g7p.LIDAR_MOUNTS.values()),
    lidar_half_fov=g7p.LIDAR_HALF_FOV,
    lidar_range=g7p.LIDAR_RANGE,
    lidar_height=g7p.LIDAR_MOUNTS["front"][2],
    debug_vis=True,
  )

  cfg.commands = {"goal": goal_cfg}
  cfg.actions = {
    "twist": mdp.SwerveTwistActionCfg(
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

  def observation_terms() -> dict[str, ObservationTermCfg]:
    return {
      "scan": ObservationTermCfg(
        func=mdp.lidar_scan,
        params=dict(goal),
        noise=Unoise(-0.03, 0.03),
        scale=1.0 / goal_cfg.scan_range,
      ),
      "goal": ObservationTermCfg(
        func=mdp.goal_polar,
        params=dict(goal),
        noise=Unoise(-0.02, 0.02),
        scale=(1.0 / goal_cfg.scan_range, 1.0 / math.pi),
      ),
      "velocity_command": ObservationTermCfg(
        func=mdp.velocity_command, params=dict(twist)
      ),
    }

  cfg.observations = {
    "actor": ObservationGroupCfg(observation_terms(), enable_corruption=not play),
    "critic": ObservationGroupCfg(observation_terms()),
  }

  # Rewards are per step, as in DRL-robot-navigation, not per second.
  cfg.scale_rewards_by_dt = False
  reached = {**goal, "distance": GOAL_REACHED_DISTANCE}
  cfg.rewards = {
    "goal_reached": RewardTermCfg(func=mdp.goal_reached, weight=100.0, params=reached),
    "collision": RewardTermCfg(func=mdp.collision, weight=-100.0, params=dict(goal)),
    "forward_speed": RewardTermCfg(
      func=mdp.forward_speed, weight=0.25, params=dict(twist)
    ),
    "goal_progress": RewardTermCfg(
      func=mdp.goal_progress,
      weight=0.25 / g7p.MAX_VELOCITY[0],
      params=dict(goal),
    ),
    "turning": RewardTermCfg(func=mdp.turning, weight=-0.25, params=dict(twist)),
    "obstacle_proximity": RewardTermCfg(
      func=mdp.obstacle_proximity, weight=-0.25, params={**goal, "threshold": 1.0}
    ),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "goal_reached": TerminationTermCfg(func=mdp.goal_reached, params=reached),
    "collision": TerminationTermCfg(func=mdp.collision, params=dict(goal)),
    "tipped": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": 0.35}
    ),
  }
  cfg.curriculum = {}
  if not play:
    cfg.curriculum["goal_distance"] = CurriculumTermCfg(
      func=mdp.goal_distance,
      params={
        **goal,
        "termination_name": "goal_reached",
        "initial_distance": 2.5,
        "increment": 0.5,
        "success_rate": 0.7,
        "num_episodes": 500,
      },
    )
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.3, 0.3),
    "y": (-0.3, 0.3),
    "yaw": (-math.pi, math.pi),
  }
  cfg.scene.env_spacing = 2.0 * goal_cfg.arena_size
  cfg.viewer.distance = 9.0
  cfg.viewer.elevation = -55.0
  cfg.episode_length_s = 40.0
  return cfg


def g7p_navigation_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO configuration for the same task, as a baseline for TD3."""
  cfg = g7p_route_obstacles_ppo_runner_cfg()
  cfg.experiment_name = "g7p_navigation"
  return cfg
