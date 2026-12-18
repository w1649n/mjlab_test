"""G7P route tracking: RL corrects the velocity command of a route follower."""

from __future__ import annotations

from dataclasses import replace

from mjlab.asset_zoo.robots import get_g7p_robot_cfg
from mjlab.asset_zoo.robots.g7p import g7p_constants as g7p
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.route_tracking import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

_PREVIEW = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
_TIMESTEP = 0.001  # As in the G7P simulator (g7sim.model.TIMESTEP).
_STEPS_PER_ITERATION = 24


def g7p_route_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the G7P route-tracking environment configuration."""
  route = {"command_name": "route"}

  def observation_terms() -> dict[str, ObservationTermCfg]:
    return {
      "route_errors": ObservationTermCfg(
        func=mdp.route_errors, params=dict(route), noise=Unoise(-0.02, 0.02)
      ),
      "route_preview": ObservationTermCfg(
        func=mdp.route_preview,
        params={**route, "distances": _PREVIEW},
        noise=Unoise(-0.02, 0.02),
      ),
      "velocity": ObservationTermCfg(
        func=mdp.planar_velocity,
        params={"entity_name": "robot"},
        noise=Unoise(-0.03, 0.03),
      ),
      "nominal_command": ObservationTermCfg(
        func=mdp.generated_commands, params=dict(route)
      ),
      "velocity_command": ObservationTermCfg(
        func=mdp.velocity_command, params={"action_name": "twist"}
      ),
      "last_action": ObservationTermCfg(func=mdp.last_action),
    }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_g7p_robot_cfg()},
      num_envs=1,
      env_spacing=4.0,
    ),
    commands={
      "route": mdp.RouteCommandCfg(
        entity_name="robot",
        debug_vis=True,
        # Like the rotation shim and TEB on the robot: slower than the smoother
        # allows most of the time, often not facing along the route, and jittery.
        speed_range=(0.3, g7p.MAX_VELOCITY[0]),
        max_curve_yaw_rate=0.3,
        decel=0.3,
        max_lateral_speed=g7p.MAX_VELOCITY[1],
        max_yaw_rate=g7p.MAX_VELOCITY[2],
        nominal_accel=g7p.MAX_ACCEL[0],
        nominal_decel=g7p.MAX_DECEL[0],
        creep_angle=0.3,
        rotate_angle=0.8,
        heading_offset_prob=0.4,
        slowdown_prob=0.3,
        jitter_std=(0.03, 0.005, 0.015),
      )
    },
    actions={
      "twist": mdp.SwerveResidualActionCfg(
        entity_name="robot",
        command_name="route",
        wheel_joint_names=g7p.WHEEL_JOINT_NAMES,
        steer_joint_names=g7p.STEER_JOINT_NAMES,
        wheel_positions=g7p.WHEEL_POSITIONS,
        wheel_radius=g7p.WHEEL_RADIUS,
        wheel_frictionloss=g7p.WHEEL_FRICTIONLOSS,
        steer_limit=g7p.STEER_LIMIT,
        steer_rate=g7p.STEER_RATE,
        scale=(0.2, 0.1, 0.2),
        min_velocity=g7p.MIN_VELOCITY,
        max_velocity=g7p.MAX_VELOCITY,
        max_accel=g7p.MAX_ACCEL,
        max_decel=g7p.MAX_DECEL,
        smoothing_frequency=g7p.SMOOTHER_RATE,
      )
    },
    observations={
      "actor": ObservationGroupCfg(observation_terms(), enable_corruption=True),
      "critic": ObservationGroupCfg(observation_terms()),
    },
    events={
      "reset_base": EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (0.0, 0.1), "y": (-0.1, 0.1), "yaw": (-0.8, 0.8)}},
      ),
      "reset_joints": EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
          "position_range": (0.0, 0.0),
          "velocity_range": (0.0, 0.0),
          "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        },
      ),
      # Nominal 40 kg scaled by exp(2 * alpha): 5 to 80 kg, the rated payload.
      "payload": EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=("payload",)),
          "alpha_range": (-1.04, 0.346),
          "t1_range": (-0.1, 0.1),
          "t2_range": (-0.1, 0.1),
        },
      ),
      # The base and top module weights are still TBD in the specification.
      "base_mass": EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=("base", "conveyor")),
          "alpha_range": (-0.11, 0.09),
        },
      ),
      "wheel_friction": EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
          "asset_cfg": SceneEntityCfg("robot", geom_names=("wheel_.._col",)),
          "ranges": (0.5, 1.1),
          "operation": "abs",
          "shared_random": True,
        },
      ),
    },
    rewards={
      "lateral": RewardTermCfg(
        func=mdp.track_lateral, weight=1.0, params={**route, "std": 0.2}
      ),
      "lateral_fine": RewardTermCfg(
        func=mdp.track_lateral, weight=2.0, params={**route, "std": 0.04}
      ),
      "speed": RewardTermCfg(
        func=mdp.track_speed,
        weight=1.0,
        params={**route, "entity_name": "robot", "std": 0.2},
      ),
      "correction": RewardTermCfg(func=mdp.correction_l2, weight=-0.02),
      "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
      "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
    },
    terminations={
      "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
      "route_finished": TerminationTermCfg(
        func=mdp.route_finished, params=dict(route), time_out=True
      ),
      "off_route": TerminationTermCfg(
        func=mdp.off_route, params={**route, "max_error": 0.6}
      ),
      "tipped": TerminationTermCfg(
        func=mdp.bad_orientation, params={"limit_angle": 0.35}
      ),
    },
    curriculum={
      "curvature": CurriculumTermCfg(
        func=mdp.route_curvature,
        params={
          **route,
          "stages": [
            {"step": 0, "max_curvature": 0.3},
            {"step": 50 * _STEPS_PER_ITERATION, "max_curvature": 0.8},
            {"step": 150 * _STEPS_PER_ITERATION, "max_curvature": 1.5},
          ],
        },
      )
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base",
      distance=4.0,
      elevation=-30.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      # The stiff wheel servos need an explicit integrator and a small step.
      mujoco=MujocoCfg(
        timestep=_TIMESTEP, integrator="euler", cone="elliptic", impratio=10.0
      ),
      nconmax=16,
      njmax=80,
    ),
    # One step per command of the Nav2 controller and of the motor control node.
    decimation=round(1.0 / (g7p.CONTROL_RATE * _TIMESTEP)),
    episode_length_s=20.0,
  )

  if play:
    cfg.episode_length_s = 1e10
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
  return cfg


def g7p_route_obstacles_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Route tracking with walls, static obstacles and suddenly appearing ones."""
  cfg = g7p_route_tracking_env_cfg(play=play)
  route = {"command_name": "route"}
  obstacles = {"obstacles_name": "obstacles"}
  speed = {
    **route,
    **obstacles,
    "entity_name": "robot",
    "touching_speed": 0.25,
    "speed_per_meter": 1.0,
  }

  cfg.commands["obstacles"] = mdp.RouteObstaclesCfg(
    entity_name="robot",
    route_command_name="route",
    footprint=g7p.FOOTPRINT,
    braking_decel=g7p.MAX_DECEL[0],
    lidar_mounts=tuple((x, y, yaw) for x, y, _, yaw in g7p.LIDAR_MOUNTS.values()),
    lidar_half_fov=g7p.LIDAR_HALF_FOV,
    lidar_range=g7p.LIDAR_RANGE,
    debug_vis=True,
  )
  # The correction must be able to stop the robot and to steer it off the route.
  twist = cfg.actions["twist"]
  assert isinstance(twist, mdp.SwerveResidualActionCfg)
  twist.scale = (0.8, 0.3, 0.8)
  twist.obstacles_name = "obstacles"

  for group in cfg.observations.values():
    group.terms["scan"] = ObservationTermCfg(
      func=mdp.obstacle_scan, params=dict(obstacles), noise=Unoise(-0.03, 0.03)
    )

  cfg.rewards = {
    "route": RewardTermCfg(
      func=mdp.track_route_unless_blocked,
      weight=1.5,
      params={**route, **obstacles, "lateral_std": 0.1},
    ),
    "progress": RewardTermCfg(func=mdp.route_progress, weight=2.0, params=dict(speed)),
    "overspeed": RewardTermCfg(func=mdp.overspeed, weight=-5.0, params=dict(speed)),
    "safeguard": RewardTermCfg(
      func=mdp.blocked_command, weight=-5.0, params={"action_name": "twist"}
    ),
    "close_pass": RewardTermCfg(
      func=mdp.close_pass, weight=-2.0, params={**obstacles, "margin": 0.2}
    ),
    "correction": RewardTermCfg(func=mdp.correction_l2, weight=-0.02),
    "heading_correction": RewardTermCfg(
      func=mdp.heading_correction, weight=-1.0, params=dict(obstacles)
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-400.0),
  }
  cfg.terminations["off_route"].params["max_error"] = 2.0
  cfg.terminations["collision"] = TerminationTermCfg(
    func=mdp.collision, params=dict(obstacles)
  )
  if not play:
    obstacles_cfg = cfg.commands["obstacles"]
    assert isinstance(obstacles_cfg, mdp.RouteObstaclesCfg)
    obstacles_cfg.close_start_prob = 0.3
    cfg.events["reset_base"].params["pose_range"] = {
      "x": (0.0, 0.1),
      "y": (-0.2, 0.2),
      "yaw": (-0.8, 0.8),
    }
    cfg.episode_length_s = 30.0
    cfg.curriculum["curvature"].params["stages"] = [
      {"step": 0, "max_curvature": 0.3},
      {"step": 300 * _STEPS_PER_ITERATION, "max_curvature": 0.8},
    ]
  route_cfg = cfg.commands["route"]
  assert isinstance(route_cfg, mdp.RouteCommandCfg)
  route_cfg.max_curvature = 0.8
  return cfg


def g7p_route_people_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Route tracking with obstacles and walking people."""
  cfg = g7p_route_obstacles_env_cfg(play=play)
  obstacles = cfg.commands["obstacles"]
  assert isinstance(obstacles, mdp.RouteObstaclesCfg)
  obstacles.num_people = 6
  # One scan shows where things are, earlier ones show how they move.
  for group in cfg.observations.values():
    for lag in (4, 8):
      group.terms[f"scan_{lag}_steps_ago"] = replace(
        group.terms["scan"], delay_min_lag=lag, delay_max_lag=lag
      )
  return cfg


def g7p_route_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the PPO configuration for G7P route tracking."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.002,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.98,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g7p_route_tracking",
    save_interval=50,
    num_steps_per_env=_STEPS_PER_ITERATION,
    max_iterations=500,
  )


def g7p_route_obstacles_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the PPO configuration for G7P route tracking with obstacles."""
  cfg = g7p_route_tracking_ppo_runner_cfg()
  cfg.actor.hidden_dims = (256, 256, 128)
  cfg.critic.hidden_dims = (256, 256, 128)
  # Going around an obstacle pays off only after several seconds.
  cfg.algorithm.gamma = 0.99
  # Enough to keep exploring: the action-rate penalty alone drives the noise to zero.
  cfg.algorithm.entropy_coef = 0.005
  cfg.experiment_name = "g7p_route_obstacles"
  cfg.max_iterations = 1500
  return cfg


def g7p_route_people_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the PPO configuration for G7P route tracking among people."""
  cfg = g7p_route_obstacles_ppo_runner_cfg()
  cfg.experiment_name = "g7p_route_people"
  return cfg
