"""Backflip task configuration.

A phase-conditioned backflip for a 12-DoF quadruped, after the Unitree Go2 task of
https://github.com/Robot-Nav/GO2_backflip (branch ``PPO-backflip``). The policy sees
a clock and has to take off, turn a full backward rotation, land and stand still
within ``phase_duration`` seconds. The actor only observes what the robot can
measure; the critic also sees the simulator's ground truth.

This module builds the robot-independent part. Robot packages call
:func:`make_backflip_env_cfg` and fill in the entity, the contact sensors and the
names that depend on the robot.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.backflip import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

COMMAND_NAME = "backflip"
ACTION_NAME = "joint_pos"

ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05
LIN_VEL_SCALE = 2.0
OBSERVATION_CLIP = (-100.0, 100.0)

# Domain randomization ranges. The critic observations are normalized by them.
ENCODER_BIAS_RANGE = (-0.02, 0.02)
BASE_COM_OFFSET_RANGE = (-0.015, 0.015)

# The sensor delay is drawn once per episode: the delay buffer resamples its lag
# on the first step after a reset and then every this many steps.
_SENSOR_DELAY_UPDATE_PERIOD = 100_000


def _sensor_noise(num_joints: int) -> mdp.EpisodeBiasNoiseCfg:
  """Per-step noise plus a per-episode bias on the scaled sensor packet."""

  def packet(ang_vel: float, gravity: float, joint_pos: float, joint_vel: float):
    upper = (
      (ang_vel,) * 3
      + (gravity,) * 3
      + (joint_pos,) * num_joints
      + (joint_vel,) * num_joints
    )
    return tuple(-value for value in upper), upper

  noise_min, noise_max = packet(0.025, 0.01, 0.01, 0.025)
  bias_min, bias_max = packet(0.05 * ANG_VEL_SCALE, 0.01, 0.01, 0.20 * JOINT_VEL_SCALE)
  return mdp.EpisodeBiasNoiseCfg(
    noise_cfg=Unoise(n_min=noise_min, n_max=noise_max),
    bias_min=bias_min,
    bias_max=bias_max,
  )


def make_backflip_env_cfg(num_joints: int = 12) -> ManagerBasedRlEnvCfg:
  """Create the base backflip task configuration."""

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    COMMAND_NAME: mdp.BackflipCommandCfg(),  # Robot names are set per-robot.
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    ACTION_NAME: mdp.BackflipJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,  # Override per-robot.
      use_default_offset=True,
      command_name=COMMAND_NAME,
    )
  }

  ##
  # Observations
  ##

  sensor_params = {"ang_vel_scale": ANG_VEL_SCALE, "joint_vel_scale": JOINT_VEL_SCALE}
  command_terms = {
    "actions": ObservationTermCfg(func=mdp.last_action),
    "prev_actions": ObservationTermCfg(func=mdp.prev_action),
    "phase": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": COMMAND_NAME}
    ),
  }

  actor_terms = {
    "sensors": ObservationTermCfg(
      func=mdp.onboard_sensors,
      params={**sensor_params, "biased": True},
      noise=_sensor_noise(num_joints),
      clip=OBSERVATION_CLIP,
      delay_min_lag=0,
      delay_max_lag=2,
      delay_update_period=_SENSOR_DELAY_UPDATE_PERIOD,
      delay_per_env_phase=False,
    ),
    **command_terms,
  }

  critic_terms = {
    "base_height": ObservationTermCfg(func=mdp.base_height),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.base_lin_vel_yaw_frame, scale=LIN_VEL_SCALE, clip=OBSERVATION_CLIP
    ),
    "sensors": ObservationTermCfg(
      func=mdp.onboard_sensors, params=sensor_params, clip=OBSERVATION_CLIP
    ),
    **command_terms,
    # Ground truth of everything that is randomized.
    "motor_scales": ObservationTermCfg(
      func=mdp.motor_scales, params={"command_name": COMMAND_NAME}
    ),
    "pd_gain_scales": ObservationTermCfg(func=mdp.pd_gain_scales),
    "encoder_bias": ObservationTermCfg(
      func=mdp.encoder_bias, params={"scale": 1.0 / ENCODER_BIAS_RANGE[1]}
    ),
    "latency": ObservationTermCfg(
      func=mdp.latency, params={"action_name": ACTION_NAME}
    ),
    "base_mass": ObservationTermCfg(
      func=mdp.body_mass_scales,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Per-robot.
    ),
    "base_com": ObservationTermCfg(
      func=mdp.body_com_offset,
      params={
        "scale": 1.0 / BASE_COM_OFFSET_RANGE[1],
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Per-robot.
      },
    ),
    "limb_mass": ObservationTermCfg(
      func=mdp.body_mass_scales,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Per-robot.
    ),
    "friction": ObservationTermCfg(
      func=mdp.geom_friction,
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=())},  # Per-robot.
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=True
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  ##
  # Events
  ##

  events = {
    # Every episode starts from the same standing pose.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
        "operation": "abs",
        "ranges": (0.5, 1.25),
        "shared_random": True,
      },
    ),
    "base_inertia": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "alpha_range": (0.0, 0.0),  # Set per-robot from the added mass range.
        "t_range": BASE_COM_OFFSET_RANGE,
      },
    ),
    "limb_inertia": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        # Mass and inertia scale by exp(2 * alpha): 0.95 to 1.05.
        "alpha_range": (-0.0256, 0.0244),
      },
    ),
    "motor_envelope": EventTermCfg(
      mode="reset",
      func=mdp.randomize_motor_envelope,
      params={
        "command_name": COMMAND_NAME,
        "torque_scale_range": (0.75, 1.00),
        "velocity_scale_range": (0.85, 1.00),
      },
    ),
    "pd_gains": EventTermCfg(
      mode="reset",
      func=dr.pd_gains,
      params={"kp_range": (0.8, 1.2), "kd_range": (0.8, 1.2)},
    ),
    "encoder_bias": EventTermCfg(
      mode="reset",
      func=dr.encoder_bias,
      params={"bias_range": ENCODER_BIAS_RANGE},
    ),
  }

  ##
  # Rewards
  ##

  flip = {"command_name": COMMAND_NAME}
  flip_action = {**flip, "action_name": ACTION_NAME}

  rewards = {
    "termination": RewardTermCfg(func=mdp.is_terminated, weight=-1000.0),
    # Takeoff and rotation.
    "ang_vel_y": RewardTermCfg(func=mdp.flip_pitch_rate, weight=5.0, params=flip),
    "ang_vel_z": RewardTermCfg(func=mdp.yaw_rate, weight=-1.0),
    "lin_vel_z": RewardTermCfg(
      func=mdp.takeoff_upward_velocity, weight=20.0, params=flip
    ),
    "orientation_control": RewardTermCfg(
      func=mdp.orientation_schedule_error, weight=-1.0, params=flip
    ),
    "rotation_progress": RewardTermCfg(
      func=mdp.rotation_progress, weight=50.0, params=flip
    ),
    "flip_completion": RewardTermCfg(
      func=mdp.flip_completion, weight=500.0, params=flip
    ),
    "flip_success": RewardTermCfg(func=mdp.flip_success, weight=500.0, params=flip),
    # Standing before the flip and after landing.
    "feet_height_before_backflip": RewardTermCfg(
      func=mdp.feet_height_before_takeoff,
      weight=-30.0,
      params={**flip, "asset_cfg": SceneEntityCfg("robot", site_names=())},
    ),
    "height_control": RewardTermCfg(
      func=mdp.standing_height_error,
      weight=-10.0,
      params={**flip, "target_height": 0.0},  # Set per-robot.
    ),
    "default_pose": RewardTermCfg(
      func=mdp.standing_pose_error, weight=-5.0, params=flip
    ),
    # Style of the flight: legs tucked, and joints that should not take part.
    "air_pose": RewardTermCfg(func=mdp.air_pose, weight=8.0, params=flip),
    "still_joints": RewardTermCfg(
      func=mdp.joint_deviation,
      weight=-5.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=())},  # Per-robot.
    ),
    "recovery_upright": RewardTermCfg(
      func=mdp.recovery_upright, weight=5.0, params=flip
    ),
    "recovery_height": RewardTermCfg(
      func=mdp.recovery_height,
      weight=3.0,
      params={**flip, "target_height": 0.0},  # Set per-robot.
    ),
    "recovery_default_pose": RewardTermCfg(
      func=mdp.recovery_default_pose, weight=2.0, params=flip
    ),
    "recovery_still": RewardTermCfg(func=mdp.recovery_still, weight=2.0, params=flip),
    "landed_base_sway": RewardTermCfg(
      func=mdp.landed_base_sway, weight=-20.0, params=flip
    ),
    "landed_action_rate": RewardTermCfg(
      func=mdp.landed_action_rate, weight=-0.5, params=flip
    ),
    "recovery_feet_contact": RewardTermCfg(
      func=mdp.recovery_feet_contact, weight=2.0, params=flip
    ),
    # Symmetry and smoothness.
    "actions_symmetry": RewardTermCfg(
      func=mdp.action_symmetry,
      weight=-0.1,
      params={"action_name": ACTION_NAME, "pairs": ()},  # Set per-robot.
    ),
    "rear_leg_symmetry": RewardTermCfg(
      func=mdp.rear_leg_symmetry,
      weight=-0.5,
      params={**flip, "pairs": ()},  # Set per-robot.
    ),
    "gravity_y": RewardTermCfg(func=mdp.lateral_tilt, weight=-10.0),
    "feet_distance": RewardTermCfg(
      func=mdp.feet_lateral_distance,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", site_names=())},  # Per-robot.
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "action_jerk": RewardTermCfg(func=mdp.action_jerk, weight=-0.02, params=flip),
    "rear_leg_action_rate": RewardTermCfg(
      func=mdp.rear_leg_action_rate,
      weight=-0.03,
      params={**flip_action, "rear_joint_keys": ()},  # Set per-robot.
    ),
    # Hardware safety; all of these scale with the safety curriculum.
    "dof_vel_limits": RewardTermCfg(
      func=mdp.joint_vel_limits, weight=-20.0, params={**flip, "soft_ratio": 0.80}
    ),
    "recovery_dof_velocity": RewardTermCfg(
      func=mdp.recovery_joint_vel, weight=-2.0, params=flip
    ),
    "dof_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_soft_limits, weight=-20.0, params=flip
    ),
    "joint_target_limits": RewardTermCfg(
      func=mdp.joint_target_limits, weight=-10.0, params=flip_action
    ),
    "head_clearance": RewardTermCfg(
      func=mdp.head_clearance, weight=-5.0, params={**flip, "min_height": 0.08}
    ),
    "head_contact": RewardTermCfg(
      func=mdp.head_contact, weight=-20.0, params={**flip, "force_scale": 40.0}
    ),
    "undesired_body_contact": RewardTermCfg(
      func=mdp.undesired_body_contact,
      weight=-10.0,
      params={**flip, "force_scale": 100.0},
    ),
    "landing_impact": RewardTermCfg(
      func=mdp.landing_impact, weight=-10.0, params={**flip, "force_threshold": 200.0}
    ),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "joint_velocity": TerminationTermCfg(
      func=mdp.joint_velocity_violation, params=flip
    ),
    "joint_position": TerminationTermCfg(
      func=mdp.joint_position_violation, params=flip
    ),
    "body_contact": TerminationTermCfg(func=mdp.unsafe_body_contact, params=flip),
  }

  ##
  # Assemble and return
  ##

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=2.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,
    episode_length_s=3.0,
  )


def set_play_mode(cfg: ManagerBasedRlEnvCfg) -> None:
  """Nominal robot, no noise, fixed latency and the full safety envelope."""
  cfg.observations["actor"].enable_corruption = False
  sensors = cfg.observations["actor"].terms["sensors"]
  sensors.delay_min_lag = 0
  sensors.delay_max_lag = 0

  action = cfg.actions[ACTION_NAME]
  assert isinstance(action, mdp.BackflipJointPositionActionCfg)
  action.fixed_delay_steps = 1

  command = cfg.commands[COMMAND_NAME]
  assert isinstance(command, mdp.BackflipCommandCfg)
  command.safety_curriculum_start = 1.0

  for name in (
    "friction",
    "base_inertia",
    "limb_inertia",
    "motor_envelope",
    "pd_gains",
    "encoder_bias",
  ):
    cfg.events.pop(name, None)
