"""Two-leg stand ("handstand") task configuration.

Adapted from Legged_gym_handstand-for-DeepRobotics-JueYing-Lite3. The robot starts
in its four-leg stance on flat ground, lifts one pair of feet to ``target_height``
and balances on the other pair with its torso vertical. Reward weights follow the
reference's final configuration; like legged_gym, mjlab scales them by the step dt.

The actor sees the reference's 45-D proprioception (angular velocity, gravity,
command, joint positions and velocities, last action). Every variant keeps the
3-D velocity command, zero while the robot learns to stand.

Training raises the difficulty with ``mdp.stand_difficulty``: once most episodes
end standing, the torso pushes grow stronger and the velocity commands wider. Play
mode samples no commands, so the robot stands until it is driven with the
terminal's W/A/S/D (Q/E turn) keys, within the full command range.

With a ``terrain_generator`` the robot trains on generated terrain whose rows are
difficulty levels, unlocked by ``mdp.terrain_success_levels``. Lifted-foot heights
are then measured from the support feet instead of from z = 0.
"""

import math
from dataclasses import dataclass

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.handstand import mdp
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

# Body-frame gravity of the goal pose. Nose up stands on the hind legs (the
# reference's default, front feet lifted); nose down stands on the front legs.
NOSE_UP_GRAVITY = (-1.0, 0.0, 0.0)
NOSE_DOWN_GRAVITY = (1.0, 0.0, 0.0)

# Reference reward settings (legged_gym LeggedRobotCfg.rewards / params).
_LIFTED_FOOT_TARGET_HEIGHT = 0.6
_LIFTED_FOOT_HEIGHT_STD = 0.4
_EARLY_LANDING_THRESHOLD = 5.0
# legged_gym's exp(-err / 0.2) is exp(-err / std^2) with std = sqrt(0.2).
_TRACKING_STD = math.sqrt(0.2)

# Difficulty curriculum. Each level adds 10 N to the push force range and a tenth
# of the full command range (full from level 10). 2026-12-18: raised from 15 to
# 30 levels after run 2 held 150 N; level 30 pushes with up to 300 N per axis for
# 0.10-0.15 s (about 2 m/s on the 15.7 kg G23). A level is gained only when 95% of
# the episodes end standing.
_MAX_LEVEL = 30
_PUSH_FORCE_STEP = 10.0
_MAX_PUSH_FORCE = 300.0
_PROMOTE_RATE = 0.95
# An episode succeeds when it ends with the torso within 35 deg of the goal pose
# (2026-12-18, was 25 deg: slopes and stairs tilt the stand) and the lifted feet
# up. Terrain levels ignore failures within 2 s of a push.
_SUCCESS_MIN_ALIGNMENT = math.cos(math.radians(35.0))
_PUSH_FAILURE_WINDOW_S = 2.0
_COMMAND_STEP = 0.1
_PUSH_DURATION_S = (0.10, 0.15)
_PUSH_COOLDOWN_S = (4.0, 8.0)
# Lifted legs should only make small balancing motions once standing.
_LIFTED_LEG_JOINT_VEL_WEIGHT = -0.1
# 2026-12-18 run 1 settled into a tripod (one front foot up, sitting back) by
# iteration 750. Changes: tracking only pays in the stand pose, the height
# reward scores the lowest lifted foot, lifting pays more, the torque-rate cost
# starts low and grows with the curriculum, and some episodes start standing.
_LIFTED_FEET_AIRBORNE_WEIGHT = 5.0
_LIFTED_FEET_CLEAR_WEIGHT = 1.0
_LIFTED_FEET_CLEAR_HEIGHT = 0.025
_TORQUE_RATE_WEIGHTS = (-0.01, -0.06)  # At curriculum level 0 and the top level.
_STAND_INIT_FRACTION = 0.3
# 2026-12-18: the lifted legs rest folded against the body and reach out only to
# catch the balance; the tuck cost fades with the torso's angular speed.
_LIFTED_LEG_TUCK_WEIGHT = -0.5
_LIFTED_LEG_TUCK_BALANCE_STD = 1.0  # rad/s
# Resting height of a foot site on the ground (the foot sphere radius).
_SUPPORT_FOOT_HEIGHT = 0.022


@dataclass(frozen=True)
class HandstandRobotSpec:
  """Robot-specific names and settings of the two-leg stand task."""

  robot: EntityCfg
  base_body_name: str
  lifted_foot_geoms: tuple[str, ...]
  """Collision geoms of the feet to lift."""
  support_foot_geoms: tuple[str, ...]
  """Collision geoms of the feet to stand on."""
  lifted_foot_sites: tuple[str, ...]
  """Sites at the lifted feet, used for their height."""
  foot_sites: tuple[str, ...]
  """Sites at all feet, observed by the critic."""
  leg_geoms: tuple[str, ...]
  """Thigh and shank geoms: ground contact voids the lift rewards."""
  torso_geoms: tuple[str, ...]
  """Torso geoms: ground contact ends the episode."""
  lifted_leg_joints: tuple[str, ...]
  """Joint name regexes of the lifted legs, kept still while standing."""
  support_foot_sites: tuple[str, ...]
  """Sites at the support feet: heights on terrain are measured from them."""
  target_gravity: tuple[float, float, float] = NOSE_UP_GRAVITY
  action_scale: float | dict[str, float] = 0.25
  stand_init_joint_pos: dict[str, float] | None = None
  """Joint positions (regex -> rad) of the stand pose some training episodes
  start in; None starts every episode in the four-leg stance."""
  stand_init_height: float = 0.0
  """Root height above the ground in the stand pose."""
  lifted_leg_tuck_pos: dict[str, float] | None = None
  """Folded pose (joint regex -> rad) the lifted legs rest in while balanced, or
  None for no tuck cost."""
  max_command: tuple[float, float, float] = (0.5, 0.3, 0.8)
  """Largest commanded (vx, vy, wz) in the facing frame, reached by the curriculum
  and available to the play-mode keyboard."""


def make_handstand_env_cfg(
  spec: HandstandRobotSpec,
  play: bool = False,
  terrain_generator: TerrainGeneratorCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create the two-leg stand task configuration for a quadruped.

  Flat ground by default; ``terrain_generator`` (curriculum mode, rows as levels)
  trains on generated terrain instead.
  """
  support_sites = SceneEntityCfg("robot", site_names=spec.support_foot_sites)
  rough = terrain_generator is not None

  ##
  # Sensors
  ##

  lifted_feet_contact = ContactSensorCfg(
    name="lifted_feet_contact",
    primary=ContactMatch(mode="geom", pattern=spec.lifted_foot_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  support_feet_contact = ContactSensorCfg(
    name="support_feet_contact",
    primary=ContactMatch(mode="geom", pattern=spec.support_foot_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  leg_ground_contact = ContactSensorCfg(
    name="leg_ground_contact",
    primary=ContactMatch(mode="geom", pattern=spec.leg_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )
  torso_ground_contact = ContactSensorCfg(
    name="torso_ground_contact",
    primary=ContactMatch(mode="geom", pattern=spec.torso_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )

  ##
  # Observations
  ##

  # Noise ranges are the reference's noise_scales in physical units.
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.4, n_max=0.4),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic_terms = {
    **actor_terms,
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "foot_height": ObservationTermCfg(
      func=mdp.site_height,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=spec.foot_sites),
        "reference_cfg": support_sites,
      },
    ),
    "lifted_foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": lifted_feet_contact.name},
    ),
    "support_foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": support_feet_contact.name},
    ),
  }
  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=spec.action_scale,
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##

  # The curriculum widens the ranges from zero during training. Play mode starts
  # standing still with the full ranges, the limits of the keyboard commands. The
  # command's own heading logic uses the body x axis, which turns vertical, so it
  # is off.
  vx, vy, wz = spec.max_command if play else (0.0, 0.0, 0.0)
  commands: dict[str, CommandTermCfg] = {
    "twist": mdp.UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(5.0, 10.0),
      rel_standing_envs=1.0 if play else 0.3,
      rel_heading_envs=0.0,
      heading_command=False,
      debug_vis=True,
      ranges=mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-vx, vx),
        lin_vel_y=(-vy, vy),
        ang_vel_z=(-wz, wz),
      ),
    )
  }

  ##
  # Events
  ##

  events: dict[str, EventTermCfg] = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        # On terrain, stay on the flat platform at the tile center.
        "pose_range": {
          "x": (-0.3, 0.3) if rough else (-0.5, 0.5),
          "y": (-0.3, 0.3) if rough else (-0.5, 0.5),
          "z": (0.0, 0.02),
          "yaw": (-math.pi, math.pi),
        },
        # The reference starts every episode with base velocities in +-0.5.
        "velocity_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (-0.5, 0.5),
          "roll": (-0.5, 0.5),
          "pitch": (-0.5, 0.5),
          "yaw": (-0.5, 0.5),
        },
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.3, 0.3),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=spec.lifted_foot_geoms + spec.support_foot_geoms
        ),
        "operation": "abs",
        "axes": [0],
        "ranges": (0.5, 1.25),
        "shared_random": True,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(spec.base_body_name,)),
        "operation": "add",
        "ranges": {
          0: (-0.025, 0.025),
          1: (-0.025, 0.025),
          2: (-0.03, 0.03),
        },
      },
    ),
  }
  if not play and spec.stand_init_joint_pos is not None:
    events["reset_in_stand_pose"] = EventTermCfg(
      func=mdp.reset_some_in_stand_pose,
      mode="reset",
      params={
        "fraction": _STAND_INIT_FRACTION,
        "target_gravity": spec.target_gravity,
        "root_height": spec.stand_init_height,
        "joint_pos": spec.stand_init_joint_pos,
        "joint_pos_noise": 0.1,
      },
    )
  if not play:
    # Short force impulses on the torso; stand_difficulty sets force_range.
    events["push_robot"] = EventTermCfg(
      func=mdp.tracked_body_impulse,
      mode="step",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(spec.base_body_name,)),
        "force_range": (0.0, 0.0),
        "torque_range": (0.0, 0.0),
        "duration_s": _PUSH_DURATION_S,
        "cooldown_s": _PUSH_COOLDOWN_S,
      },
    )

  ##
  # Rewards
  ##

  lifted_sites = SceneEntityCfg("robot", site_names=spec.lifted_foot_sites)
  rewards = {
    # Task.
    "handstand_orientation": RewardTermCfg(
      func=mdp.gravity_alignment,
      weight=3.2,
      params={"target_gravity": spec.target_gravity},
    ),
    "lifted_feet_height": RewardTermCfg(
      func=mdp.lifted_feet_height_exp,
      weight=17.5,
      params={
        "target_height": _LIFTED_FOOT_TARGET_HEIGHT,
        "std": _LIFTED_FOOT_HEIGHT_STD,
        "leg_sensor_name": leg_ground_contact.name,
        "support_cfg": support_sites,
        "support_foot_height": _SUPPORT_FOOT_HEIGHT,
        "asset_cfg": lifted_sites,
      },
    ),
    "lifted_feet_airborne": RewardTermCfg(
      func=mdp.lifted_feet_airborne,
      weight=_LIFTED_FEET_AIRBORNE_WEIGHT,
      params={
        "sensor_name": lifted_feet_contact.name,
        "leg_sensor_name": leg_ground_contact.name,
      },
    ),
    "lifted_feet_clear": RewardTermCfg(
      func=mdp.lifted_feet_clear,
      weight=_LIFTED_FEET_CLEAR_WEIGHT,
      params={
        "min_height": _LIFTED_FEET_CLEAR_HEIGHT,
        "support_cfg": support_sites,
        "support_foot_height": _SUPPORT_FOOT_HEIGHT,
        "asset_cfg": lifted_sites,
      },
    ),
    "lifted_feet_early_landing": RewardTermCfg(
      func=mdp.lifted_feet_early_landing,
      weight=1.5,
      params={
        "sensor_name": lifted_feet_contact.name,
        "threshold": _EARLY_LANDING_THRESHOLD,
      },
    ),
    "track_lin_vel": RewardTermCfg(
      func=mdp.track_lin_vel_facing,
      weight=10.0,
      params={
        "command_name": "twist",
        "std": _TRACKING_STD,
        "target_gravity": spec.target_gravity,
        "gated": True,
      },
    ),
    "track_ang_vel": RewardTermCfg(
      func=mdp.track_ang_vel_world_z,
      weight=5.0,
      params={
        "command_name": "twist",
        "std": _TRACKING_STD,
        "target_gravity": spec.target_gravity,
      },
    ),
    # Regularization.
    "ang_vel_xy": RewardTermCfg(func=mdp.base_ang_vel_xy_l2, weight=-0.3),
    "torques": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-5),
    "torque_rate": RewardTermCfg(
      func=mdp.actuator_force_rate_l2, weight=_TORQUE_RATE_WEIGHTS[0]
    ),
    "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.03),
    "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
    "lifted_leg_still": RewardTermCfg(
      func=mdp.lifted_leg_joint_vel_l2,
      weight=_LIFTED_LEG_JOINT_VEL_WEIGHT,
      params={
        "target_gravity": spec.target_gravity,
        "asset_cfg": SceneEntityCfg("robot", joint_names=spec.lifted_leg_joints),
      },
    ),
    "leg_collision": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": leg_ground_contact.name, "force_threshold": 0.1},
    ),
  }
  if spec.lifted_leg_tuck_pos is not None:
    rewards["lifted_leg_tuck"] = RewardTermCfg(
      func=mdp.lifted_leg_tuck_l2,
      weight=_LIFTED_LEG_TUCK_WEIGHT,
      params={
        "tuck_pos": spec.lifted_leg_tuck_pos,
        "target_gravity": spec.target_gravity,
        "balance_std": _LIFTED_LEG_TUCK_BALANCE_STD,
        "asset_cfg": SceneEntityCfg("robot", joint_names=spec.lifted_leg_joints),
      },
    )

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "torso_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": torso_ground_contact.name, "force_threshold": 1.0},
    ),
    "flipped_over": TerminationTermCfg(
      func=mdp.flipped_over,
      params={"max_gravity_z": 0.5},
    ),
  }
  if rough and not play:
    terminations["out_of_terrain_bounds"] = TerminationTermCfg(
      func=mdp.out_of_terrain_bounds, time_out=True
    )

  ##
  # Curriculum
  ##

  curriculum: dict[str, CurriculumTermCfg] = {}
  if not play:
    curriculum["stand_difficulty"] = CurriculumTermCfg(
      func=mdp.stand_difficulty,
      params={
        "push_event_name": "push_robot",
        "command_name": "twist",
        "target_gravity": spec.target_gravity,
        "lifted_sensor_name": lifted_feet_contact.name,
        "max_level": _MAX_LEVEL,
        "force_step": _PUSH_FORCE_STEP,
        "max_force": _MAX_PUSH_FORCE,
        "command_step": _COMMAND_STEP,
        "max_command": spec.max_command,
        "reward_weight_ramp": {"torque_rate": _TORQUE_RATE_WEIGHTS},
        "promote_rate": _PROMOTE_RATE,
        "min_alignment": _SUCCESS_MIN_ALIGNMENT,
      },
    )
    if rough:
      curriculum["terrain_levels"] = CurriculumTermCfg(
        func=mdp.terrain_success_levels,
        params={
          "target_gravity": spec.target_gravity,
          "lifted_sensor_name": lifted_feet_contact.name,
          "promote_rate": _PROMOTE_RATE,
          "min_alignment": _SUCCESS_MIN_ALIGNMENT,
          "push_event_name": "push_robot",
          "push_failure_window_s": _PUSH_FAILURE_WINDOW_S,
        },
      )

  if rough:
    terrain = TerrainEntityCfg(
      terrain_type="generator",
      terrain_generator=terrain_generator,
      # Training starts on the easiest row (the curriculum opens the rest); play
      # spreads the robots over every row.
      max_init_terrain_level=None if play else 0,
    )
    # Stairs and heightfields make many more contacts than a plane.
    sim = SimulationCfg(
      nconmax=256,
      njmax=1500,
      contact_sensor_maxmatch=500,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=16,
        impratio=10,
        cone="elliptic",
      ),
    )
  else:
    terrain = TerrainEntityCfg(terrain_type="plane")
    sim = SimulationCfg(
      njmax=300,
      contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
        impratio=10,
        cone="elliptic",
      ),
    )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=terrain,
      entities={"robot": spec.robot},
      sensors=(
        lifted_feet_contact,
        support_feet_contact,
        leg_ground_contact,
        torso_ground_contact,
      ),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name=spec.base_body_name,
      distance=2.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=sim,
    decimation=4,
    episode_length_s=int(1e9) if play else 20.0,
  )
