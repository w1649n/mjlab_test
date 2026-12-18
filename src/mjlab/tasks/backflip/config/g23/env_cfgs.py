"""SyncAI G23 backflip environment configuration."""

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import G23_FOOT_SITE_NAMES, get_g23_j60_robot_cfg
from mjlab.asset_zoo.robots.syncai_g23.g23_constants import (
  G23_J60_6_MAX_SPEED,
  G23_J60_10_MAX_SPEED,
)
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.backflip import mdp
from mjlab.tasks.backflip.backflip_env_cfg import (
  ACTION_NAME,
  COMMAND_NAME,
  make_backflip_env_cfg,
  set_play_mode,
)

_BASE_BODY_NAME = "TORSO"
_LEG_NAMES = ("FL", "FR", "HL", "HR")
_REAR_LEG_NAMES = ("HL", "HR")
_FOOT_GEOM_NAMES = tuple(f"{leg}_foot_collision" for leg in _LEG_NAMES)
_LIMB_BODY_NAMES = tuple(
  f"{leg}_{part}" for leg in _LEG_NAMES for part in ("HIP", "THIGH", "SHANK", "FOOT")
)
_NON_FOOT_BODY_NAMES = (_BASE_BODY_NAME,) + tuple(
  f"{leg}_{part}" for leg in _LEG_NAMES for part in ("HIP", "THIGH", "SHANK")
)

# Standing height of the torso in the default pose (HipY -0.65, knee 1.3).
_G23_STANDING_HEIGHT = 0.35
# Spawn 1 cm above it, so the feet do not start inside the ground.
_G23_SPAWN_HEIGHT = 0.36
# The reference Go2 stands at 0.30 m; its height thresholds are scaled to the G23.
_G23_HEIGHT_RATIO = _G23_STANDING_HEIGHT / 0.30

# Legs folded as in a deep squat while the robot turns over: feet 0.15 m below the
# torso instead of 0.35 m.
_G23_TUCK_JOINT_POS: dict[str, float] = {
  r".*_HipY_joint": -1.25,
  r".*_Knee_joint": 2.5,
}
# Half squat to land in and hold: the torso 7 cm lower than when standing.
_G23_LANDING_JOINT_POS: dict[str, float] = {
  r".*_HipY_joint": -0.9,
  r".*_Knee_joint": 1.8,
}
_G23_LANDING_HEIGHT = 0.28

# The G23 hip abduction range (+-0.52 rad) is half that of the Go2, so its action
# scale is halved. HipY and the knee keep the reference scale of 0.5 rad.
_G23_BACKFLIP_ACTION_SCALE: dict[str, float] = {
  r".*_HipX_joint": 0.25,
  r".*_HipY_joint": 0.5,
  r".*_Knee_joint": 0.5,
}

# No-load speeds of the J60-6 (hips) and J60-10 (knee) modules at 24 V.
_G23_JOINT_VELOCITY_LIMITS: dict[str, float] = {
  r".*_Hip[XY]_joint": G23_J60_6_MAX_SPEED,
  r".*_Knee_joint": G23_J60_10_MAX_SPEED,
}

# The G23 has no head: the two ends of the torso box play that role. They must
# stay clear of the ground, and the torso must not touch anything.
_G23_HEAD_POINTS_B = ((0.25, 0.0, 0.01), (-0.25, 0.0, 0.01))

# (right joint, left joint, sign): mirrored when right == sign * left. Both HipX
# axes point the same way, so abduction mirrors with a sign flip.
_G23_FRONT_LEG_PAIRS = (
  ("FR_HipX_joint", "FL_HipX_joint", -1.0),
  ("FR_HipY_joint", "FL_HipY_joint", 1.0),
  ("FR_Knee_joint", "FL_Knee_joint", 1.0),
)
_G23_REAR_LEG_PAIRS = (
  ("HR_HipX_joint", "HL_HipX_joint", -1.0),
  ("HR_HipY_joint", "HL_HipY_joint", 1.0),
  ("HR_Knee_joint", "HL_Knee_joint", 1.0),
)

# Added torso mass of -0.5 to +1.0 kg on 9.368 kg, as a density scale exp(2 alpha).
_G23_TORSO_MASS = 9.368
_G23_BASE_ALPHA_RANGE = (
  0.5 * math.log((_G23_TORSO_MASS - 0.5) / _G23_TORSO_MASS),
  0.5 * math.log((_G23_TORSO_MASS + 1.0) / _G23_TORSO_MASS),
)


def get_g23_backflip_robot_cfg() -> EntityCfg:
  """G23 with J60 torque-speed limits, set up for the backflip task.

  The action term models the command latency itself, in policy steps and fixed for
  an episode, so the actuators' own delay is switched off.
  """
  cfg = get_g23_j60_robot_cfg()
  assert cfg.articulation is not None
  actuators = tuple(
    replace(actuator, delay_min_lag=0, delay_max_lag=0)
    for actuator in cfg.articulation.actuators
  )
  cfg.articulation = replace(
    cfg.articulation, actuators=actuators, soft_joint_pos_limit_factor=0.95
  )
  cfg.init_state = replace(cfg.init_state, pos=(0.0, 0.0, _G23_SPAWN_HEIGHT))
  return cfg


def syncai_g23_backflip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the SyncAI G23 backflip configuration."""
  cfg = make_backflip_env_cfg(num_joints=12)

  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.contact_sensor_maxmatch = 64

  cfg.scene.entities = {"robot": get_g23_backflip_robot_cfg()}

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=_FOOT_GEOM_NAMES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  # Net force on every other body, from the ground or from the robot itself.
  body_contact_cfg = ContactSensorCfg(
    name="body_contact",
    primary=ContactMatch(mode="body", pattern=_NON_FOOT_BODY_NAMES, entity="robot"),
    secondary=None,
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = (feet_ground_cfg, body_contact_cfg)

  action = cfg.actions[ACTION_NAME]
  assert isinstance(action, mdp.BackflipJointPositionActionCfg)
  action.scale = _G23_BACKFLIP_ACTION_SCALE

  command = cfg.commands[COMMAND_NAME]
  assert isinstance(command, mdp.BackflipCommandCfg)
  command.feet_sensor_name = feet_ground_cfg.name
  command.body_sensor_name = body_contact_cfg.name
  command.rear_foot_names = _REAR_LEG_NAMES
  command.head_body_names = (_BASE_BODY_NAME,)
  command.head_points_b = _G23_HEAD_POINTS_B
  command.joint_velocity_limits = _G23_JOINT_VELOCITY_LIMITS
  command.takeoff_min_height = round(0.25 * _G23_HEIGHT_RATIO, 2)
  # The reference accepts a stance 6 cm below the one it aims for.
  command.recovery_min_height = _G23_LANDING_HEIGHT - 0.06
  command.tuck_joint_pos = _G23_TUCK_JOINT_POS
  command.landing_joint_pos = _G23_LANDING_JOINT_POS
  # Switching the 100 N contact termination on in one step, at the end of the
  # curriculum, ended every episode at touchdown and the policy never recovered.
  # Start it early and loose instead, and tighten it with the curriculum.
  command.unsafe_contact_termination_curriculum = 0.25
  command.unsafe_body_contact_start_force = 1500.0
  # The G23 pitches about 1.6 rad back on its hind legs before they leave the
  # ground, and then turns about 3.6 rad in the air. Counting only the airborne
  # part puts the completion angle, and every reward behind it, out of reach.
  command.flip_angle_requires_airborne = False
  # It also lands on its front feet about 1.3 rad short of upright and rolls onto
  # the hind feet, so the turn is not over at the first touchdown either.
  command.flip_angle_until_rear_landing = True
  # MuJoCo joint limits are soft constraints: a joint resting on its stop sits a
  # little past it. Leave room for that at the end of the curriculum.
  command.position_termination_margin = 0.02

  critic_terms = cfg.observations["critic"].terms
  critic_terms["base_mass"].params["asset_cfg"].body_names = (_BASE_BODY_NAME,)
  critic_terms["base_com"].params["asset_cfg"].body_names = (_BASE_BODY_NAME,)
  critic_terms["limb_mass"].params["asset_cfg"].body_names = _LIMB_BODY_NAMES
  critic_terms["limb_mass"].params["asset_cfg"].preserve_order = True
  critic_terms["friction"].params["asset_cfg"].geom_names = _FOOT_GEOM_NAMES

  cfg.events["friction"].params["asset_cfg"].geom_names = (r".*_collision\d*",)
  cfg.events["base_inertia"].params["asset_cfg"].body_names = (_BASE_BODY_NAME,)
  cfg.events["base_inertia"].params["alpha_range"] = _G23_BASE_ALPHA_RANGE
  cfg.events["limb_inertia"].params["asset_cfg"].body_names = _LIMB_BODY_NAMES

  for name in ("feet_height_before_backflip", "feet_distance"):
    cfg.rewards[name].params["asset_cfg"].site_names = G23_FOOT_SITE_NAMES
  for name in ("height_control", "recovery_height"):
    cfg.rewards[name].params["target_height"] = _G23_STANDING_HEIGHT
    cfg.rewards[name].params["landing_height"] = _G23_LANDING_HEIGHT
  # Hip abduction takes no part in the flip: keep the legs in their planes.
  cfg.rewards["still_joints"].params["asset_cfg"].joint_names = (r".*_HipX_joint",)
  cfg.rewards["actions_symmetry"].params["pairs"] = (
    _G23_FRONT_LEG_PAIRS + _G23_REAR_LEG_PAIRS
  )
  cfg.rewards["rear_leg_symmetry"].params["pairs"] = _G23_REAR_LEG_PAIRS
  cfg.rewards["rear_leg_action_rate"].params["rear_joint_keys"] = tuple(
    f"{leg}_" for leg in _REAR_LEG_NAMES
  )

  cfg.viewer.body_name = _BASE_BODY_NAME

  if play:
    set_play_mode(cfg)

  return cfg
