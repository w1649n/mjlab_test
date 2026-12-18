"""SyncAI G23 two-leg stand environment configurations."""

import math

from mjlab.asset_zoo.robots import G23_FOOT_SITE_NAMES, get_g23_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.handstand.handstand_env_cfg import (
  NOSE_DOWN_GRAVITY,
  NOSE_UP_GRAVITY,
  HandstandRobotSpec,
  make_handstand_env_cfg,
)
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import (
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
)

_BASE_BODY_NAME = "TORSO"
_FRONT_LEGS = ("FL", "FR")
_HIND_LEGS = ("HL", "HR")
_LEG_NAMES = _FRONT_LEGS + _HIND_LEGS
_LEG_GEOMS = tuple(f"{leg}_thigh_collision" for leg in _LEG_NAMES) + tuple(
  f"{leg}_shank_collision{suffix}" for leg in _LEG_NAMES for suffix in ("", "1")
)
_TORSO_GEOMS = ("torso_collision", "torso_collision1")

# G23's legs match the Lite3's (0.20 m thigh, 0.21 m shank), so the reference's
# lift height and action scale carry over. The four-leg stance is 1.5-2 rad away
# from the stand pose in HipY and knee; a uniform 0.25 scale reaches it within the
# runner's action clip of 10.
_G23_ACTION_SCALE = 0.25

# Hind-leg stand pose: thighs 30 deg behind and shanks 30 deg ahead of vertical put
# the hind feet under the hips (hips 0.355 m up); front legs keep their defaults.
# The root sits 0.19 m above the hind hips plus the 2.2 cm foot radius.
_G23_HIND_STAND_JOINT_POS = {
  r"H[LR]_HipX_joint": 0.0,
  r"H[LR]_HipY_joint": -2.094,
  r"H[LR]_Knee_joint": 1.047,
}
_G23_HIND_STAND_HEIGHT = 0.57

# Lifted front legs folded against the belly, as when lying down: thighs along
# the body, knees nearly closed (limit 2.79 rad).
_G23_FRONT_TUCK_POS = {
  r"F[LR]_HipX_joint": 0.0,
  r"F[LR]_HipY_joint": -1.4,
  r"F[LR]_Knee_joint": 2.6,
}

# 2026-12-18 terrain: ten rows of difficulty. Row r of 0..9 has stairs of
# 1 + r cm and slopes from 1 to 15 degrees (the generator interpolates rise/run
# linearly by row). Every tile has a 1 m flat platform at its center, where the
# robot spawns: on top of the pyramids, it walks or is pushed down them; at the
# bottom of the inverted ones, up.
_G23_TERRAIN_ROWS = 10
_G23_TERRAIN_TILE = 8.0
_G23_PLATFORM_WIDTH = 1.0
_G23_SLOPE_RANGE = (math.tan(math.radians(1.0)), math.tan(math.radians(15.0)))
_G23_STAIR_HEIGHT_RANGE = (0.01, 0.10)
_G23_STAIR_WIDTH = 0.30


def g23_handstand_terrain() -> TerrainGeneratorCfg:
  """Slopes and stairs up and down, rows ordered by difficulty."""
  slope_kw = dict(
    slope_range=_G23_SLOPE_RANGE,
    platform_width=_G23_PLATFORM_WIDTH,
    border_width=0.25,
    # Fine height steps: at 1 degree a 5 mm quantum would make 3-cell terraces.
    vertical_scale=0.001,
  )
  stair_kw = dict(
    step_height_range=_G23_STAIR_HEIGHT_RANGE,
    step_width=_G23_STAIR_WIDTH,
    platform_width=_G23_PLATFORM_WIDTH,
    border_width=0.5,
  )
  return TerrainGeneratorCfg(
    size=(_G23_TERRAIN_TILE, _G23_TERRAIN_TILE),
    border_width=10.0,
    num_rows=_G23_TERRAIN_ROWS,
    curriculum=True,
    sub_terrains={
      "slope_down": hf_pyramid_slope(**slope_kw),
      "slope_up": hf_pyramid_slope_inv(**slope_kw),
      "stairs_down": pyramid_stairs(**stair_kw),
      "stairs_up": pyramid_stairs_inv(**stair_kw),
    },
  )


def _foot_geoms(legs: tuple[str, ...]) -> tuple[str, ...]:
  return tuple(f"{leg}_foot_collision" for leg in legs)


def _g23_spec(
  lifted: tuple[str, ...],
  support: tuple[str, ...],
  target_gravity: tuple[float, float, float],
  stand_init_joint_pos: dict[str, float] | None = None,
  stand_init_height: float = 0.0,
  lifted_leg_tuck_pos: dict[str, float] | None = None,
) -> HandstandRobotSpec:
  return HandstandRobotSpec(
    robot=get_g23_robot_cfg(),
    base_body_name=_BASE_BODY_NAME,
    lifted_foot_geoms=_foot_geoms(lifted),
    support_foot_geoms=_foot_geoms(support),
    lifted_foot_sites=lifted,
    lifted_leg_joints=tuple(f"{leg}_.*_joint" for leg in lifted),
    support_foot_sites=support,
    foot_sites=G23_FOOT_SITE_NAMES,
    leg_geoms=_LEG_GEOMS,
    torso_geoms=_TORSO_GEOMS,
    target_gravity=target_gravity,
    action_scale=_G23_ACTION_SCALE,
    stand_init_joint_pos=stand_init_joint_pos,
    stand_init_height=stand_init_height,
    lifted_leg_tuck_pos=lifted_leg_tuck_pos,
  )


def _g23_hind_stand_spec() -> HandstandRobotSpec:
  return _g23_spec(
    _FRONT_LEGS,
    _HIND_LEGS,
    NOSE_UP_GRAVITY,
    stand_init_joint_pos=_G23_HIND_STAND_JOINT_POS,
    stand_init_height=_G23_HIND_STAND_HEIGHT,
    lifted_leg_tuck_pos=_G23_FRONT_TUCK_POS,
  )


def syncai_g23_handstand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand on the hind legs, front feet lifted (the reference's default).

  The curriculum adds torso pushes and velocity commands (walking on the hind
  legs, reference commit 1c75dd9) as the stand becomes reliable.
  """
  return make_handstand_env_cfg(_g23_hind_stand_spec(), play=play)


def syncai_g23_handstand_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The hind-leg stand on slopes (1-15 deg) and stairs (1-10 cm).

  Same observations and actions as the flat task, so it resumes from a flat
  checkpoint. Terrain rows unlock at a 95% stand success rate.
  """
  return make_handstand_env_cfg(
    _g23_hind_stand_spec(), play=play, terrain_generator=g23_handstand_terrain()
  )


def syncai_g23_handstand_front_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand on the front legs, hind feet lifted (a true handstand)."""
  spec = _g23_spec(_HIND_LEGS, _FRONT_LEGS, NOSE_DOWN_GRAVITY)
  return make_handstand_env_cfg(spec, play=play)
